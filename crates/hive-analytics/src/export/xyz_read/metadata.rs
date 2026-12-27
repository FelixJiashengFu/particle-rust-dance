//! Species indices belong to the trajectory, but masses and radii can change
//! between frames. Share unchanged tables without rewriting earlier samples.
use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{ensure, Result};
use hive_core::{ParticleSnapshot, MAX_SPECIES_COUNT};

use super::ExtendedXyzFrame;

#[derive(Clone, Default)]
pub(super) struct SpeciesMetadataAcc {
    species_map: HashMap<String, u32>,
    pub(super) species_names: Vec<String>,
    pub(super) masses: Values,
    pub(super) radii: Values,
    pub(super) frame: usize,
}

#[derive(Clone, Default)]
pub(super) struct Values {
    /// First declaration for a species within a frame wins (header before rows).
    named: HashMap<String, (usize, f32)>,
    positional: Vec<f32>,
    cached: Option<Arc<[f32]>>,
    // Retained even if the first declaration falls outside the requested window.
    first: Vec<f32>,
}

impl Values {
    fn set(&mut self, key: &str, value: f32, frame: usize, line: usize, field: &str) -> Result<()> {
        if let Some((seen, current)) = self.named.get_mut(key) {
            if *seen == frame {
                return Ok(());
            }
            *seen = frame;
            if *current == value {
                return Ok(());
            }
            *current = value;
        } else {
            ensure!(self.named.len() < MAX_SPECIES_COUNT,
                "line {line}: {field} species count exceeds the maximum allowed ({MAX_SPECIES_COUNT})");
            self.named.insert(key.to_owned(), (frame, value));
        }
        self.cached = None;
        Ok(())
    }

    pub(super) fn header(
        &mut self,
        raw: &str,
        field: &str,
        frame: usize,
        line: usize,
    ) -> Result<()> {
        let mut positional = Vec::new();
        for token in raw.split_whitespace() {
            let (name, number) = token
                .rsplit_once(':')
                .map_or((None, token), |(n, v)| (Some(n), v));
            let Some(value) = number
                .parse::<f32>()
                .ok()
                .filter(|v| v.is_finite() && *v > 0.)
            else {
                continue;
            };
            if let Some(key) = name {
                if !key.is_empty() {
                    self.set(key, value, frame, line, field)?;
                }
            } else {
                ensure!(positional.len() < MAX_SPECIES_COUNT,
                    "line {line}: {field} positional species count exceeds the maximum allowed ({MAX_SPECIES_COUNT})");
                positional.push(value);
            }
        }
        if !positional.is_empty() && self.positional != positional {
            self.positional = positional;
            self.cached = None;
        }
        Ok(())
    }

    fn table(&mut self, names: &[String]) -> Arc<[f32]> {
        if let Some(values) = &self.cached {
            if values.len() == names.len() {
                return Arc::clone(values);
            }
        }
        // Zero denotes a missing positive value until finalization.
        let values = names
            .iter()
            .enumerate()
            .map(|(i, name)| {
                self.named
                    .get(name)
                    .map(|(_, v)| *v)
                    .or_else(|| self.positional.get(i).copied())
                    .unwrap_or(0.)
            })
            .collect::<Arc<[_]>>();
        self.first.resize(names.len(), 0.);
        for (first, &value) in self.first.iter_mut().zip(values.iter()) {
            if *first == 0. {
                *first = value;
            }
        }
        self.cached = Some(Arc::clone(&values));
        values
    }

    fn defaults(mut self, names: &[String], fallback: f32) -> Arc<[f32]> {
        self.table(names);
        self.first
            .into_iter()
            .map(|v| if v > 0. { v } else { fallback })
            .collect()
    }
}

impl SpeciesMetadataAcc {
    pub(super) fn intern_species(&mut self, name: &str, line: usize) -> Result<u32> {
        if let Some(&existing) = self.species_map.get(name) {
            return Ok(existing);
        }
        ensure!(
            self.species_names.len() < MAX_SPECIES_COUNT,
            "line {line}: distinct species count exceeds the maximum allowed ({MAX_SPECIES_COUNT})"
        );
        let id = self.species_names.len() as u32;
        self.species_names.push(name.to_owned());
        self.species_map.insert(name.to_owned(), id);
        Ok(id)
    }

    pub(super) fn record_row_metadata(
        &mut self,
        name: Option<&str>,
        mass: Option<f32>,
        radius: Option<f32>,
        line: usize,
    ) -> Result<()> {
        let key = name.unwrap_or("A");
        if let Some(m) = mass {
            self.masses
                .set(key, m, self.frame, line, "species mass metadata")?;
        }
        if let Some(r) = radius {
            self.radii
                .set(key, r, self.frame, line, "species radius metadata")?;
        }
        Ok(())
    }

    pub(super) fn capture(&mut self, snapshot: &mut ParticleSnapshot) {
        snapshot.species_masses = self.masses.table(&self.species_names);
        snapshot.species_radii = self.radii.table(&self.species_names);
    }

    /// Pad species first seen later and fill only the values missing at capture.
    /// Unchanged frames continue to share their property tables.
    pub(super) fn finish(mut self, frames: &mut [ExtendedXyzFrame]) {
        if self.species_names.is_empty() {
            self.species_names.push("A".to_owned());
        }
        let names: Arc<[String]> = self.species_names.into();
        let masses = self.masses.defaults(&names, 1.);
        let radii = self.radii.defaults(&names, 1.5);
        for frame in frames {
            let snapshot = &mut frame.snapshot;
            snapshot.species_names = Arc::clone(&names);
            for (saved, defaults) in [
                (&mut snapshot.species_masses, &masses),
                (&mut snapshot.species_radii, &radii),
            ] {
                if saved.len() == names.len() && !saved.contains(&0.) {
                    continue;
                }
                let mut resolved = Arc::clone(defaults);
                for (i, &value) in saved.iter().enumerate() {
                    if value > 0. && value != resolved[i] {
                        Arc::make_mut(&mut resolved)[i] = value;
                    }
                }
                *saved = resolved;
            }
        }
    }
}
