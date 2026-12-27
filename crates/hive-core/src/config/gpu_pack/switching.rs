//! A quintic switching interval is optional for each radial term. Store the
//! terms as a bit mask, so a switch on Morse never truncates a second term.
use std::collections::BTreeMap;

use anyhow::{bail, ensure, Result};

use crate::config::{
    normalize_ident, BoundaryMode, ForceKind, PairwiseForceRule, SimulationConfig,
};
use crate::gpu_flags::{
    PAIR_BUCKINGHAM, PAIR_GAUSSIAN, PAIR_HARMONIC, PAIR_LENNARD_JONES, PAIR_MIE, PAIR_MORSE,
    PAIR_YUKAWA,
};

#[derive(Clone, Copy)]
pub(crate) struct Switch {
    pub(super) terms: u32,
    pub(super) on: f32,
    pub(super) off: f32,
}

pub(super) type Pair = (usize, usize);

impl Switch {
    /// Checks the window of the term `name` against the neighbor search and the box.
    pub(super) fn check(&self, cfg: &SimulationConfig, name: &str) -> Result<()> {
        let (on, off) = (self.on, self.off);
        let s = &cfg.simulation;
        ensure!(
            on.is_finite()
                && off.is_finite()
                && on >= 0.0
                && off > on
                && off - on >= 1e-5
                && off <= s.min_grid_size,
            "{name} requires 0 <= switchOn < switchOff <= minGridSize and width >= 0.00001"
        );
        ensure!(
            s.boundary != BoundaryMode::Periodic
                || off < s.size.shortest_edge(s.three_dimensions) * 0.5,
            "{name} switchOff must be below half the shortest periodic edge"
        );
        Ok(())
    }
}

impl PairwiseForceRule {
    pub(crate) fn has_switch(&self) -> bool {
        self.params
            .keys()
            .any(|k| normalize_ident(k).starts_with("switch"))
    }

    fn switch(&self, cfg: &SimulationConfig) -> Result<Switch> {
        let name = self.kind.canonical_name();
        let [a, b] = &self.pair;
        let terms = match self.kind {
            ForceKind::LennardJones => PAIR_LENNARD_JONES,
            ForceKind::Morse => PAIR_MORSE,
            ForceKind::Yukawa => PAIR_YUKAWA,
            ForceKind::Harmonic => PAIR_HARMONIC,
            ForceKind::Mie => PAIR_MIE,
            ForceKind::Buckingham => PAIR_BUCKINGHAM,
            ForceKind::Gaussian => PAIR_GAUSSIAN,
            _ => bail!("{name} {a}-{b} has its own range and does not support switchOn/switchOff"),
        };
        let (mut on, mut off) = (None, None);
        for (key, &value) in &self.params {
            match normalize_ident(key).as_str() {
                "switchon" if on.is_none() => on = Some(value),
                "switchoff" if off.is_none() => off = Some(value),
                "shiftedforcecutoff" | "cutoff" | "rcut" => {
                    bail!("{name} {a}-{b} cannot combine {key} with switchOn/switchOff")
                }
                k if k.starts_with("switch") => {
                    bail!("unknown or duplicate {key} on {name} {a}-{b}")
                }
                _ => {}
            }
        }
        let (Some(on), Some(off)) = (on, off) else {
            bail!("{name} {a}-{b} needs both switchOn and switchOff");
        };
        let switch = Switch { terms, on, off };
        switch.check(cfg, &format!("{name} {a}-{b}"))?;
        Ok(switch)
    }
}

impl SimulationConfig {
    /// One interval per species pair, with a separate activation bit per term.
    pub(crate) fn pair_ranges(&self) -> Result<BTreeMap<Pair, Switch>> {
        self.validate_conservative_tersoff()?;
        for params in self
            .three_body
            .iter()
            .map(|r| &r.params)
            .chain(self.individual.iter().map(|r| &r.params))
        {
            ensure!(
                !params
                    .keys()
                    .any(|key| normalize_ident(key).starts_with("switch")),
                "switchOn/switchOff is available only for radial pair interactions"
            );
        }
        let mut ranges = self.metal_windows()?;
        if !self.pairwise.iter().any(PairwiseForceRule::has_switch) {
            return Ok(ranges);
        }
        let mut seen = BTreeMap::new();
        let others = |rule: &&PairwiseForceRule| rule.kind != ForceKind::SuttonChen;
        for rule in self.pairwise.iter().filter(others) {
            let [a, b] = &rule.pair;
            let (Some(i), Some(j)) = (self.species_index(a), self.species_index(b)) else {
                continue;
            };
            let pair = (i.min(j), i.max(j));
            let switched = rule.has_switch();
            if seen
                .insert((pair, rule.kind), switched)
                .is_some_and(|prior| prior || switched)
            {
                bail!("duplicate switched term for {a}-{b}");
            }
            if !switched {
                continue;
            }
            let next = rule.switch(self)?;
            let current = ranges.entry(pair).or_insert(next);
            ensure!(
                current.on == next.on && current.off == next.off,
                "switched terms of {a}-{b} must share one switchOn/switchOff interval"
            );
            current.terms |= next.terms;
        }
        Ok(ranges)
    }
}
