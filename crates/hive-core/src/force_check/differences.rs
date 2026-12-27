use super::model::{Model, Perturb, Site};
use super::{Bulk, Comparison, Settings, AXES};
use crate::{GpuStatsOut, PressureTensor};
use anyhow::Result;
use glam::DVec3;

// U(-h), U(-h/2), U(0), U(h/2), U(h).
#[derive(Clone, Copy, Default)]
struct Samples([f64; 5]);

impl Samples {
    fn add(&mut self, h: f64, energy: impl Fn(f64) -> f64) {
        for (u, d) in self.0.iter_mut().zip([-h, -0.5 * h, 0.0, 0.5 * h, h]) {
            *u += energy(d);
        }
    }

    /// Negative derivative with a diagnostic for a cusp, a hard cutoff or
    /// numerical cancellation. This is an estimate, not a rigorous error bound.
    fn derivative(self, h: f64) -> (f64, f64) {
        let [left, l, center, r, right] = self.0;
        let full = (left - right) / (2.0 * h);
        let half = (l - r) / h;
        let correction = (half - full) / 3.0;
        let side_gap =
            ((4.0 * ((l - center) + (r - center))) - ((left - center) + (right - center))).abs()
                / h;
        let roundoff =
            self.0.into_iter().map(f64::abs).fold(0.0, f64::max) * 32.0 * f64::EPSILON / h;
        (half + correction, correction.abs() + side_gap + roundoff)
    }
}

pub(super) fn atom(model: &Model<'_>, id: usize, settings: &Settings) -> Result<Vec<Comparison>> {
    let mut samples = [Samples::default(); 3];
    let h = settings.displacement;
    let mut add_site = |site: &Site<'_>| {
        for (axis, sample) in samples.iter_mut().enumerate().take(model.axes) {
            sample.add(h, |d| {
                site.energy(model, Perturb::Move(id, DVec3::AXES[axis] * d))
            });
        }
    };
    let own = model.site(id, false, h)?;
    add_site(&own);
    for center in own.affected_centers() {
        add_site(&model.site(center, true, h)?);
    }
    let mut result = Vec::new();
    for (axis, mut sample) in samples.into_iter().enumerate().take(model.axes) {
        sample.add(h, |d| model.external(id, DVec3::AXES[axis] * d));
        if let Some(coulomb) = &model.coulomb {
            sample.add(h, |d| coulomb.moved(id, DVec3::AXES[axis] * d));
        }
        let (reference, uncertainty) = sample.derivative(h);
        let value = f64::from(model.frame.forces[id][axis]);
        result.push(settings.compare(AXES[axis], value, reference, uncertainty)?);
    }
    Ok(result)
}

/// A relative strain, independent of the coordinate step in length units.
pub const STRAIN: f64 = 1e-5;

const COMPONENTS: [(usize, usize, &str); 6] = [
    (0, 0, "xx"),
    (1, 1, "yy"),
    (2, 2, "zz"),
    (0, 1, "xy"),
    (0, 2, "xz"),
    (1, 2, "yz"),
];

/// `virial_settings` applies to energy and virial. The pressure allows the same error divided by
/// the volume.
pub(super) fn bulk(
    model: &Model<'_>,
    settings: &Settings,
    virial_settings: &Settings,
    stats: &GpuStatsOut,
    tensor: PressureTensor,
) -> Result<Bulk> {
    let mut samples = [Samples::default(); 6];
    let mut kinetic = [0.0; 6];
    let mut external = 0.0;
    for &i in &model.order {
        let site = model.site(i, false, 0.0)?;
        external += model.external(i, DVec3::ZERO);
        let m = f64::from(model.species[model.frame.types[i] as usize].phys[1]);
        let v = model.frame.velocities[i].map(f64::from);
        for (k, (a, b, _)) in COMPONENTS.into_iter().enumerate() {
            if b < model.axes {
                samples[k].add(STRAIN, |strain| {
                    site.energy(model, Perturb::Strain(a, b, strain))
                });
                kinetic[k] += m * v[a] * v[b];
            }
        }
    }
    if let Some(coulomb) = &model.coulomb {
        for (sample, (a, b, _)) in samples.iter_mut().zip(COMPONENTS) {
            if b < model.axes {
                sample.add(STRAIN, |strain| coulomb.strained(a, b, strain));
            }
        }
    }
    let energy = samples[0].0[2] + external;
    let extra = virial_settings.absolute - settings.absolute;
    let pressure_settings = settings.allowing(extra / model.volume);
    let mut pressure = Vec::new();
    let (mut virial, mut error) = (0.0, 0.0);
    for (k, (a, b, label)) in COMPONENTS.into_iter().enumerate() {
        if b >= model.axes {
            continue;
        }
        let (w, uncertainty) = samples[k].derivative(STRAIN);
        if a == b {
            virial += w;
            error += uncertainty;
        }
        pressure.push(pressure_settings.compare(
            label,
            tensor.0[k],
            (w + kinetic[k]) / model.volume,
            uncertainty / model.volume,
        )?);
    }
    Ok(Bulk {
        strain: STRAIN,
        energy: virial_settings.compare("potential", f64::from(stats.sum_pe), energy, 0.0)?,
        virial: virial_settings.compare("virial", f64::from(stats.sum_virial), virial, error)?,
        pressure,
    })
}
