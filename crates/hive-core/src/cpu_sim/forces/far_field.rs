//! Electrostatics beyond the pair terms: the reciprocal part of the Ewald sum and the energies of
//! the charges with their own neutralizing charge.
//!
//! The structure factors are exact sums. Every term is rounded to a multiple of one power of two
//! that is coarse enough for all partial sums to fit into the 53 bits of a double. Additions are
//! then free of rounding, so that neither the storage order nor the number of threads changes a
//! bit. This is the idea of [`crate::cpu_sim::exact`] without a conversion to integers.

use std::borrow::Cow;
use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;

use crate::config::SimulationConfig;
use crate::electrostatics::{EwaldPlan, WaveTable};
use crate::gpu_types::{PairInteractionGpu, ParticleGpu};

/// The phase calculation is the same in both engines. Only the coordinate
/// source and the storage of the computed field differ.
pub(in crate::cpu_sim) trait Charged: Send + Sync {
    fn species(&self) -> usize;
    fn coordinate(&self, axis: usize) -> f64;
    fn set_field(&mut self, force: [f64; 3], energy: f64);
}

impl Charged for ParticleGpu {
    fn species(&self) -> usize {
        self.type_id() as usize
    }
    fn coordinate(&self, axis: usize) -> f64 {
        f64::from(self.pos_radius[axis])
    }
    fn set_field(&mut self, [x, y, z]: [f64; 3], energy: f64) {
        self.force_pot = [x as f32, y as f32, z as f32, energy as f32];
    }
}

impl Charged for crate::ParticleF64 {
    fn species(&self) -> usize {
        self.kind as usize
    }
    fn coordinate(&self, axis: usize) -> f64 {
        self.position[axis]
    }
    fn set_field(&mut self, force: [f64; 3], energy: f64) {
        self.force = force.into();
        self.potential_energy = energy;
    }
}

/// Numbers that vector instructions treat together.
const LANES: usize = 8;
/// Particles that a worker takes at a time.
const GROUP: usize = 64;

type Lanes = [f64; LANES];
/// Real and imaginary parts for `N` particles.
type Complex<const N: usize> = [[f64; N]; 2];

// The loops below are written so that the compiler turns them into vector instructions. It needs
// sums that stay in lanes from one step of a loop to the next, and it gives up on closures over
// arrays such as `std::array::from_fn`.

#[inline(always)]
fn multiply<const N: usize>(a: &Complex<N>, b: &Complex<N>) -> Complex<N> {
    let mut product = [[0.0; N]; 2];
    for l in 0..N {
        product[0][l] = a[0][l] * b[0][l] - a[1][l] * b[1][l];
        product[1][l] = a[0][l] * b[1][l] + a[1][l] * b[0][l];
    }
    product
}

/// Sums of the products of `N` particles, each rounded to the spacing of the doubles near
/// `anchor`.
#[inline(always)]
fn add_products<const N: usize>(a: &Complex<N>, b: &Complex<N>, anchor: f64) -> [f64; 2] {
    let mut sums: Complex<LANES> = [[0.0; LANES]; 2];
    let [a_re, a_im] = a.each_ref().map(|x| x.as_chunks::<LANES>().0);
    let [b_re, b_im] = b.each_ref().map(|x| x.as_chunks::<LANES>().0);
    for (((ar, ai), br), bi) in a_re.iter().zip(a_im).zip(b_re).zip(b_im) {
        for l in 0..LANES {
            sums[0][l] += (ar[l] * br[l] - ai[l] * bi[l] + anchor) - anchor;
            sums[1][l] += (ar[l] * bi[l] + ai[l] * br[l] + anchor) - anchor;
        }
    }
    sums.map(|lanes| lanes.iter().sum())
}

/// `exp(2πi·n·s)` of `N` coordinates for all `|n| ≤ bound` along the three axes of a plan.
struct Phases<const N: usize> {
    bounds: [usize; 3],
    powers: [Vec<Complex<N>>; 3],
}

impl<const N: usize> Phases<N> {
    fn new(plan: &EwaldPlan) -> Self {
        let bounds = plan.axes().map(|axis| {
            let along = plan.vectors().iter().map(|n| n[axis].unsigned_abs());
            along.max().unwrap_or(0) as usize
        });
        Self {
            bounds,
            powers: bounds.map(|bound| vec![[[0.0; N]; 2]; 2 * bound + 1]),
        }
    }

    /// Takes the fractional coordinates in the order of the plan's axes.
    fn fill(&mut self, fractions: &[[f64; N]; 3]) {
        for ((powers, &bound), s) in self.powers.iter_mut().zip(&self.bounds).zip(fractions) {
            let angle = s.map(|s| std::f64::consts::TAU * (s - s.round()));
            let first: Complex<N> = [angle.map(f64::cos), angle.map(f64::sin)];
            let mut power: Complex<N> = [[1.0; N], [0.0; N]];
            powers[bound] = power;
            for n in 1..=bound {
                power = multiply(&power, &first);
                powers[bound + n] = power;
                powers[bound - n] = [power[0], power[1].map(|x| -x)];
            }
        }
    }

    #[inline(always)]
    fn at(&self, axis: usize, n: i32) -> &Complex<N> {
        &self.powers[axis][(self.bounds[axis] as i32 + n) as usize]
    }

    #[inline(always)]
    fn inner(&self, first: i32, len: usize) -> &[Complex<N>] {
        &self.powers[2][(self.bounds[2] as i32 + first) as usize..][..len]
    }
}

/// Up to `N` particles with their charges and fractional coordinates.
struct Sites<const N: usize> {
    charge: [f64; N],
    fractions: [[f64; N]; 3],
}

impl<const N: usize> Sites<N> {
    fn new(
        particles: &[impl Charged],
        charges: &[f64],
        inverse: [f64; 3],
        axes: [usize; 3],
    ) -> Self {
        let mut sites = Self {
            charge: [0.0; N],
            fractions: [[0.0; N]; 3],
        };
        for (l, p) in particles.iter().enumerate() {
            sites.charge[l] = charges.get(p.species()).copied().unwrap_or(0.0);
            for (fractions, axis) in sites.fractions.iter_mut().zip(axes) {
                let fraction = p.coordinate(axis) * inverse[axis];
                if fraction.is_finite() {
                    fractions[l] = fraction;
                } else {
                    // One lost particle must not spoil the structure factors for all the others.
                    sites.charge[l] = 0.0;
                }
            }
        }
        sites
    }
}

/// Partial structure factors of one thread, `[Σ q·cos(k·r), Σ q·sin(k·r)]`.
struct Worker {
    phases: Phases<GROUP>,
    sums: Vec<[f64; 2]>,
}

struct Reciprocal {
    plan: EwaldPlan,
    /// The box that `table` belongs to.
    edges: [f32; 3],
    table: WaveTable,
    workers: Vec<Worker>,
    outgrown: bool,
}

/// `1/L`, or zero along the missing axis of a plane.
fn inverse_edges(edges: [f32; 3]) -> [f64; 3] {
    edges.map(|edge| {
        if edge > 0.0 {
            1.0 / f64::from(edge)
        } else {
            0.0
        }
    })
}

/// `Σ q²`. Counting the species first makes it independent of the order of the particles.
fn sum_of_squares(particles: &[impl Charged], charges: &[f64]) -> f64 {
    let mut counts = vec![0u32; charges.len()];
    for p in particles {
        if let Some(count) = counts.get_mut(p.species()) {
            *count += 1;
        }
    }
    let terms = counts.iter().zip(charges);
    terms.map(|(&n, q)| f64::from(n) * q * q).sum()
}

/// Adds up `q·exp(i k·r)` over all particles for every wave vector of `plan`.
fn structure_factors(
    plan: &EwaldPlan,
    workers: &mut Vec<Worker>,
    particles: &[impl Charged],
    charges: &[f64],
    edges: [f32; 3],
) -> Vec<[f64; 2]> {
    let count = plan.vectors().len();
    let threads = rayon::current_num_threads();
    let threads = threads.clamp(1, particles.len().div_ceil(GROUP).max(1));
    workers.truncate(threads);
    workers.resize_with(threads, || Worker {
        phases: Phases::new(plan),
        sums: vec![[0.0; 2]; count],
    });
    // Adding `anchor` and subtracting it again rounds a term to the spacing of the doubles near
    // `anchor`. No partial sum can exceed `limit`, and all of them are multiples of that spacing.
    let largest = charges.iter().fold(0.0, |a: f64, q| a.max(q.abs()));
    let limit = largest * particles.len() as f64;
    let anchor = 1.5 * 2.0f64.powi(limit.max(f64::MIN_POSITIVE).log2().ceil() as i32);
    let (inverse, axes) = (inverse_edges(edges), plan.axes());
    let next = AtomicUsize::new(0);
    workers.par_iter_mut().with_max_len(1).for_each(|worker| {
        worker.sums.fill([0.0; 2]);
        loop {
            let first = next.fetch_add(GROUP, Ordering::Relaxed);
            let Some(rest) = particles.get(first..).filter(|rest| !rest.is_empty()) else {
                break;
            };
            let group = &rest[..rest.len().min(GROUP)];
            let sites = Sites::new(group, charges, inverse, axes);
            worker.phases.fill(&sites.fractions);
            worker.add(plan, &sites.charge, anchor);
        }
    });
    let mut total = vec![[0.0; 2]; count];
    for worker in workers {
        for (sum, part) in total.iter_mut().zip(&worker.sums) {
            sum[0] += part[0];
            sum[1] += part[1];
        }
    }
    total
}

impl Worker {
    fn add(&mut self, plan: &EwaldPlan, charge: &[f64; GROUP], anchor: f64) {
        for row in plan.rows() {
            let [a, b] = row.outer;
            let mut outer = multiply(self.phases.at(0, a), self.phases.at(1, b));
            for part in &mut outer {
                for (x, q) in part.iter_mut().zip(charge) {
                    *x *= q;
                }
            }
            let sums = &mut self.sums[row.start..][..row.len];
            for (sum, inner) in sums.iter_mut().zip(self.phases.inner(row.first, row.len)) {
                let [re, im] = add_products(&outer, inner, anchor);
                sum[0] += re;
                sum[1] += im;
            }
        }
    }
}

/// Force components along the plan's axes in units of `2·2π/L`, and the potential, all without
/// the charge of the particle. `weighted` holds the structure factors times the energy weights.
fn field_at(
    phases: &Phases<LANES>,
    plan: &EwaldPlan,
    weighted: &[[f64; 2]],
) -> ([Lanes; 3], Lanes) {
    let mut field = [[0.0; LANES]; 3];
    let mut potential = [0.0; LANES];
    for row in plan.rows() {
        let [a, b] = row.outer;
        let outer = multiply(phases.at(0, a), phases.at(1, b));
        let mut along = [0.0; LANES];
        let mut n = f64::from(row.first);
        let inner = phases.inner(row.first, row.len);
        for (&[re, im], inner) in weighted[row.start..][..row.len].iter().zip(inner) {
            let [cos, sin] = multiply(&outer, inner);
            for l in 0..LANES {
                let t = re * sin[l] - im * cos[l];
                potential[l] += re * cos[l] + im * sin[l];
                along[l] += t;
                field[2][l] += n * t;
            }
            n += 1.0;
        }
        for l in 0..LANES {
            field[0][l] += f64::from(a) * along[l];
            field[1][l] += f64::from(b) * along[l];
        }
    }
    (field, potential)
}

/// Electrostatics of a configuration except for its pair terms.
pub(in crate::cpu_sim) struct FarField {
    charges: Vec<f64>,
    self_energies: Vec<f64>,
    reciprocal: Option<Reciprocal>,
}

impl FarField {
    /// Prepares the settings of `config` and aligns the pair terms in `table` with them. `keep` is
    /// the plan of the running simulation, which stays in use unless the settings have changed.
    pub(in crate::cpu_sim) fn for_config(
        config: &SimulationConfig,
        keep: Option<EwaldPlan>,
        table: &mut [PairInteractionGpu],
    ) -> anyhow::Result<Option<Self>> {
        if config.electrostatics.is_none() {
            return Ok(None);
        }
        let plan = match keep.filter(|plan| plan.matches(config)) {
            Some(plan) => Some(plan),
            None => EwaldPlan::for_config(config)?,
        };
        if let Some(plan) = &plan {
            plan.adopt(table);
        }
        let s = &config.simulation;
        let edges = s.size.as_array(s.three_dimensions);
        let charges = config.particles.iter().map(|p| f64::from(p.def.charge));
        Ok(Some(Self {
            charges: charges.collect(),
            self_energies: config.electrostatic_self_energies(),
            reciprocal: plan.map(|plan| Reciprocal {
                edges,
                table: plan.table(edges),
                plan,
                workers: Vec::new(),
                outgrown: false,
            }),
        }))
    }

    pub(in crate::cpu_sim) fn plan(&self) -> Option<&EwaldPlan> {
        self.reciprocal.as_ref().map(|r| &r.plan)
    }

    /// Writes the far force and energy of every particle into its `force_pot`, from where the pair
    /// loop continues. Returns the virial.
    pub(in crate::cpu_sim) fn seed<T: Charged>(
        &mut self,
        particles: &mut [T],
        edges: [f32; 3],
    ) -> f64 {
        let own = |p: &T| {
            let energy = self.self_energies.get(p.species());
            energy.copied().unwrap_or(0.0)
        };
        let Some(r) = &mut self.reciprocal else {
            crate::cpu_sim::parallel::for_each_mut(particles, 4096, |p| {
                p.set_field([0.0; 3], own(p));
            });
            return 0.0;
        };
        r.enter_box(edges);
        let squares = sum_of_squares(particles, &self.charges);
        let (plan, table) = (&r.plan, &r.table);
        let charges = &self.charges;
        let sums = structure_factors(plan, &mut r.workers, particles, charges, edges);
        let virial: f64 = sums
            .iter()
            .zip(&table.virial)
            .map(|([re, im], weight)| weight * (re * re + im * im))
            .sum();
        let weighted: Vec<[f64; 2]> = sums
            .iter()
            .zip(&table.energy)
            .map(|([re, im], weight)| [weight * re, weight * im])
            .collect();
        let (inverse, axes) = (inverse_edges(edges), plan.axes());
        particles.par_chunks_mut(GROUP).for_each_init(
            || Phases::new(plan),
            |phases, group| {
                for block in group.chunks_mut(LANES) {
                    let sites = Sites::new(block, charges, inverse, axes);
                    phases.fill(&sites.fractions);
                    let (field, potential) = field_at(phases, plan, &weighted);
                    for (l, p) in block.iter_mut().enumerate() {
                        let charge = sites.charge[l];
                        let mut vector = [0.0; 3];
                        for (component, axis) in field.iter().zip(axes) {
                            let force = 2.0 * table.unit[axis] * charge * component[l];
                            vector[axis] = force;
                        }
                        let own = charge * table.own_energy;
                        p.set_field(vector, charge * (potential[l] + own));
                    }
                }
            },
        );
        virial + squares * table.own_virial
    }

    /// The reciprocal part of `Σ r⊗f` as `[xx, yy, zz, xy, xz, yz]`.
    pub(in crate::cpu_sim) fn stress(
        &self,
        particles: &[impl Charged],
        edges: [f32; 3],
    ) -> [f64; 6] {
        let Some(r) = &self.reciprocal else {
            return [0.0; 6];
        };
        // A refused volume move leaves the table of another box behind.
        let table = if r.edges == edges {
            Cow::Borrowed(&r.table)
        } else {
            Cow::Owned(r.plan.table(edges))
        };
        let workers = &mut Vec::new();
        let sums = structure_factors(&r.plan, workers, particles, &self.charges, edges);
        let mut total = [0.0; 6];
        for (index, [re, im]) in sums.iter().enumerate() {
            let square = re * re + im * im;
            for (sum, part) in total.iter_mut().zip(table.stress(&r.plan, index)) {
                *sum += square * part;
            }
        }
        let axes = r.plan.dimensions();
        let own = sum_of_squares(particles, &self.charges) * table.own_virial;
        for sum in &mut total[..axes] {
            *sum += own / axes as f64;
        }
        total
    }
}

impl Reciprocal {
    /// Computes the weights anew if the box has changed. The wave vectors and `α` stay the same.
    fn enter_box(&mut self, edges: [f32; 3]) {
        if self.edges == edges {
            return;
        }
        self.edges = edges;
        self.table = self.plan.table(edges);
        if !self.outgrown && self.plan.outgrown(edges) {
            self.outgrown = true;
            log::warn!(
                "{}",
                crate::electrostatics::outgrown_message(&self.plan, edges)
            );
        }
    }
}
