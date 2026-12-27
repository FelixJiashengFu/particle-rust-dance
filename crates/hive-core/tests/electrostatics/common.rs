//! Lattices and random ions as explicit particles, without any pair rule unless a test adds one.

use hive_core::{parse_yaml_config, AuxParticleGpu, CpuSimulation, ParticleGpu, SimulationConfig};

/// Positions, charges `±1` and box edges.
pub struct Ions {
    pub positions: Vec<[f64; 3]>,
    pub charges: Vec<f32>,
    pub edges: [f64; 3],
    pub three: bool,
}

impl Ions {
    /// A basis of `(fractional position, charge)` repeated in cubic or square cells of edge `cell`.
    pub fn crystal(basis: &[([f64; 3], f32)], cell: f64, repeat: usize, three: bool) -> Self {
        let deep = if three { repeat } else { 1 };
        let mut ions = Self {
            positions: Vec::new(),
            charges: Vec::new(),
            edges: [cell * repeat as f64; 3],
            three,
        };
        for index in 0..repeat * repeat * deep {
            let copy = [
                index % repeat,
                index / repeat % repeat,
                index / (repeat * repeat),
            ];
            for (at, charge) in basis {
                let place = |k: usize| (copy[k] as f64 + at[k]) * cell;
                ions.positions.push([place(0), place(1), place(2)]);
                ions.charges.push(*charge);
            }
        }
        ions
    }

    /// Rock salt with the nearest neighbors at distance one. `cells` counts pairs of ions.
    pub fn rock_salt(cells: usize) -> Self {
        let basis: Vec<_> = (0..8)
            .map(|i| {
                let at = [i & 1, i >> 1 & 1, i >> 2];
                let odd = (at[0] + at[1] + at[2]) % 2 == 1;
                let charge = if odd { -1.0 } else { 1.0 };
                (at.map(|x| x as f64 * 0.5), charge)
            })
            .collect();
        Self::crystal(&basis, 2.0, cells, true)
    }

    /// Alternating charges on a square lattice of spacing one.
    pub fn checkerboard(cells: usize) -> Self {
        let basis = [
            ([0.0, 0.0, 0.0], 1.0),
            ([0.5, 0.0, 0.0], -1.0),
            ([0.0, 0.5, 0.0], -1.0),
            ([0.5, 0.5, 0.0], 1.0),
        ];
        Self::crystal(&basis, 2.0, cells, false)
    }

    /// Moves every ion by up to `amount` along each axis, reproducibly.
    #[must_use]
    pub fn disordered(mut self, amount: f64) -> Self {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut draw = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let axes = if self.three { 3 } else { 2 };
        for position in &mut self.positions {
            for (x, edge) in position.iter_mut().zip(self.edges).take(axes) {
                *x = (*x + amount * (2.0 * draw() - 1.0)).rem_euclid(edge);
            }
        }
        self
    }

    pub fn config(&self, electrostatics: &str) -> SimulationConfig {
        let [width, height, depth] = self.edges;
        let text = format!(
            "simulation:
  count: {}
  threeDimensions: {}
  boundary: periodic
  size: {{ width: {width}, height: {height}, depth: {depth} }}
  minGridSize: {}
  dT: 0.002
electrostatics: {electrostatics}
particles:
  Cation: {{ mass: 1, radius: 0.4, charge: 1, distribution: 1 }}
  Anion: {{ mass: 1, radius: 0.4, charge: -1, distribution: 1 }}
",
            self.charges.len(),
            self.three,
            0.499 * width.min(height)
        );
        parse_yaml_config(&text).expect("configuration")
    }

    pub fn particles(&self) -> Vec<ParticleGpu> {
        let sites = self.positions.iter().zip(&self.charges).enumerate();
        sites
            .map(|(i, (at, charge))| {
                let [x, y, z] = at.map(|x| x as f32);
                ParticleGpu {
                    pos_radius: [x, y, z, 0.4],
                    vel_inv_mass: [0.0, 0.0, 0.0, 1.0],
                    meta: [u32::from(*charge < 0.0), i as u32, u32::MAX, 0],
                    ..Default::default()
                }
            })
            .collect()
    }

    pub fn simulate(&self, electrostatics: &str) -> CpuSimulation {
        self.simulate_config(&self.config(electrostatics))
    }

    pub fn simulate_config(&self, config: &SimulationConfig) -> CpuSimulation {
        let aux = vec![AuxParticleGpu::default(); self.charges.len()];
        CpuSimulation::from_particles(config, self.particles(), aux, 1)
    }
}

/// Forces in the order of the persistent particle numbers.
pub fn forces(sim: &CpuSimulation) -> Vec<[f64; 3]> {
    let frame = sim.snapshot();
    let mut forces = vec![[0.0; 3]; frame.forces.len()];
    for (force, &id) in frame.forces.iter().zip(&frame.orig_ids) {
        forces[id as usize] = force.map(f64::from);
    }
    forces
}

pub fn rms_difference(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    let square = |(a, b): (&[f64; 3], &[f64; 3])| -> f64 {
        a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum()
    };
    (a.iter().zip(b).map(square).sum::<f64>() / a.len() as f64).sqrt()
}

/// Potential energy added up in double precision.
pub fn energy(sim: &CpuSimulation) -> f64 {
    let frame = sim.snapshot();
    frame.potential_energies.iter().map(|&e| f64::from(e)).sum()
}
