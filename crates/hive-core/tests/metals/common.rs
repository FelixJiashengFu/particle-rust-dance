use glam::DVec3;
use hive_core::{
    ensure_valid_config, parse_yaml_config, AuxParticleGpu, CpuSimulation, ParticleGpu,
    SimulationConfig,
};

/// Published parameters `(epsilon in eV, a in Angstrom, n, m, c)` of Sutton and Chen (1990), as
/// printed in table I of Cagin et al., arXiv:cond-mat/9709114.
#[derive(Clone, Copy, Debug)]
pub struct Metal {
    pub name: &'static str,
    pub epsilon: f64,
    pub a: f64,
    pub n: f64,
    pub m: f64,
    pub c: f64,
}

const fn metal(name: &'static str, epsilon: f64, a: f64, n: f64, m: f64, c: f64) -> Metal {
    Metal {
        name,
        epsilon,
        a,
        n,
        m,
        c,
    }
}

pub const NI: Metal = metal("Ni", 1.5707e-2, 3.52, 9.0, 6.0, 39.432);
pub const CU: Metal = metal("Cu", 1.2382e-2, 3.61, 9.0, 6.0, 39.432);
pub const AG: Metal = metal("Ag", 2.5415e-3, 4.09, 12.0, 6.0, 144.41);
pub const AU: Metal = metal("Au", 1.2793e-2, 4.08, 10.0, 8.0, 34.408);

impl Metal {
    /// The same metal with its own units of length and energy.
    pub fn reduced(self) -> Self {
        Self {
            epsilon: 1.0,
            a: 1.0,
            ..self
        }
    }

    /// The YAML rule for this metal, with a window in units of `a`.
    pub fn rule(&self, [on, off]: [f64; 2]) -> String {
        let Self {
            name,
            epsilon,
            a,
            n,
            m,
            c,
        } = *self;
        format!(
            "    {name}-{name}: {{ epsilon: {epsilon}, a: {a}, n: {n}, m: {m}, c: {c}, switchOn: {}, switchOff: {} }}\n",
            on * a,
            off * a
        )
    }

    /// Mean values for an unlike pair after Rafii-Tabar and Sutton.
    pub fn mixed(self, other: Self) -> Self {
        Self {
            name: "mixed",
            epsilon: (self.epsilon * other.epsilon).sqrt(),
            a: (self.a * other.a).sqrt(),
            n: 0.5 * (self.n + other.n),
            m: 0.5 * (self.m + other.m),
            c: 0.0,
        }
    }
}

/// The quintic window, written out in a form that the engine does not use.
pub fn window(r: f64, [on, off]: [f64; 2]) -> f64 {
    let x = ((r - on) / (off - on)).clamp(0.0, 1.0);
    1.0 - 10.0 * x.powi(3) + 15.0 * x.powi(4) - 6.0 * x.powi(5)
}

/// Energy of atoms without a box in double precision. `window` is the same for all pairs, in units
/// of length.
pub fn cluster_energy(x: &[DVec3], kinds: &[usize], metals: &[Metal], range: [f64; 2]) -> f64 {
    let mut total = 0.0;
    for (i, p) in x.iter().enumerate() {
        let center = metals[kinds[i]];
        let mut density = 0.0;
        for (j, q) in x.iter().enumerate() {
            let r = p.distance(*q);
            if i == j || r >= range[1] {
                continue;
            }
            let pair = if kinds[i] == kinds[j] {
                center
            } else {
                center.mixed(metals[kinds[j]])
            };
            let s = window(r, range);
            total += 0.5 * s * pair.epsilon * (pair.a / r).powf(pair.n);
            density += s * (pair.a / r).powf(pair.m);
        }
        total -= center.c * center.epsilon * density.sqrt();
    }
    total
}

pub fn config(yaml: &str) -> SimulationConfig {
    let cfg = parse_yaml_config(yaml).unwrap();
    ensure_valid_config(&cfg).unwrap();
    cfg
}

/// `cells` conventional fcc cells of `metal` with lattice constant `spacing` (in units of `a`) and
/// a window in the same units.
pub fn crystal(metal: &Metal, cells: u32, spacing: f64, range: [f64; 2]) -> SimulationConfig {
    let edge = f64::from(cells) * spacing * metal.a;
    let name = metal.name;
    config(&format!(
        "simulation:
  count: {}
  threeDimensions: true
  boundary: periodic
  size: {{ width: {edge}, height: {edge}, depth: {edge} }}
  minGridSize: {}
  dT: 0.001
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 0
  maxForce: 100000
  maxVelocity: 1000
  initialCell:
    repeat: [{cells}, {cells}, {cells}]
    sites: [{{ at: [0, 0, 0] }}, {{ at: [0.5, 0.5, 0] }}, {{ at: [0.5, 0, 0.5] }}, {{ at: [0, 0.5, 0.5] }}]
particles:
  {name}: {{ mass: 1, radius: 0.35, distribution: 1 }}
interactions:
  suttonChen:
{}",
        4 * cells.pow(3),
        range[1] * metal.a,
        metal.rule(range),
    ))
}

/// Atoms at rest at given positions.
pub fn place(cfg: &SimulationConfig, x: &[DVec3], kinds: &[usize]) -> CpuSimulation {
    let particles = x
        .iter()
        .zip(kinds)
        .enumerate()
        .map(|(id, (p, &kind))| {
            let [x, y, z] = p.as_vec3().to_array();
            ParticleGpu {
                pos_radius: [x, y, z, 0.35],
                vel_inv_mass: [0.0, 0.0, 0.0, 1.0 / cfg.particles[kind].def.mass],
                meta: [kind as u32, id as u32, u32::MAX, 0],
                ..Default::default()
            }
        })
        .collect();
    CpuSimulation::from_particles(cfg, particles, vec![AuxParticleGpu::default(); x.len()], 7)
}

/// Atoms in a large box with open walls, so that nothing but the potential acts on them.
pub fn free_cluster(
    metals: &[Metal],
    x: &[DVec3],
    kinds: &[usize],
    range: [f64; 2],
) -> CpuSimulation {
    let mut yaml = format!(
        "simulation:
  count: {}
  threeDimensions: true
  boundary: reflect
  size: {{ width: 20, height: 20, depth: 20 }}
  minGridSize: {}
  maxForce: 1000000
particles:\n",
        x.len(),
        range[1]
    );
    for metal in metals {
        yaml += &format!("  {}: {{ mass: 1, radius: 0.35 }}\n", metal.name);
    }
    yaml += "interactions:\n  suttonChen:\n";
    for metal in metals {
        yaml += &metal.rule(range.map(|r| r / metal.a));
    }
    if let [first, second] = metals {
        yaml += &format!("    {}-{}: {{}}\n", first.name, second.name);
    }
    place(&config(&yaml), x, kinds)
}

/// A repeatable sequence of numbers in `[-1, 1)`.
pub fn noise(k: usize) -> f64 {
    let x = (k as f64 * 12.9898 + 4.1414).sin() * 43_758.545_3;
    2.0 * (x - x.floor()) - 1.0
}
