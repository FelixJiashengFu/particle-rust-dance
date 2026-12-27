//! Parameters of the Sutton-Chen potential for metals, and the values of unlike pairs.
//!
//! H. Rafii-Tabar and A. P. Sutton, Philos. Mag. Lett. 63, 217 (1991),
//! doi:10.1080/09500839108205994, build alloys from the parameters of the pure metals. Rafii-Tabar
//! gives the rules as equations 39 to 41 of https://arxiv.org/abs/1806.06291: arithmetic means of
//! both exponents and geometric means of `a` and `epsilon`. The embedding energy keeps the
//! coefficient `c epsilon` of the metal at its center.
//!
//! The checks also apply when an engine is constructed without the YAML validation pass.
use std::collections::BTreeMap;

use anyhow::{bail, ensure, Result};

use crate::config::{normalize_ident, ForceKind, PairwiseForceRule, SimulationConfig};
use crate::gpu_types::{PairInteractionGpu, PAIR_SUTTON_CHEN};

use super::switching::{Pair, Switch};

/// Largest accepted exponent. The published ones end at 14. At the shortest ratio that the kernels
/// resolve, `20^20` still leaves single precision room for the force.
const MAX_EXPONENT: f32 = 20.0;

/// Every parameter of one pair of metal species, given or mixed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MetalPair {
    pub(crate) epsilon: f32,
    pub(crate) a: f32,
    pub(crate) n: f32,
    pub(crate) m: f32,
    /// `c epsilon` of a like pair, zero for unlike species.
    pub(crate) strength: f32,
    pub(super) on: f32,
    pub(super) off: f32,
}

/// What one rule states itself.
#[derive(Default)]
struct Given {
    epsilon: Option<f32>,
    a: Option<f32>,
    n: Option<f32>,
    m: Option<f32>,
    c: Option<f32>,
    on: Option<f32>,
    off: Option<f32>,
}

impl Given {
    fn read(rule: &PairwiseForceRule) -> Result<Self> {
        let [a, b] = &rule.pair;
        let mut given = Self::default();
        for (key, &value) in &rule.params {
            let slot = match normalize_ident(key).as_str() {
                "epsilon" => &mut given.epsilon,
                "a" => &mut given.a,
                "n" => &mut given.n,
                "m" => &mut given.m,
                "c" => &mut given.c,
                "switchon" => &mut given.on,
                "switchoff" => &mut given.off,
                _ => bail!("unrecognized suttonChen parameter {key} for {a}-{b}"),
            };
            ensure!(
                value.is_finite() && (value > 0.0 || (value == 0.0 && key_is_switch_on(key))),
                "suttonChen {a}-{b} needs a finite, positive {key}"
            );
            ensure!(
                slot.replace(value).is_none(),
                "duplicate suttonChen parameter {key} for {a}-{b}"
            );
        }
        Ok(given)
    }

    /// A pure metal has nothing to fall back on.
    fn like_pair(&self, name: &str) -> Result<MetalPair> {
        let need = |value: Option<f32>, key: &str| {
            match value {
            Some(value) => Ok(value),
            None => bail!(
                "suttonChen {name}-{name} needs {key}. The potential has no defaults, and its long tail needs the window switchOn/switchOff"
            ),
        }
        };
        let epsilon = need(self.epsilon, "epsilon")?;
        Ok(MetalPair {
            epsilon,
            a: need(self.a, "a")?,
            n: need(self.n, "n")?,
            m: need(self.m, "m")?,
            strength: need(self.c, "c")? * epsilon,
            on: need(self.on, "switchOn")?,
            off: need(self.off, "switchOff")?,
        })
    }

    fn unlike_pair(&self, [a, b]: &[String; 2], pure: [MetalPair; 2]) -> Result<MetalPair> {
        ensure!(
            self.c.is_none(),
            "suttonChen {a}-{b} cannot have c. The embedding energy takes c and epsilon from {a}-{a} and {b}-{b}"
        );
        ensure!(
            self.on.is_some() == self.off.is_some(),
            "suttonChen {a}-{b} needs both switchOn and switchOff, or neither for the means of {a}-{a} and {b}-{b}"
        );
        let [p, q] = pure;
        let mean = |x: f32, y: f32| 0.5 * (x + y);
        let geometric = |x: f32, y: f32| (f64::from(x) * f64::from(y)).sqrt() as f32;
        Ok(MetalPair {
            epsilon: self.epsilon.unwrap_or(geometric(p.epsilon, q.epsilon)),
            a: self.a.unwrap_or(geometric(p.a, q.a)),
            n: self.n.unwrap_or(mean(p.n, q.n)),
            m: self.m.unwrap_or(mean(p.m, q.m)),
            strength: 0.0,
            on: self.on.unwrap_or(mean(p.on, q.on)),
            off: self.off.unwrap_or(mean(p.off, q.off)),
        })
    }
}

fn key_is_switch_on(key: &str) -> bool {
    normalize_ident(key) == "switchon"
}

impl SimulationConfig {
    /// The rules for metals by pair of species, with the mixed values filled in.
    pub(crate) fn metal_pairs(&self) -> Result<BTreeMap<Pair, MetalPair>> {
        let mut pairs = BTreeMap::new();
        if !self.has_sutton_chen() {
            return Ok(pairs);
        }
        ensure!(
            !self.requires_local_count(),
            "suttonChen cannot be combined with tersoff_simple or tersoff_conservative. Both keep their own state of the surroundings with every atom"
        );
        let rules = || {
            self.pairwise
                .iter()
                .filter(|r| r.kind == ForceKind::SuttonChen)
        };
        // The pure metals first, because the unlike pairs refer to them.
        for like in [true, false] {
            for rule in rules().filter(|r| (r.pair[0] == r.pair[1]) == like) {
                let [a, b] = &rule.pair;
                let (Some(i), Some(j)) = (self.species_index(a), self.species_index(b)) else {
                    continue;
                };
                let given = Given::read(rule)?;
                let pair = if like {
                    given.like_pair(a)?
                } else {
                    let (Some(p), Some(q)) = (pairs.get(&(i, i)), pairs.get(&(j, j))) else {
                        bail!("suttonChen {a}-{b} needs rules for {a}-{a} and {b}-{b}, which hold the strength c of the embedding energy");
                    };
                    given.unlike_pair(&rule.pair, [*p, *q])?
                };
                ensure!(
                    pair.n > pair.m && pair.n <= MAX_EXPONENT,
                    "suttonChen {a}-{b} needs exponents m < n <= {MAX_EXPONENT}, got n = {} and m = {}",
                    pair.n,
                    pair.m
                );
                ensure!(
                    pairs.insert((i.min(j), i.max(j)), pair).is_none(),
                    "duplicate suttonChen rule for {a}-{b}"
                );
            }
        }
        Ok(pairs)
    }

    /// The windows of all metal pairs. Every pair must have one, because the density falls off as
    /// slowly as `r^-6` and would otherwise end at the edge of the neighbor search.
    pub(super) fn metal_windows(&self) -> Result<BTreeMap<Pair, Switch>> {
        self.metal_pairs()?
            .into_iter()
            .map(|(key, pair)| {
                let window = Switch {
                    terms: PAIR_SUTTON_CHEN,
                    on: pair.on,
                    off: pair.off,
                };
                let [a, b] = [key.0, key.1].map(|i| self.particles[i].name.as_str());
                window.check(self, &format!("suttonChen {a}-{b}"))?;
                Ok((key, window))
            })
            .collect()
    }

    pub(super) fn pack_metal_pairs(&self, table: &mut [PairInteractionGpu]) -> Result<()> {
        let n = self.particles.len();
        for ((i, j), pair) in self.metal_pairs()? {
            for idx in [i * n + j, j * n + i] {
                let entry = &mut table[idx];
                entry.meta[0] |= PAIR_SUTTON_CHEN;
                entry.tersoff_a = [pair.epsilon, pair.a, pair.n, pair.m];
                entry.tersoff_b = [pair.strength, 0.0, 0.0, 0.0];
            }
        }
        Ok(())
    }
}
