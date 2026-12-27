//! Scalars of a species that a parameter path can reach.

use super::reflection::normalize_ident;

pub(super) fn parse_particle_field(name: &str) -> Option<ParticleField> {
    match normalize_ident(name).as_str() {
        "radius" => Some(ParticleField::Radius),
        "mass" => Some(ParticleField::Mass),
        "charge" => Some(ParticleField::Charge),
        "distribution" => Some(ParticleField::Distribution),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ParticleField {
    Radius,
    Mass,
    Charge,
    Distribution,
}

impl ParticleField {
    pub(crate) fn canonical_name(self) -> &'static str {
        match self {
            Self::Radius => "radius",
            Self::Mass => "mass",
            Self::Charge => "charge",
            Self::Distribution => "distribution",
        }
    }
}
