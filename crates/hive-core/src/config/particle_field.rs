//! Declarative table for numeric species fields reachable by parameter paths.

use super::reflection::normalize_ident;
use super::schema::ParticleDef;

macro_rules! assign_particle_field {
    ($slot:expr, direct, $value:expr) => {
        $slot = $value
    };
    ($slot:expr, min_mass, $value:expr) => {
        $slot = $value.max(1e-4)
    };
    ($slot:expr, nonneg, $value:expr) => {
        $slot = $value.max(0.0)
    };
}

macro_rules! define_particle_fields {
    (
        $(
            $field:ident => $variant:ident {
                name: $name:literal,
                set: $set:ident $(,)?
            }
        ),* $(,)?
    ) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub(crate) enum ParticleField {
            $($variant,)*
        }

        pub(super) fn parse_particle_field(name: &str) -> Option<ParticleField> {
            match normalize_ident(name).as_str() {
                $($name => Some(ParticleField::$variant),)*
                _ => None,
            }
        }

        impl ParticleField {
            pub(crate) const ALL: &'static [Self] = &[$(Self::$variant,)*];

            pub(crate) const fn canonical_name(self) -> &'static str {
                match self {
                    $(Self::$variant => $name,)*
                }
            }
        }

        impl ParticleDef {
            pub(super) fn set_field(&mut self, field: ParticleField, value: f32) {
                match field {
                    $(ParticleField::$variant => assign_particle_field!(self.$field, $set, value),)*
                }
            }

            pub(crate) fn field(&self, field: ParticleField) -> f32 {
                match field {
                    $(ParticleField::$variant => self.$field,)*
                }
            }
        }
    };
}

define_particle_fields! {
    mass => Mass { name: "mass", set: min_mass },
    radius => Radius { name: "radius", set: direct },
    distribution => Distribution { name: "distribution", set: nonneg },
    charge => Charge { name: "charge", set: direct },
}
