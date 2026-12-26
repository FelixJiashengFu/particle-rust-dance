use super::{ValidationLevel, ValidationMessage};
use crate::{ForceKind, IntegratorMode, SimulationConfig};

pub(super) fn validate(cfg: &SimulationConfig, msgs: &mut Vec<ValidationMessage>) {
    let s = &cfg.simulation;
    if !cfg
        .individual
        .iter()
        .any(|r| r.kind == ForceKind::MagneticField)
    {
        return;
    }
    let mut emit = |level, message| msgs.push(ValidationMessage { level, message });
    if !s.magnetic_rotation {
        emit(ValidationLevel::Warning,
            "The explicit magnetic force can change kinetic energy. Set simulation.magneticRotation to true for midpoint rotation.".into());
        return;
    }
    if s.integrator == IntegratorMode::Minimize {
        emit(ValidationLevel::Error,
            "simulation.magneticRotation requires dynamic integration. Choose VelocityVerlet or Langevin.".into());
    }
    for (sp, def) in cfg.to_gpu_species().iter().zip(&cfg.particles) {
        let Some(field) = sp.rotation_field() else {
            continue;
        };
        let name = &def.name;
        if !field.is_finite() || !(field * s.dt * sp.phys[2]).is_finite() {
            emit(
                ValidationLevel::Error,
                format!(
                    "magneticRotation overflows for {name}. Reduce the field, charge or time step."
                ),
            );
        } else if field.as_dvec3().length() * f64::from(s.dt) * f64::from(sp.phys[2]) > 0.5 {
            emit(ValidationLevel::Warning,
                format!("{name} rotates by more than 0.5 radian per time step in the field. Reduce dT and compare the phase."));
        }
        if sp.phys[3].abs() <= 1e-6 {
            emit(ValidationLevel::Warning,
                format!("The legacy field convention gives {name} unit charge when |charge| <= 1e-6. Target the field at charged species only."));
        }
    }
}
