use std::fmt;
use std::ops::Deref;

use crate::config::{RuntimeOverrides, SimField, SimulationConfig};

use super::validation::{check_finite, validate_config};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValidationLevel {
    Info,
    Warning,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationMessage {
    pub level: ValidationLevel,
    pub message: String,
}

/// Error returned when a `SimulationConfig` fails `validate_config` with one or more `Error` diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationError {
    messages: Vec<ValidationMessage>,
}
impl std::error::Error for ValidationError {}

impl ValidationError {
    pub fn messages(&self) -> &[ValidationMessage] {
        &self.messages
    }

    pub fn errors(&self) -> impl Iterator<Item = &ValidationMessage> {
        self.messages
            .iter()
            .filter(|m| m.level == ValidationLevel::Error)
    }
}

impl fmt::Display for ValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let errs: Vec<&str> = self.errors().map(|m| m.message.as_str()).collect();
        write!(
            f,
            "Configuration validation failed with {} error(s): {}",
            errs.len(),
            errs.join("; ")
        )
    }
}

impl RuntimeOverrides {
    /// Check raw edits before rounding, clamping, or applying a higher-priority alias.
    /// Otherwise a non-finite input can silently turn into a valid integer or lower bound.
    pub fn validate_finite(&self) -> Result<(), ValidationError> {
        let mut messages = Vec::new();
        for &field in SimField::ALL {
            if let Some(value) = self.sim.value(field) {
                check_finite(&mut messages, field.canonical_path(), value as f32);
            }
        }
        for (path, &value) in &self.params {
            check_finite(&mut messages, path, value);
        }
        if messages.is_empty() {
            Ok(())
        } else {
            Err(ValidationError { messages })
        }
    }
}

/// Typed error returned when applying [`RuntimeOverrides`] to a simulation engine fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OverrideUpdateError {
    /// The resulting effective configuration failed [`ValidatedConfig::try_new`].
    InvalidConfig(ValidationError),
    /// The override passed config validation but exceeded a GPU device or buffer limit.
    GpuLimitExceeded(String),
    /// Failed to prepare pair or three-body tables before accepting an override.
    InteractionTable(String),
}

impl fmt::Display for OverrideUpdateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(err) => write!(f, "{err}"),
            Self::GpuLimitExceeded(msg) => write!(f, "GPU limit exceeded: {msg}"),
            Self::InteractionTable(msg) => write!(f, "Interaction table error: {msg}"),
        }
    }
}

impl std::error::Error for OverrideUpdateError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidConfig(err) => Some(err),
            Self::GpuLimitExceeded(_) | Self::InteractionTable(_) => None,
        }
    }
}

impl From<ValidationError> for OverrideUpdateError {
    fn from(err: ValidationError) -> Self {
        Self::InvalidConfig(err)
    }
}

/// A `SimulationConfig` guaranteed to have passed `validate_config` with zero `ValidationLevel::Error` diagnostics.
///
/// The only way to construct a `ValidatedConfig` is through `ValidatedConfig::try_new` (or `TryFrom<SimulationConfig>`).
#[derive(Debug, Clone, PartialEq)]
pub struct ValidatedConfig {
    config: SimulationConfig,
    diagnostics: Vec<ValidationMessage>,
}

impl ValidatedConfig {
    /// Validates `config` and returns `Ok(ValidatedConfig)` if there are zero `ValidationLevel::Error` messages.
    /// Non-blocking `Warning` and `Info` messages are preserved in `diagnostics()`.
    pub fn try_new(config: SimulationConfig) -> std::result::Result<Self, ValidationError> {
        let diagnostics = validate_config(&config);
        if diagnostics
            .iter()
            .any(|m| m.level == ValidationLevel::Error)
        {
            return Err(ValidationError {
                messages: diagnostics,
            });
        }
        Ok(Self {
            config,
            diagnostics,
        })
    }

    pub fn inner(&self) -> &SimulationConfig {
        &self.config
    }

    pub fn into_inner(self) -> SimulationConfig {
        self.config
    }

    pub fn diagnostics(&self) -> &[ValidationMessage] {
        &self.diagnostics
    }

    /// Applies `overrides` to the inner config and re-validates the resulting configuration.
    pub fn apply_overrides(
        &self,
        overrides: &RuntimeOverrides,
    ) -> std::result::Result<Self, ValidationError> {
        overrides.validate_finite()?;
        Self::try_new(self.config.apply_overrides(overrides))
    }
}

impl TryFrom<SimulationConfig> for ValidatedConfig {
    type Error = ValidationError;

    fn try_from(config: SimulationConfig) -> std::result::Result<Self, Self::Error> {
        Self::try_new(config)
    }
}

impl Deref for ValidatedConfig {
    type Target = SimulationConfig;

    fn deref(&self) -> &Self::Target {
        &self.config
    }
}

impl AsRef<SimulationConfig> for ValidatedConfig {
    fn as_ref(&self) -> &SimulationConfig {
        &self.config
    }
}
