//! Decide what to retain before allocating any per-particle columns.
use anyhow::{bail, ensure, Result};

#[derive(Clone, Copy)]
pub(crate) struct StepWindow {
    start: Option<u64>,
    stop: Option<u64>,
}

impl StepWindow {
    pub(crate) fn new(start: Option<u64>, stop: Option<u64>) -> Result<Self> {
        if let (Some(start), Some(stop)) = (start, stop) {
            ensure!(
                stop >= start,
                "Invalid step window: stop step ({stop}) must be >= start step ({start})"
            );
        }
        Ok(Self { start, stop })
    }

    pub(crate) fn contains(self, step: u64) -> bool {
        self.start.is_none_or(|start| step >= start) && self.stop.is_none_or(|stop| step <= stop)
    }

    pub(crate) fn empty(self, min_step: u64, max_step: u64) -> anyhow::Error {
        let bound = |step: Option<u64>| step.map_or_else(|| "*".to_string(), |s| s.to_string());
        anyhow::anyhow!(
            "No trajectory frames fall within step window [{}..={}] (available steps: {min_step}..={max_step})",
            bound(self.start), bound(self.stop)
        )
    }
}

#[derive(Clone, Copy)]
pub(super) enum Selection {
    All,
    Single(Option<usize>),
    Window {
        steps: StepWindow,
        through: Option<usize>,
    },
}

impl Selection {
    pub(super) fn keeps(self, step: u64, retained: usize) -> bool {
        match self {
            Self::Window { steps, through } => {
                steps.contains(step) && through.is_none_or(|last| retained <= last)
            }
            _ => true,
        }
    }
}

/// Read an inclusive step range and keep at most the frames through the specified
/// zero-based index within that range. A filtered scan still checks all rows and
/// collects file-wide species metadata. It does not assume steps are ordered.
pub fn read_extended_xyz_window(
    path: &std::path::Path,
    start: Option<u64>,
    stop: Option<u64>,
    through: Option<usize>,
) -> Result<Vec<super::ExtendedXyzFrame>> {
    use super::{
        window_reader, Limits, MAX_TRAJECTORY_BYTES, MAX_TRAJECTORY_FRAMES,
        MAX_TRAJECTORY_TOTAL_PARTICLES,
    };
    if start.is_none() && stop.is_none() && through.is_none() {
        return super::read_extended_xyz_frames(path);
    }
    let steps = StepWindow::new(start, stop)?;
    let limits = Limits {
        frames: MAX_TRAJECTORY_FRAMES,
        particles: MAX_TRAJECTORY_TOTAL_PARTICLES,
        bytes: usize::try_from(MAX_TRAJECTORY_BYTES).unwrap_or(usize::MAX),
    };
    let reader = window_reader(path)?;
    let name = path.display().to_string();
    let (_, frames) =
        super::parse_selected(reader, &limits, Selection::Window { steps, through }, &name)?;
    if let Some(index) = through {
        let available = frames.len();
        if index >= available {
            bail!("Frame index {index} is out of range: trajectory has {available} frame(s) (valid indices: 0..={})", available - 1);
        }
    }
    Ok(frames)
}
