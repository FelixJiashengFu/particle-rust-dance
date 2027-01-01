use super::command::{export, load_xyz_frame, read_run_dir};
use super::dynamics::Frame;
use super::network::Model;
use anyhow::{bail, Context, Result};
use std::path::PathBuf;
use std::sync::{mpsc, Arc};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum DialogKey {
    Export,
    LoadXyz,
    LoadRun,
}

pub(super) enum Outcome {
    Loaded(PathBuf, Vec<Frame>),
    Saved(PathBuf, usize),
}

pub(super) struct Job(mpsc::Receiver<Result<Outcome>>);

impl Job {
    pub(super) fn start(
        key: DialogKey,
        path: PathBuf,
        model: Arc<Model>,
        selection: &[Frame],
        ctx: &egui::Context,
    ) -> Result<Self> {
        let frames = if key == DialogKey::Export {
            selection.to_vec()
        } else {
            Vec::new()
        };
        let (tx, rx) = mpsc::channel();
        let wake = ctx.clone();
        std::thread::Builder::new()
            .name("deepmd-files".into())
            .spawn(move || {
                let result = match key {
                    DialogKey::LoadXyz => load_xyz_frame(&model, &path)
                        .context("Load XYZ failed")
                        .map(|frame| Outcome::Loaded(path, vec![frame])),
                    DialogKey::LoadRun => read_run_dir(&model, &path)
                        .context("Load run failed")
                        .map(|frames| Outcome::Loaded(path, frames)),
                    DialogKey::Export => save_run(path, &frames),
                };
                let _ = tx.send(result);
                wake.request_repaint();
            })?;
        Ok(Self(rx))
    }

    pub(super) fn poll(&self) -> Option<Result<Outcome>> {
        match self.0.try_recv() {
            Ok(outcome) => Some(outcome),
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => {
                Some(Err(anyhow::anyhow!("DeePMD worker stopped")))
            }
        }
    }
}

fn save_run(parent: PathBuf, frames: &[Frame]) -> Result<Outcome> {
    for i in 1..=1000 {
        let dir = if i == 1 {
            parent.join("cyclohexane-deepmd")
        } else {
            parent.join(format!("cyclohexane-deepmd-{i}"))
        };
        match dir.symlink_metadata() {
            Ok(_) => continue,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                export(&dir, frames)?;
                return Ok(Outcome::Saved(dir, frames.len()));
            }
            Err(e) => return Err(e).context("Checking the export directory"),
        }
    }
    bail!("Choose another export folder")
}
