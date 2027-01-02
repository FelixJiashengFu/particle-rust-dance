//! Initialize the driver off the UI thread. Snapshot the current simulation
//! only once the module is ready, including after cancelling an earlier request.
use super::driver::Device;
use super::Simulation;
use anyhow::{bail, Result};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::{Duration, Instant};

#[derive(Default)]
pub(in crate::studio::engines) struct Cache {
    ready: Option<Device>,
    waiting: Option<(Receiver<Result<Device>>, Instant)>,
}

impl Cache {
    pub(in crate::studio::engines) fn cancel(&mut self) {
        self.waiting = None;
    }
    pub(in crate::studio::engines) fn prepare(&mut self) -> Result<bool> {
        if self.ready.is_some() {
            return Ok(true);
        }
        if let Some((receiver, start)) = self.waiting.take() {
            match receiver.try_recv() {
                Ok(result) => {
                    self.ready = Some(result?);
                    return Ok(true);
                }
                Err(TryRecvError::Empty) if start.elapsed() < Duration::from_secs(45) => {
                    self.waiting = Some((receiver, start));
                }
                Err(TryRecvError::Empty) => bail!("CUDA initialization timed out"),
                Err(TryRecvError::Disconnected) => bail!("CUDA initialization stopped"),
            }
        } else {
            let (tx, rx) = mpsc::sync_channel(1);
            std::thread::Builder::new()
                .name("cuda-init".into())
                .spawn(move || {
                    let _ = tx.send(Device::new());
                })?;
            self.waiting = Some((rx, Instant::now()));
        }
        Ok(false)
    }
    pub(super) fn take(&mut self) -> Result<Device> {
        self.ready.take().map_or_else(Device::new, Ok)
    }
    pub(in crate::studio::engines) fn park(&mut self, old: Simulation) {
        let mut device = old.device;
        if device.clear_storage().is_ok() {
            if let Some(name) = device.name.strip_suffix(" + host events") {
                device.name = name.to_string();
            }
            self.ready = Some(device);
        }
    }

    #[cfg(test)]
    pub(super) fn is_waiting(&self) -> bool {
        self.waiting.is_some()
    }

    #[cfg(test)]
    pub(super) fn is_ready(&self) -> bool {
        self.ready.is_some()
    }

    #[cfg(test)]
    pub(super) fn set_waiting(&mut self, receiver: Receiver<Result<Device>>, started: Instant) {
        self.waiting = Some((receiver, started));
    }
}
