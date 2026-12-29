//! One local Python process per selected engine. Nothing from a YAML file is executable.
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, Stdio};
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::Duration;

use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;

use crate::python::interpreter;

#[derive(Deserialize)]
pub(super) struct Frame {
    pub step: u64,
    pub provider: String,
    pub positions: Vec<[f64; 3]>,
    pub velocities: Vec<[f32; 3]>,
    pub forces: Vec<[f32; 3]>,
    pub energy: f32,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Response {
    Error { error: String },
    Data(Frame),
}

pub(super) struct Worker {
    child: Child,
    requests: Sender<Vec<u8>>,
    frames: Receiver<Result<Frame>>,
    _dir: tempfile::TempDir,
}

impl Worker {
    pub fn start(path: &Path, count: usize) -> Result<Self> {
        let mut cmd = interpreter(path.to_str().context("Invalid Python path")?)?;
        let dir = tempfile::Builder::new()
            .prefix("particle-engine-")
            .tempdir()?;
        let (requests, input) = mpsc::channel::<Vec<u8>>();
        let (output, frames) = mpsc::channel();
        let child = cmd
            .current_dir(dir.path())
            .args(["-c", include_str!("worker.py")])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .context("Could not launch the selected Python interpreter")?;
        let mut worker = Self {
            child,
            requests,
            frames,
            _dir: dir,
        };
        let mut stdin = worker.child.stdin.take().context("Missing worker input")?;
        let stdout = worker
            .child
            .stdout
            .take()
            .context("Missing worker output")?;
        // Both writes and reads can block if a library hangs during initialization.
        std::thread::Builder::new().name("md-engine-io".into()).spawn(move || {
            let mut stdout = BufReader::new(stdout);
            for request in input {
                let result = (|| -> Result<Frame> {
                    stdin.write_all(&request)?;
                    stdin.write_all(b"\n")?;
                    stdin.flush()?;
                    let mut line = Vec::new();
                    let limit = (count * 512 + 8192) as u64;
                    stdout.by_ref().take(limit).read_until(b'\n', &mut line)?;
                    ensure!(line.last() == Some(&b'\n'), "Incomplete engine reply. Check Python, NumPy and the selected engine installation.");
                    match serde_json::from_slice(&line).context("Invalid engine reply")? {
                        Response::Error { error } => bail!("{error}"),
                        Response::Data(frame) => Ok(frame),
                    }
                })();
                let failed = result.is_err();
                if output.send(result).is_err() || failed {
                    break;
                }
            }
        })?;
        Ok(worker)
    }

    pub fn submit(&self, request: Vec<u8>) -> Result<()> {
        self.requests
            .send(request)
            .map_err(|_| anyhow::anyhow!("Engine exited"))
    }

    pub fn poll(&self) -> Result<Option<Frame>> {
        match self.frames.try_recv() {
            Ok(result) => result.map(Some),
            Err(mpsc::TryRecvError::Empty) => Ok(None),
            Err(mpsc::TryRecvError::Disconnected) => bail!("Engine exited"),
        }
    }

    pub fn receive(&self) -> Result<Frame> {
        self.frames
            .recv_timeout(Duration::from_secs(20))
            .context("Engine stopped responding")?
    }

    pub fn exchange(&self, request: Vec<u8>) -> Result<Frame> {
        self.submit(request)?;
        self.receive()
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
