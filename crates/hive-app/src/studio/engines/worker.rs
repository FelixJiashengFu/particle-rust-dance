//! One local Python process per selected engine. Nothing from a YAML file is executable.
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, Stdio};
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;

use crate::python::interpreter;

#[derive(Debug)]
pub(super) struct Frame {
    pub received: Instant,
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
    Error {
        error: String,
    },
    Data {
        step: u64,
        count: usize,
        provider: String,
        energy: f32,
    },
}

/// Read exactly the three blocks the requested model needs. A size from the
/// subprocess never determines an allocation or consumes bytes of the next frame.
fn read_frame(input: &mut impl BufRead, expected: usize) -> Result<Frame> {
    let mut line = Vec::with_capacity(128);
    input.take(8192).read_until(b'\n', &mut line)?;
    ensure!(
        line.last() == Some(&b'\n'),
        "Incomplete engine reply. Check Python, NumPy and the selected engine installation."
    );
    let (step, provider, energy) =
        match serde_json::from_slice(&line).context("Invalid engine reply")? {
            Response::Error { error } => bail!("{error}"),
            Response::Data {
                step,
                count,
                provider,
                energy,
            } => {
                ensure!(
                    count == expected && energy.is_finite(),
                    "Inconsistent engine header"
                );
                (step, provider, energy)
            }
        };
    let mut frame = Frame {
        received: Instant::now(),
        step,
        provider,
        energy,
        positions: vec![[0.; 3]; expected],
        velocities: vec![[0.; 3]; expected],
        forces: vec![[0.; 3]; expected],
    };
    input.read_exact(bytemuck::cast_slice_mut(&mut frame.positions))?;
    input.read_exact(bytemuck::cast_slice_mut(&mut frame.velocities))?;
    input.read_exact(bytemuck::cast_slice_mut(&mut frame.forces))?;
    #[cfg(target_endian = "big")]
    {
        for x in frame.positions.iter_mut().flatten() {
            *x = f64::from_bits(x.to_bits().swap_bytes());
        }
        for x in frame
            .velocities
            .iter_mut()
            .chain(&mut frame.forces)
            .flatten()
        {
            *x = f32::from_bits(x.to_bits().swap_bytes());
        }
    }
    ensure!(
        frame.positions.iter().flatten().all(|v| v.is_finite())
            && frame
                .velocities
                .iter()
                .chain(&frame.forces)
                .flatten()
                .all(|v| v.is_finite()),
        "Non-finite engine frame"
    );
    frame.received = Instant::now();
    Ok(frame)
}

pub(super) struct Worker {
    child: Child,
    requests: Sender<Vec<u8>>,
    frames: Receiver<Result<Frame>>,
    _dir: tempfile::TempDir,
}

// The local CUDA build can start the official LAMMPS/Kokkos library in WSL.
// The process environment is controlled by the launcher, never by a model.
fn command(path: Option<&Path>, provider: &str) -> Result<std::process::Command> {
    if provider == "lammps" && std::env::var_os("PARTICLE_DANCE_LAMMPS_WSL").is_some() {
        #[cfg(not(windows))]
        bail!("The WSL launcher is only supported on Windows");
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            let root = std::env::var("PARTICLE_DANCE_LAMMPS_WSL")?;
            ensure!(
                (root.starts_with('/') || root == "home")
                    && !root.contains("..")
                    && root
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"/._-".contains(&b)),
                "Invalid WSL engine root"
            );
            let mode =
                std::env::var("PARTICLE_DANCE_KOKKOS_MODE").unwrap_or_else(|_| "mixed".to_owned());
            ensure!(
                matches!(mode.as_str(), "mixed" | "double" | "single" | "cpu"),
                "Unknown Kokkos mode"
            );
            let system = std::env::var_os("SystemRoot").context("Missing Windows root")?;
            let mut cmd = std::process::Command::new(Path::new(&system).join("System32/wsl.exe"));
            let (cwd, entry) = if root == "home" {
                (
                    "~",
                    ".local/share/particle-dance/lammps-kk-20260930/run-kk.sh",
                )
            } else {
                (root.as_str(), "./run-kk.sh")
            };
            cmd.args([
                "-d",
                "Ubuntu",
                "--cd",
                cwd,
                "--exec",
                "/bin/bash",
                entry,
                &mode,
                "--binary-v1",
            ]);
            cmd.creation_flags(0x0800_0000);
            return Ok(cmd);
        }
    }
    let path = path.context("No Python interpreter selected")?;
    let mut cmd = interpreter(path.to_str().context("Invalid Python path")?)?;
    cmd.args(["-c", include_str!("worker.py"), "--binary-v1"]);
    Ok(cmd)
}

impl Worker {
    pub fn start(path: Option<&Path>, count: usize, provider: &str) -> Result<Self> {
        let mut cmd = command(path, provider)?;
        let dir = tempfile::Builder::new()
            .prefix("particle-engine-")
            .tempdir()?;
        let (requests, input) = mpsc::channel::<Vec<u8>>();
        let (output, frames) = mpsc::channel();
        let child = cmd
            .current_dir(dir.path())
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
        std::thread::Builder::new()
            .name("md-engine-io".into())
            .spawn(move || {
                let mut stdout = BufReader::new(stdout);
                for request in input {
                    let result = (|| -> Result<Frame> {
                        stdin.write_all(&request)?;
                        stdin.write_all(b"\n")?;
                        stdin.flush()?;
                        read_frame(&mut stdout, count)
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

    pub fn receive_within(&self, limit: Duration) -> Result<Option<Frame>> {
        match self.frames.recv_timeout(limit) {
            Ok(value) => value.map(Some),
            Err(mpsc::RecvTimeoutError::Timeout) => Ok(None),
            Err(mpsc::RecvTimeoutError::Disconnected) => bail!("Engine exited"),
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn packet() -> Vec<u8> {
        let mut bytes =
            b"{\"provider\":\"test\",\"count\":1,\"step\":17,\"energy\":-3.5}\n".to_vec();
        for x in [0.25f64, -2., 5.5] {
            bytes.extend(x.to_le_bytes());
        }
        for x in [-2.5f32, 1., 2., 3., 4., 5.] {
            bytes.extend(x.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn frame_reads_span_fragments_without_consuming_the_next_frame() {
        let bytes = packet().repeat(2);
        let mut reader = BufReader::with_capacity(5, bytes.as_slice());
        for _ in 0..2 {
            let f = read_frame(&mut reader, 1).unwrap();
            assert_eq!((f.step, f.energy), (17, -3.5));
            assert_eq!(f.positions, [[0.25, -2., 5.5]]);
            assert_eq!(f.velocities, [[-2.5, 1., 2.]]);
            assert_eq!(f.forces, [[3., 4., 5.]]);
        }
        assert!(read_frame(&mut reader, 1).is_err());
    }

    #[test]
    fn invalid_worker_payloads_fail_before_any_state_is_committed() {
        let bytes = packet();
        assert!(read_frame(&mut bytes.as_slice(), 2).is_err());
        for len in 0..bytes.len() {
            assert!(read_frame(&mut &bytes[..len], 1).is_err());
        }
        for end in [0, 12, 24] {
            let mut bad = packet();
            let pos = bad.len() - end - 8;
            bad[pos..pos + 8].fill(0xff);
            assert!(read_frame(&mut bad.as_slice(), 1).is_err());
        }
        let mut oversized = vec![b' '; 8192];
        oversized.extend(bytes);
        assert!(read_frame(&mut oversized.as_slice(), 1).is_err());
        let error = read_frame(&mut &b"{\"error\":\"package unavailable\"}\n"[..], 1).unwrap_err();
        assert_eq!(error.to_string(), "package unavailable");
    }
}
