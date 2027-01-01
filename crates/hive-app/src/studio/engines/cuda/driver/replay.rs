//! Optional small CUDA graphs for repeated runs of the same integration plan.
//! Graphs reference device addresses, never the contents of a saved frame.
use super::{null_mut, Handle, Library, Result, Scope, Status};

type Destroy = unsafe extern "system" fn(Handle) -> Status;

#[derive(Clone, Copy)]
pub(super) struct Functions {
    forced: bool,
    create_stream: unsafe extern "system" fn(*mut Handle, u32) -> Status,
    destroy_stream: Destroy,
    begin: unsafe extern "system" fn(Handle, i32) -> Status,
    end: unsafe extern "system" fn(Handle, *mut Handle) -> Status,
    instantiate: unsafe extern "system" fn(*mut Handle, Handle, u64) -> Status,
    destroy: Destroy,
    destroy_exec: Destroy,
    run: unsafe extern "system" fn(Handle, Handle) -> Status,
}

impl Functions {
    pub(super) fn load(lib: &Library) -> Option<Self> {
        if std::env::var("PARTICLE_DANCE_CUDA_GRAPHS").as_deref() == Ok("0") {
            return None;
        }
        // SAFETY: 64-bit CUDA Driver API declarations. Api retains the
        // library until after all streams, graphs and modules are released.
        unsafe {
            Some(Self {
                forced: std::env::var("PARTICLE_DANCE_CUDA_GRAPHS").as_deref() == Ok("1"),
                create_stream: *lib.get(b"cuStreamCreate\0").ok()?,
                destroy_stream: *lib.get(b"cuStreamDestroy_v2\0").ok()?,
                begin: *lib.get(b"cuStreamBeginCapture_v2\0").ok()?,
                end: *lib.get(b"cuStreamEndCapture\0").ok()?,
                instantiate: *lib.get(b"cuGraphInstantiateWithFlags\0").ok()?,
                destroy: *lib.get(b"cuGraphDestroy\0").ok()?,
                destroy_exec: *lib.get(b"cuGraphExecDestroy\0").ok()?,
                run: *lib.get(b"cuGraphLaunch\0").ok()?,
            })
        }
    }
}

pub(super) struct Graph {
    exec: Handle,
    destroy: Destroy,
    pub(super) steps: u32,
}

impl Drop for Graph {
    fn drop(&mut self) {
        // SAFETY: one owning handle. Device clears this before freeing storage
        // or unloading the driver, even if the last synchronization failed.
        unsafe { (self.destroy)(self.exec) };
    }
}

impl Scope<'_> {
    pub(in super::super) fn invalidate_graph(&mut self) {
        self.dev.graph = None;
    }

    fn capture(
        &mut self,
        f: Functions,
        steps: u32,
        step: &impl Fn(&Self) -> Result<()>,
    ) -> Result<()> {
        let mut stream = null_mut();
        let mut graph = null_mut();
        let mut exec = null_mut();
        // SAFETY: use a private non-blocking stream solely to record launches.
        // Always end an initiated capture, including on errors. No frame is
        // integrated until the executable is launched on the normal stream.
        unsafe {
            self.dev
                .api
                .check((f.create_stream)(&mut stream, 1), "create capture stream")?;
            let status = (f.begin)(stream, 1); // CU_STREAM_CAPTURE_MODE_THREAD_LOCAL
            if status != 0 {
                (f.destroy_stream)(stream);
                return self.dev.api.check(status, "begin graph");
            }
            self.stream = stream;
            let recorded = (0..steps).try_for_each(|_| step(self));
            self.stream = null_mut();
            let status = (f.end)(stream, &mut graph);
            (f.destroy_stream)(stream);
            self.dev.api.check(status, "end graph")?;
            let result = recorded.and_then(|()| {
                self.dev
                    .api
                    .check((f.instantiate)(&mut exec, graph, 0), "instantiate graph")
            });
            (f.destroy)(graph);
            result?;
        }
        self.dev.graph = Some(Graph {
            exec,
            destroy: f.destroy_exec,
            steps,
        });
        Ok(())
    }

    /// Record at most 16 steps. The tail uses ordinary launches. Neither a
    /// capture nor a failed launch may cause any steps to execute twice.
    pub(in super::super) fn repeat(
        &mut self,
        passes: u32,
        prefer_graph: bool,
        step: impl Fn(&Self) -> Result<()>,
    ) -> Result<()> {
        let mut remaining = passes;
        if let Some(f) = self
            .dev
            .api
            .graphs
            .filter(|f| passes > 0 && (prefer_graph || f.forced))
        {
            let steps = passes.min(16);
            if self.dev.graph.as_ref().is_none_or(|g| g.steps != steps) {
                self.capture(f, steps, &step)?;
            }
            if let Some(g) = &self.dev.graph {
                while remaining >= steps {
                    // SAFETY: graph refers only to this live device's buffers
                    // and functions, on the same ordered stream as readback.
                    self.dev
                        .api
                        .check(unsafe { (f.run)(g.exec, null_mut()) }, "launch graph")?;
                    remaining -= steps;
                }
            }
        } else {
            self.invalidate_graph();
        }
        (0..remaining).try_for_each(|_| step(self))
    }
}
