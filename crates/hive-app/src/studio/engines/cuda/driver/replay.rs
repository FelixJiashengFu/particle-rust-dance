//! Optional small CUDA graphs for repeated runs of the same integration plan.
//! Graphs reference device addresses, never the contents of a saved frame.
use super::ffi::GraphFns;
use super::handles::{CuGraphExec, CuStream};
use super::{Result, Scope};

pub(super) struct Graph {
    exec: Option<CuGraphExec>,
    fns: GraphFns,
    pub(super) steps: u32,
}

impl Drop for Graph {
    fn drop(&mut self) {
        if let Some(exec) = self.exec.take() {
            self.fns.graph_exec_destroy(exec);
        }
    }
}

impl Scope<'_> {
    pub(in super::super) fn invalidate_graph(&mut self) {
        self.dev.graph = None;
    }

    fn capture(
        &mut self,
        fns: GraphFns,
        steps: u32,
        step: &impl Fn(&Self) -> Result<()>,
    ) -> Result<()> {
        let stream = fns.stream_create(&self.dev.api)?;
        if let Err(err) = fns.stream_begin_capture(&self.dev.api, stream) {
            fns.stream_destroy(stream);
            return Err(err);
        }
        self.stream = stream;
        let recorded = (0..steps).try_for_each(|_| step(self));
        self.stream = CuStream::default_stream();
        let end_result = fns.stream_end_capture(&self.dev.api, stream);
        fns.stream_destroy(stream);
        let graph = end_result?;
        let exec = recorded.and_then(|()| fns.graph_instantiate(&self.dev.api, &graph));
        fns.graph_destroy(graph);
        let exec = exec?;
        self.dev.graph = Some(Graph {
            exec: Some(exec),
            fns,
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
        if let Some(fns) = self
            .dev
            .api
            .graphs()
            .filter(|f| passes > 0 && (prefer_graph || f.is_forced()))
        {
            let steps = passes.min(16);
            if self.dev.graph.as_ref().is_none_or(|g| g.steps != steps) {
                self.capture(fns, steps, &step)?;
            }
            if let Some(exec) = self.dev.graph.as_ref().and_then(|g| g.exec.as_ref()) {
                while remaining >= steps {
                    fns.graph_launch(&self.dev.api, exec, CuStream::default_stream())?;
                    remaining -= steps;
                }
            }
        } else {
            self.invalidate_graph();
        }
        (0..remaining).try_for_each(|_| step(self))
    }
}
