//! Private CUDA driver boundary for the built-in solver. The application can
//! start without CUDA. Only the embedded, build-time PTX module is loaded.
mod ffi;
mod handles;
mod replay;

pub(super) use handles::CuDevicePtr;

use anyhow::{ensure, Context, Result};
use bytemuck::Pod;
use ffi::RawApi;
use handles::{CuContext, CuDevice, CuFunction, CuModule, CuStream, KernelArgs, LaunchGrid};
use std::ffi::CStr;
use std::io::Read;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Kernel {
    Clear,
    Drift,
    Pack,
    Coord,
    Angular,
    General,
    Lj1,
    Lj4,
    Lj8,
    Lj16,
    Totals,
    Bath,
    Fourier,
    Field,
}

pub(super) const KERNEL_NAMES: [&CStr; 14] = [
    c"clear_cells",
    c"drift_and_bin",
    c"pack_cells",
    c"coordination",
    c"angular",
    c"forces",
    c"fluid_1",
    c"fluid_4",
    c"fluid_8",
    c"fluid_16",
    c"totals",
    c"bath",
    c"fourier",
    c"field",
];

/// Decompress the embedded, build-time PTX module and verify NUL termination.
pub(super) fn decompress_embedded_ptx() -> Result<Vec<u8>> {
    let mut ptx = Vec::new();
    flate2::read::GzDecoder::new(include_bytes!("studio.ptx.gz").as_slice())
        .read_to_end(&mut ptx)?;
    ensure!(ptx.last() == Some(&0), "Invalid CUDA module");
    Ok(ptx)
}

pub(super) struct Device {
    // Drop before `api` even if the driver can no longer bind the context.
    graph: Option<replay::Graph>,
    api: RawApi,
    ctx: CuContext,
    ordinal: CuDevice,
    module: Option<CuModule>,
    kernels: [Option<CuFunction>; KERNEL_NAMES.len()],
    allocations: Vec<(u64, usize)>,
    pub(super) name: String,
}

// SAFETY: handles belong to a retained primary context, not a host thread.
// All access is exclusive. Each call binds and unbinds on the calling thread.
// Scope itself cannot be sent, so a context is never popped on a different thread.
unsafe impl Send for Device {}

pub(super) struct Scope<'a> {
    dev: &'a mut Device,
    stream: CuStream,
    _thread: std::marker::PhantomData<*mut ()>,
}

impl Device {
    pub(super) fn graph_steps(&self) -> u32 {
        self.graph.as_ref().map_or(0, |g| g.steps)
    }

    /// Keep the compiled module but never keep a stale simulation frame.
    pub(super) fn clear_storage(&mut self) -> Result<()> {
        let mut scope = self.enter()?;
        scope.invalidate_graph();
        while let Some((addr, _)) = scope.dev.allocations.pop() {
            scope.dev.api.mem_free(addr)?;
        }
        Ok(())
    }

    pub(super) fn new() -> Result<Self> {
        let api = RawApi::open()?;
        api.init()?;
        let dev = api.device_get(0)?;
        let gpu_name = api.device_name(dev)?;
        let major = api.device_attribute(75, dev)?;
        let minor = api.device_attribute(76, dev)?;
        ensure!(
            (major, minor) >= (7, 5),
            "CUDA requires compute capability 7.5 or newer"
        );
        if let Ok(expected) = std::env::var("PARTICLE_DANCE_EXPECT_GPU") {
            ensure!(
                gpu_name.contains(&expected),
                "Expected GPU {expected}, found {gpu_name}"
            );
        }
        let ctx = api.primary_ctx_retain(dev)?;
        let name = format!("Particle/Dance CUDA 0 / {gpu_name} / sm_{major}{minor}");
        let mut device = Self {
            graph: None,
            api,
            ctx,
            ordinal: dev,
            module: None,
            kernels: [None; KERNEL_NAMES.len()],
            allocations: Vec::new(),
            name,
        };
        device.enter()?.load_module()?;
        Ok(device)
    }

    pub(super) fn enter(&mut self) -> Result<Scope<'_>> {
        self.api.ctx_push(&self.ctx)?;
        Ok(Scope {
            dev: self,
            stream: CuStream::default_stream(),
            _thread: std::marker::PhantomData,
        })
    }
}

impl Scope<'_> {
    fn load_module(&mut self) -> Result<()> {
        let ptx = decompress_embedded_ptx()?;
        let d = &mut self.dev;
        let module = d.api.module_load_data(&ptx)?;
        for (dst, name) in d.kernels.iter_mut().zip(KERNEL_NAMES) {
            *dst = Some(d.api.module_get_function(&module, name)?);
        }
        d.module = Some(module);
        Ok(())
    }

    pub(super) fn alloc<T: Pod>(&mut self, n: usize) -> Result<CuDevicePtr<T>> {
        let bytes = std::mem::size_of::<T>()
            .checked_mul(n.max(1))
            .context("CUDA size overflow")?;
        let d = &mut self.dev;
        let ptr = d.api.mem_alloc::<T>(bytes)?;
        d.allocations.push((ptr.raw(), bytes));
        Ok(ptr)
    }

    pub(super) fn upload<T: Pod>(&mut self, items: &[T]) -> Result<CuDevicePtr<T>> {
        let ptr = self.alloc::<T>(items.len())?;
        self.write(ptr, items)?;
        Ok(ptr)
    }

    fn bounds<T>(&self, ptr: CuDevicePtr<T>, len: usize) -> Result<()> {
        let addr = ptr.raw();
        ensure!(
            self.dev
                .allocations
                .iter()
                .any(|&(base, bytes)| addr == base && len <= bytes),
            "CUDA copy outside allocation"
        );
        Ok(())
    }

    pub(super) fn write<T: Pod>(&self, ptr: CuDevicePtr<T>, items: &[T]) -> Result<()> {
        let len = std::mem::size_of_val(items);
        if len == 0 {
            return Ok(());
        }
        self.bounds(ptr, len)?;
        self.dev.api.memcpy_htod(ptr, items)
    }

    pub(super) fn read<T: Pod>(&self, ptr: CuDevicePtr<T>, items: &mut [T]) -> Result<()> {
        let len = std::mem::size_of_val(items);
        if len == 0 {
            return Ok(());
        }
        self.bounds(ptr, len)?;
        self.dev.api.memcpy_dtoh(items, ptr)
    }

    pub(super) fn launch<T>(
        &self,
        k: Kernel,
        threads: u32,
        block: u32,
        state: CuDevicePtr<T>,
        slot: u32,
        option: u32,
    ) -> Result<()> {
        let ix = k as usize;
        let func = self.dev.kernels[ix].context("CUDA kernel not loaded")?;
        self.dev.api.launch_kernel(
            func,
            KERNEL_NAMES[ix],
            LaunchGrid {
                grid_x: threads.div_ceil(block),
                block_x: block,
                stream: self.stream,
            },
            KernelArgs {
                state,
                slot,
                option,
            },
        )
    }
}

impl Drop for Scope<'_> {
    fn drop(&mut self) {
        self.dev.api.ctx_pop();
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        if self.api.ctx_push_ok(&self.ctx) {
            self.graph = None;
            for &(addr, _) in self.allocations.iter().rev() {
                self.api.mem_free_unchecked(addr);
            }
            if let Some(module) = self.module.take() {
                self.api.module_unload(module);
            }
            self.api.ctx_pop();
        }
        self.api.primary_ctx_release(self.ordinal);
    }
}
