//! Private CUDA driver boundary for the built-in solver. The application can
//! start without CUDA. Only the embedded, build-time PTX module is loaded.
mod replay;
use anyhow::{anyhow, ensure, Context, Result};
use bytemuck::Pod;
use libloading::Library;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::io::Read;
use std::ptr::{null, null_mut};

type Handle = *mut c_void;
type Status = c_int;
type Address = u64;
type KernelFn = unsafe extern "system" fn(
    Handle,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    Handle,
    *mut Handle,
    *mut Handle,
) -> Status;

struct Api {
    init: unsafe extern "system" fn(c_uint) -> Status,
    device: unsafe extern "system" fn(*mut c_int, c_int) -> Status,
    name: unsafe extern "system" fn(*mut c_char, c_int, c_int) -> Status,
    attribute: unsafe extern "system" fn(*mut c_int, c_int, c_int) -> Status,
    retain: unsafe extern "system" fn(*mut Handle, c_int) -> Status,
    release: unsafe extern "system" fn(c_int) -> Status,
    push: unsafe extern "system" fn(Handle) -> Status,
    pop: unsafe extern "system" fn(*mut Handle) -> Status,
    load: unsafe extern "system" fn(*mut Handle, *const c_void) -> Status,
    unload: unsafe extern "system" fn(Handle) -> Status,
    lookup: unsafe extern "system" fn(*mut Handle, Handle, *const c_char) -> Status,
    allocate: unsafe extern "system" fn(*mut Address, usize) -> Status,
    free: unsafe extern "system" fn(Address) -> Status,
    send: unsafe extern "system" fn(Address, *const c_void, usize) -> Status,
    receive: unsafe extern "system" fn(*mut c_void, Address, usize) -> Status,
    launch: KernelFn,
    graphs: Option<replay::Functions>,
    error: unsafe extern "system" fn(Status, *mut *const c_char) -> Status,
    _driver: Library,
}

impl Api {
    fn open() -> Result<Self> {
        // SAFETY: load the OS-provided driver and keep the library alive for
        // the lifetime of every symbol. These are the 64-bit CUDA driver ABIs.
        unsafe {
            #[cfg(windows)]
            let lib = Library::from(
                libloading::os::windows::Library::load_with_flags("nvcuda.dll", 0x800)
                    .context("NVIDIA CUDA driver unavailable in System32")?,
            );
            #[cfg(not(windows))]
            let lib = Library::new("libcuda.so.1").context("NVIDIA CUDA driver unavailable")?;
            Ok(Self {
                init: *lib.get(b"cuInit\0")?,
                device: *lib.get(b"cuDeviceGet\0")?,
                name: *lib.get(b"cuDeviceGetName\0")?,
                attribute: *lib.get(b"cuDeviceGetAttribute\0")?,
                retain: *lib.get(b"cuDevicePrimaryCtxRetain\0")?,
                release: *lib.get(b"cuDevicePrimaryCtxRelease_v2\0")?,
                push: *lib.get(b"cuCtxPushCurrent_v2\0")?,
                pop: *lib.get(b"cuCtxPopCurrent_v2\0")?,
                load: *lib.get(b"cuModuleLoadData\0")?,
                unload: *lib.get(b"cuModuleUnload\0")?,
                lookup: *lib.get(b"cuModuleGetFunction\0")?,
                allocate: *lib.get(b"cuMemAlloc_v2\0")?,
                free: *lib.get(b"cuMemFree_v2\0")?,
                send: *lib.get(b"cuMemcpyHtoD_v2\0")?,
                receive: *lib.get(b"cuMemcpyDtoH_v2\0")?,
                launch: *lib.get(b"cuLaunchKernel\0")?,
                graphs: replay::Functions::load(&lib),
                error: *lib.get(b"cuGetErrorString\0")?,
                _driver: lib,
            })
        }
    }

    fn check(&self, code: Status, op: &str) -> Result<()> {
        if code == 0 {
            return Ok(());
        }
        let mut text = null();
        // SAFETY: the driver returns a static, null-terminated diagnostic.
        let msg = unsafe {
            if (self.error)(code, &mut text) == 0 && !text.is_null() {
                CStr::from_ptr(text).to_string_lossy()
            } else {
                "unknown CUDA error".into()
            }
        };
        Err(anyhow!("CUDA {op} ({code}): {msg}"))
    }
}

#[derive(Clone, Copy)]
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
const NAMES: [&CStr; 14] = [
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

pub(super) struct Device {
    // Drop before Api even if the driver can no longer bind the context.
    graph: Option<replay::Graph>,
    api: Api,
    ctx: Handle,
    ordinal: c_int,
    module: Handle,
    kernels: [Handle; NAMES.len()],
    allocations: Vec<(Address, usize)>,
    pub(super) name: String,
}

// SAFETY: handles belong to a retained primary context, not a host thread.
// All access is exclusive. Each call binds and unbinds on the calling thread.
// Scope itself cannot be sent, so a context is never popped on a different thread.
unsafe impl Send for Device {}

pub(super) struct Scope<'a> {
    dev: &'a mut Device,
    stream: Handle,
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
            // SAFETY: this scope owns the primary context and the address was
            // removed from the allocation list exactly once.
            scope
                .dev
                .api
                .check(unsafe { (scope.dev.api.free)(addr) }, "release buffer")?;
        }
        Ok(())
    }

    pub(super) fn new() -> Result<Self> {
        let api = Api::open()?;
        let mut dev = 0;
        let mut name = [0 as c_char; 192];
        let (mut major, mut minor) = (0, 0);
        let mut ctx = null_mut();
        // SAFETY: all outputs point to initialized stack storage of the declared type.
        let name = unsafe {
            api.check((api.init)(0), "initialization")?;
            api.check((api.device)(&mut dev, 0), "device 0")?;
            api.check((api.name)(name.as_mut_ptr(), 191, dev), "device name")?;
            api.check((api.attribute)(&mut major, 75, dev), "compute capability")?;
            api.check((api.attribute)(&mut minor, 76, dev), "compute capability")?;
            ensure!(
                (major, minor) >= (7, 5),
                "CUDA requires compute capability 7.5 or newer"
            );
            let name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
            if let Ok(expected) = std::env::var("PARTICLE_DANCE_EXPECT_GPU") {
                ensure!(
                    name.contains(&expected),
                    "Expected GPU {expected}, found {name}"
                );
            }
            api.check((api.retain)(&mut ctx, dev), "primary context")?;
            format!("Particle/Dance CUDA 0 / {name} / sm_{major}{minor}")
        };
        let mut device = Self {
            graph: None,
            api,
            ctx,
            ordinal: dev,
            module: null_mut(),
            kernels: [null_mut(); NAMES.len()],
            allocations: Vec::new(),
            name,
        };
        device.enter()?.load_module()?;
        Ok(device)
    }
    pub(super) fn enter(&mut self) -> Result<Scope<'_>> {
        // SAFETY: ctx is retained until drop. Scope guarantees the corresponding pop.
        self.api
            .check(unsafe { (self.api.push)(self.ctx) }, "bind")?;
        Ok(Scope {
            dev: self,
            stream: null_mut(),
            _thread: std::marker::PhantomData,
        })
    }
}

impl Scope<'_> {
    fn load_module(&mut self) -> Result<()> {
        let mut ptx = Vec::new();
        flate2::read::GzDecoder::new(include_bytes!("studio.ptx.gz").as_slice())
            .read_to_end(&mut ptx)?;
        ensure!(ptx.last() == Some(&0), "Invalid CUDA module");
        let d = &mut self.dev;
        // SAFETY: the embedded PTX is null-terminated. CUDA consumes it on load;
        // the function handles remain valid until the module is unloaded.
        unsafe {
            d.api
                .check((d.api.load)(&mut d.module, ptx.as_ptr().cast()), "load PTX")?;
            for (dst, name) in d.kernels.iter_mut().zip(NAMES) {
                d.api
                    .check((d.api.lookup)(dst, d.module, name.as_ptr()), "find kernel")?;
            }
        }
        Ok(())
    }

    pub(super) fn alloc<T: Pod>(&mut self, n: usize) -> Result<u64> {
        let bytes = std::mem::size_of::<T>()
            .checked_mul(n.max(1))
            .context("CUDA size overflow")?;
        let mut addr = 0;
        let d = &mut self.dev;
        // SAFETY: CUDA initializes addr on success. The allocation is registered
        // immediately and released even on a partially completed setup.
        d.api
            .check(unsafe { (d.api.allocate)(&mut addr, bytes) }, "allocate")?;
        d.allocations.push((addr, bytes));
        Ok(addr)
    }
    pub(super) fn upload<T: Pod>(&mut self, items: &[T]) -> Result<u64> {
        let addr = self.alloc::<T>(items.len())?;
        self.write(addr, items)?;
        Ok(addr)
    }
    fn bounds(&self, addr: u64, len: usize) -> Result<()> {
        ensure!(
            self.dev
                .allocations
                .iter()
                .any(|&(base, bytes)| addr == base && len <= bytes),
            "CUDA copy outside allocation"
        );
        Ok(())
    }
    pub(super) fn write<T: Pod>(&self, addr: u64, items: &[T]) -> Result<()> {
        let len = std::mem::size_of_val(items);
        if len == 0 {
            return Ok(());
        }
        self.bounds(addr, len)?;
        let api = &self.dev.api;
        // SAFETY: Pod slice and registered device buffer both hold len bytes.
        api.check(
            unsafe { (api.send)(addr, items.as_ptr().cast(), len) },
            "upload",
        )
    }
    pub(super) fn read<T: Pod>(&self, addr: u64, items: &mut [T]) -> Result<()> {
        let len = std::mem::size_of_val(items);
        if len == 0 {
            return Ok(());
        }
        self.bounds(addr, len)?;
        let api = &self.dev.api;
        // SAFETY: synchronous DtoH into a unique Pod slice. Also reports any
        // outstanding kernel errors before the simulation publishes this frame.
        api.check(
            unsafe { (api.receive)(items.as_mut_ptr().cast(), addr, len) },
            "readback",
        )
    }

    pub(super) fn launch(
        &self,
        k: Kernel,
        threads: u32,
        block: u32,
        mut state: u64,
        mut slot: u32,
        mut option: u32,
    ) -> Result<()> {
        let mut args: [Handle; 3] = [
            (&raw mut state).cast(),
            (&raw mut slot).cast(),
            (&raw mut option).cast(),
        ];
        let d = &self.dev;
        let ix = k as usize;
        // SAFETY: every entry point has the same (System*,u32,u32) signature.
        // CUDA copies the argument values before returning, on one ordered stream.
        d.api.check(
            unsafe {
                (d.api.launch)(
                    d.kernels[ix],
                    threads.div_ceil(block),
                    1,
                    1,
                    block,
                    1,
                    1,
                    0,
                    self.stream,
                    args.as_mut_ptr(),
                    null_mut(),
                )
            },
            NAMES[ix].to_str()?,
        )
    }
}

impl Drop for Scope<'_> {
    fn drop(&mut self) {
        // SAFETY: only constructed after a successful push on this thread.
        unsafe {
            (self.dev.api.pop)(&mut null_mut());
        }
    }
}
impl Drop for Device {
    fn drop(&mut self) {
        // SAFETY: we own all listed allocations and one primary context reference.
        // Never reset the primary context, which other CUDA users can also own.
        unsafe {
            if (self.api.push)(self.ctx) == 0 {
                self.graph = None;
                for &(addr, _) in self.allocations.iter().rev() {
                    (self.api.free)(addr);
                }
                if !self.module.is_null() {
                    (self.api.unload)(self.module);
                }
                (self.api.pop)(&mut null_mut());
            }
            (self.api.release)(self.ordinal);
        }
    }
}
