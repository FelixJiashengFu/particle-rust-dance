//! Audited CUDA Driver C ABI bindings.
//!
//! All `unsafe` CUDA Driver FFI calls live in this module. Callers outside
//! `driver` interact solely with typed handles (`CuDevicePtr<T>`) and safe
//! methods on `Device` and `Scope`.
use super::handles::{
    CuContext, CuDevice, CuDevicePtr, CuFunction, CuGraph, CuGraphExec, CuModule, CuStream,
    KernelArgs, LaunchGrid, RawAddress, RawHandle,
};
use anyhow::{anyhow, ensure, Context, Result};
use bytemuck::Pod;
use libloading::Library;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::ptr::{null, null_mut, NonNull};

type Status = c_int;
type DestroyFn = unsafe extern "system" fn(RawHandle) -> Status;
type LaunchFn = unsafe extern "system" fn(
    RawHandle,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    RawHandle,
    *mut RawHandle,
    *mut RawHandle,
) -> Status;

#[derive(Clone, Copy)]
pub(super) struct GraphFns {
    forced: bool,
    create_stream: unsafe extern "system" fn(*mut RawHandle, u32) -> Status,
    destroy_stream: DestroyFn,
    begin: unsafe extern "system" fn(RawHandle, i32) -> Status,
    end: unsafe extern "system" fn(RawHandle, *mut RawHandle) -> Status,
    instantiate: unsafe extern "system" fn(*mut RawHandle, RawHandle, u64) -> Status,
    destroy: DestroyFn,
    destroy_exec: DestroyFn,
    run: unsafe extern "system" fn(RawHandle, RawHandle) -> Status,
}

impl GraphFns {
    fn load(lib: &Library) -> Option<Self> {
        if std::env::var("PARTICLE_DANCE_CUDA_GRAPHS").as_deref() == Ok("0") {
            return None;
        }
        // SAFETY: 64-bit CUDA Driver API symbols. RawApi retains `lib` until
        // after all streams, graphs, and modules have been destroyed.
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

    pub(super) const fn is_forced(self) -> bool {
        self.forced
    }

    pub(super) fn stream_create(self, api: &RawApi) -> Result<CuStream> {
        let mut raw = null_mut();
        // SAFETY: `raw` is initialized stack storage; flags=1 requests CU_STREAM_NON_BLOCKING.
        api.check(
            unsafe { (self.create_stream)(&mut raw, 1) },
            "create capture stream",
        )?;
        Ok(CuStream(raw))
    }

    pub(super) fn stream_destroy(self, stream: CuStream) {
        // SAFETY: caller owns this non-default capture stream and destroys it once.
        unsafe {
            (self.destroy_stream)(stream.0);
        }
    }

    pub(super) fn stream_begin_capture(self, api: &RawApi, stream: CuStream) -> Result<()> {
        // SAFETY: `stream` is a live capture stream; mode=1 is CU_STREAM_CAPTURE_MODE_THREAD_LOCAL.
        api.check(unsafe { (self.begin)(stream.0, 1) }, "begin graph")
    }

    pub(super) fn stream_end_capture(self, api: &RawApi, stream: CuStream) -> Result<CuGraph> {
        let mut raw = null_mut();
        // SAFETY: `stream` has an active capture and `raw` receives the resulting CUgraph.
        api.check(unsafe { (self.end)(stream.0, &mut raw) }, "end graph")?;
        NonNull::new(raw)
            .map(CuGraph)
            .context("CUDA returned a null graph handle")
    }

    pub(super) fn graph_instantiate(self, api: &RawApi, graph: &CuGraph) -> Result<CuGraphExec> {
        let mut raw = null_mut();
        // SAFETY: `graph` is a valid CUgraph handle and `raw` receives the executable handle.
        api.check(
            unsafe { (self.instantiate)(&mut raw, graph.0.as_ptr(), 0) },
            "instantiate graph",
        )?;
        NonNull::new(raw)
            .map(CuGraphExec)
            .context("CUDA returned a null graph executable handle")
    }

    pub(super) fn graph_destroy(self, graph: CuGraph) {
        // SAFETY: consumes the owning CuGraph handle exactly once.
        unsafe {
            (self.destroy)(graph.0.as_ptr());
        }
    }

    pub(super) fn graph_exec_destroy(self, exec: CuGraphExec) {
        // SAFETY: consumes the owning CuGraphExec handle exactly once before
        // buffers are freed or the driver library is unloaded.
        unsafe {
            (self.destroy_exec)(exec.0.as_ptr());
        }
    }

    pub(super) fn graph_launch(
        self,
        api: &RawApi,
        exec: &CuGraphExec,
        stream: CuStream,
    ) -> Result<()> {
        // SAFETY: `exec` references only live buffers/functions owned by the
        // current device context, launched on the ordered stream.
        api.check(
            unsafe { (self.run)(exec.0.as_ptr(), stream.0) },
            "launch graph",
        )
    }
}

pub(super) struct RawApi {
    init: unsafe extern "system" fn(c_uint) -> Status,
    device: unsafe extern "system" fn(*mut c_int, c_int) -> Status,
    name: unsafe extern "system" fn(*mut c_char, c_int, c_int) -> Status,
    attribute: unsafe extern "system" fn(*mut c_int, c_int, c_int) -> Status,
    retain: unsafe extern "system" fn(*mut RawHandle, c_int) -> Status,
    release: unsafe extern "system" fn(c_int) -> Status,
    push: unsafe extern "system" fn(RawHandle) -> Status,
    pop: unsafe extern "system" fn(*mut RawHandle) -> Status,
    load: unsafe extern "system" fn(*mut RawHandle, *const c_void) -> Status,
    unload: DestroyFn,
    lookup: unsafe extern "system" fn(*mut RawHandle, RawHandle, *const c_char) -> Status,
    allocate: unsafe extern "system" fn(*mut RawAddress, usize) -> Status,
    free: unsafe extern "system" fn(RawAddress) -> Status,
    send: unsafe extern "system" fn(RawAddress, *const c_void, usize) -> Status,
    receive: unsafe extern "system" fn(*mut c_void, RawAddress, usize) -> Status,
    launch: LaunchFn,
    graphs: Option<GraphFns>,
    error: unsafe extern "system" fn(Status, *mut *const c_char) -> Status,
    _driver: Library,
}

impl RawApi {
    pub(super) fn open() -> Result<Self> {
        // SAFETY: load the OS-provided NVIDIA driver library and keep `_driver`
        // alive for the lifetime of every resolved function pointer.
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
                graphs: GraphFns::load(&lib),
                error: *lib.get(b"cuGetErrorString\0")?,
                _driver: lib,
            })
        }
    }

    pub(super) const fn graphs(&self) -> Option<GraphFns> {
        self.graphs
    }

    pub(super) fn check(&self, code: Status, op: &str) -> Result<()> {
        if code == 0 {
            return Ok(());
        }
        let mut text = null();
        // SAFETY: `cuGetErrorString` writes a pointer to a static NUL-terminated string.
        let msg = unsafe {
            if (self.error)(code, &mut text) == 0 && !text.is_null() {
                CStr::from_ptr(text).to_string_lossy()
            } else {
                "unknown CUDA error".into()
            }
        };
        Err(anyhow!("CUDA {op} ({code}): {msg}"))
    }

    pub(super) fn init(&self) -> Result<()> {
        // SAFETY: `cuInit(0)` has no pointer arguments and is safe to call repeatedly.
        self.check(unsafe { (self.init)(0) }, "initialization")
    }

    pub(super) fn device_get(&self, ordinal: c_int) -> Result<CuDevice> {
        let mut dev = 0;
        // SAFETY: `dev` is valid stack storage for `CUdevice`.
        self.check(unsafe { (self.device)(&mut dev, ordinal) }, "device 0")?;
        Ok(CuDevice(dev))
    }

    pub(super) fn device_name(&self, dev: CuDevice) -> Result<String> {
        let mut buf = [0 as c_char; 192];
        // SAFETY: `buf` has 192 bytes; passing 191 guarantees NUL termination.
        self.check(
            unsafe { (self.name)(buf.as_mut_ptr(), 191, dev.0) },
            "device name",
        )?;
        // SAFETY: `buf` was initialized to 0 and written within 191 bytes.
        Ok(unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .into_owned())
    }

    pub(super) fn device_attribute(&self, attr: c_int, dev: CuDevice) -> Result<c_int> {
        let mut val = 0;
        // SAFETY: `val` is valid stack storage for the attribute output.
        self.check(
            unsafe { (self.attribute)(&mut val, attr, dev.0) },
            "compute capability",
        )?;
        Ok(val)
    }

    pub(super) fn primary_ctx_retain(&self, dev: CuDevice) -> Result<CuContext> {
        let mut raw = null_mut();
        // SAFETY: `raw` receives the retained primary context handle.
        self.check(unsafe { (self.retain)(&mut raw, dev.0) }, "primary context")?;
        NonNull::new(raw)
            .map(CuContext)
            .context("CUDA returned a null primary context")
    }

    pub(super) fn primary_ctx_release(&self, dev: CuDevice) {
        // SAFETY: balances one earlier `primary_ctx_retain` call without resetting the context.
        unsafe {
            (self.release)(dev.0);
        }
    }

    pub(super) fn ctx_push(&self, ctx: &CuContext) -> Result<()> {
        // SAFETY: `ctx` is a live retained primary context.
        self.check(unsafe { (self.push)(ctx.0.as_ptr()) }, "bind")
    }

    pub(super) fn ctx_push_ok(&self, ctx: &CuContext) -> bool {
        // SAFETY: `ctx` is a live retained primary context being torn down on Drop.
        unsafe { (self.push)(ctx.0.as_ptr()) == 0 }
    }

    pub(super) fn ctx_pop(&self) {
        let mut prev = null_mut();
        // SAFETY: called only to balance a preceding `ctx_push` on the same thread.
        unsafe {
            (self.pop)(&mut prev);
        }
    }

    pub(super) fn module_load_data(&self, ptx: &[u8]) -> Result<CuModule> {
        ensure!(ptx.last() == Some(&0), "Invalid CUDA module");
        let mut raw = null_mut();
        // SAFETY: `ptx` is verified NUL-terminated; CUDA consumes it during the call.
        self.check(
            unsafe { (self.load)(&mut raw, ptx.as_ptr().cast()) },
            "load PTX",
        )?;
        NonNull::new(raw)
            .map(CuModule)
            .context("CUDA returned a null module handle")
    }

    pub(super) fn module_unload(&self, module: CuModule) {
        // SAFETY: consumes the owned `CuModule` while its context is current.
        unsafe {
            (self.unload)(module.0.as_ptr());
        }
    }

    pub(super) fn module_get_function(&self, module: &CuModule, name: &CStr) -> Result<CuFunction> {
        let mut raw = null_mut();
        // SAFETY: `module` is loaded in the current context and `name` is NUL-terminated.
        self.check(
            unsafe { (self.lookup)(&mut raw, module.0.as_ptr(), name.as_ptr()) },
            "find kernel",
        )?;
        NonNull::new(raw)
            .map(CuFunction)
            .context("CUDA returned a null kernel handle")
    }

    pub(super) fn mem_alloc<T>(&self, bytes: usize) -> Result<CuDevicePtr<T>> {
        let mut addr = 0;
        // SAFETY: `addr` receives the allocated device pointer for `bytes` bytes.
        self.check(unsafe { (self.allocate)(&mut addr, bytes) }, "allocate")?;
        Ok(CuDevicePtr::from_raw(addr))
    }

    pub(super) fn mem_free(&self, addr: RawAddress) -> Result<()> {
        // SAFETY: caller owns `addr` and removes it from the allocation table once.
        self.check(unsafe { (self.free)(addr) }, "release buffer")
    }

    pub(super) fn mem_free_unchecked(&self, addr: RawAddress) {
        // SAFETY: called during `Device::drop` for each tracked allocation once.
        unsafe {
            (self.free)(addr);
        }
    }

    pub(super) fn memcpy_htod<T: Pod>(&self, dst: CuDevicePtr<T>, src: &[T]) -> Result<()> {
        let len = std::mem::size_of_val(src);
        // SAFETY: `src` is a valid `Pod` slice of `len` bytes and caller verified
        // `dst` covers at least `len` bytes in a live allocation.
        self.check(
            unsafe { (self.send)(dst.raw(), src.as_ptr().cast(), len) },
            "upload",
        )
    }

    pub(super) fn memcpy_dtoh<T: Pod>(&self, dst: &mut [T], src: CuDevicePtr<T>) -> Result<()> {
        let len = std::mem::size_of_val(dst);
        // SAFETY: `dst` is a unique `Pod` slice of `len` bytes and caller verified
        // `src` covers at least `len` bytes in a live allocation. Synchronous DtoH
        // also surfaces any asynchronous kernel errors before frame publication.
        self.check(
            unsafe { (self.receive)(dst.as_mut_ptr().cast(), src.raw(), len) },
            "readback",
        )
    }

    pub(super) fn launch_kernel<T>(
        &self,
        func: CuFunction,
        name: &CStr,
        grid: LaunchGrid,
        args: KernelArgs<T>,
    ) -> Result<()> {
        let mut state = args.state.raw();
        let mut slot = args.slot;
        let mut option = args.option;
        let mut raw_args: [RawHandle; 3] = [
            (&raw mut state).cast(),
            (&raw mut slot).cast(),
            (&raw mut option).cast(),
        ];
        // SAFETY: every embedded kernel entry point has the exact signature
        // `(System*, u32, u32)`. CUDA copies the parameter values before returning.
        self.check(
            unsafe {
                (self.launch)(
                    func.0.as_ptr(),
                    grid.grid_x,
                    1,
                    1,
                    grid.block_x,
                    1,
                    1,
                    0,
                    grid.stream.0,
                    raw_args.as_mut_ptr(),
                    null_mut(),
                )
            },
            name.to_str()?,
        )
    }
}
