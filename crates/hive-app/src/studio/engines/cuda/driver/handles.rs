//! Typed opaque CUDA Driver handle wrappers.
//!
//! These newtypes prevent raw `*mut c_void` handles or untyped `u64` device
//! addresses from leaking across the driver boundary.
use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use std::ffi::{c_int, c_void};
use std::fmt;
use std::marker::PhantomData;
use std::ptr::{null_mut, NonNull};

pub(super) type RawHandle = *mut c_void;
pub(super) type RawAddress = u64;

#[derive(Clone, Copy, Debug)]
pub(super) struct CuDevice(pub(super) c_int);

#[derive(Debug)]
pub(super) struct CuContext(pub(super) NonNull<c_void>);

#[derive(Debug)]
pub(super) struct CuModule(pub(super) NonNull<c_void>);

#[derive(Clone, Copy, Debug)]
pub(super) struct CuFunction(pub(super) NonNull<c_void>);

#[derive(Clone, Copy, Debug)]
pub(super) struct CuStream(pub(super) RawHandle);

impl CuStream {
    pub(super) const fn default_stream() -> Self {
        Self(null_mut())
    }
}

#[derive(Debug)]
pub(super) struct CuGraph(pub(super) NonNull<c_void>);

#[derive(Debug)]
pub(super) struct CuGraphExec(pub(super) NonNull<c_void>);

/// Typed device memory pointer to an array or record of `T` on the CUDA device.
///
/// The inner 64-bit address is opaque to host callers and can only be passed
/// back into the driver boundary.
#[repr(transparent)]
pub(in super::super) struct CuDevicePtr<T> {
    addr: RawAddress,
    _marker: PhantomData<*mut T>,
}

impl<T> Clone for CuDevicePtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for CuDevicePtr<T> {}

impl<T> PartialEq for CuDevicePtr<T> {
    fn eq(&self, other: &Self) -> bool {
        self.addr == other.addr
    }
}

impl<T> Eq for CuDevicePtr<T> {}

impl<T> fmt::Debug for CuDevicePtr<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CuDevicePtr({:#x})", self.addr)
    }
}

// SAFETY: CuDevicePtr holds an opaque 64-bit CUDA device address that is never
// dereferenced on the host; transferring the address across threads is sound.
unsafe impl<T> Send for CuDevicePtr<T> {}
// SAFETY: CuDevicePtr is an immutable opaque address value.
unsafe impl<T> Sync for CuDevicePtr<T> {}

// SAFETY: CuDevicePtr<T> is #[repr(transparent)] over u64 with a ZST PhantomData;
// all bit patterns (including zero) are valid device pointer representations.
unsafe impl<T: 'static> Zeroable for CuDevicePtr<T> {}
// SAFETY: CuDevicePtr<T> has no padding bytes and is Copy + 'static.
unsafe impl<T: 'static> Pod for CuDevicePtr<T> {}

impl<T> CuDevicePtr<T> {
    pub(in super::super) const fn null() -> Self {
        Self {
            addr: 0,
            _marker: PhantomData,
        }
    }

    #[cfg(test)]
    pub(in super::super) const fn is_null(self) -> bool {
        self.addr == 0
    }

    /// Advance by `element_offset` elements of `T` and reinterpret as `CuDevicePtr<U>`.
    pub(in super::super) fn offset_cast<U>(self, element_offset: usize) -> Result<CuDevicePtr<U>> {
        let bytes = element_offset
            .checked_mul(std::mem::size_of::<T>())
            .context("CUDA pointer byte offset overflow")?;
        let offset = u64::try_from(bytes).context("CUDA pointer offset exceeds 64-bit range")?;
        let addr = self
            .addr
            .checked_add(offset)
            .context("CUDA device pointer address overflow")?;
        Ok(CuDevicePtr {
            addr,
            _marker: PhantomData,
        })
    }

    pub(super) const fn raw(self) -> RawAddress {
        self.addr
    }

    pub(super) const fn from_raw(addr: RawAddress) -> Self {
        Self {
            addr,
            _marker: PhantomData,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct LaunchGrid {
    pub(super) grid_x: u32,
    pub(super) block_x: u32,
    pub(super) stream: CuStream,
}

#[derive(Clone, Copy)]
pub(super) struct KernelArgs<T> {
    pub(super) state: CuDevicePtr<T>,
    pub(super) slot: u32,
    pub(super) option: u32,
}
