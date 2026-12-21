//! Page-aligned (4096 B) heap buffer with optional `mlock(2)` / `munlock(2)` pinning.

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::ptr::NonNull;
use std::slice;

use crate::IoError;

pub const PAGE_ALIGN: usize = 4096;

#[cfg(unix)]
extern "C" {
    fn mlock(addr: *const core::ffi::c_void, len: usize) -> core::ffi::c_int;
    fn munlock(addr: *const core::ffi::c_void, len: usize) -> core::ffi::c_int;
}

/// Owned 4096-byte aligned buffer suitable for `O_DIRECT` reads and pinned H2D staging.
pub struct AlignedBuf {
    ptr: NonNull<u8>,
    len: usize,
    align: usize,
    pinned: bool,
    pin_error: Option<String>,
}

// SAFETY: AlignedBuf exclusively owns its heap allocation, just like Vec<u8>.
unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    /// Allocate a zeroed buffer aligned to `align` (power of two, >= `PAGE_ALIGN`).
    /// Never panics on `len == 0`.
    pub fn new(len: usize, align: usize, pin: bool) -> Result<Self, IoError> {
        let align = align.max(PAGE_ALIGN);
        if !align.is_power_of_two() {
            return Err(IoError::InvalidArgument(format!(
                "alignment {align} must be a power of two"
            )));
        }
        if len == 0 {
            return Ok(Self {
                ptr: NonNull::dangling(),
                len: 0,
                align,
                pinned: false,
                pin_error: None,
            });
        }

        let layout = Layout::from_size_align(len, align)
            .map_err(|e| IoError::InvalidArgument(format!("bad layout ({len}, {align}): {e}")))?;
        // SAFETY: layout has non-zero size and valid power-of-two alignment.
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or_else(|| {
            IoError::AllocationFailed(format!("alloc_zeroed({len}) returned null"))
        })?;

        let mut buf = Self {
            ptr,
            len,
            align,
            pinned: false,
            pin_error: None,
        };
        if pin {
            buf.try_mlock();
        }
        Ok(buf)
    }

    pub fn new_page_aligned(len: usize, pin: bool) -> Result<Self, IoError> {
        Self::new(len, PAGE_ALIGN, pin)
    }

    #[cfg(unix)]
    fn try_mlock(&mut self) {
        if self.len == 0 || self.pinned {
            return;
        }
        // SAFETY: self.ptr points to a live allocation of self.len bytes.
        let rc = unsafe { mlock(self.ptr.as_ptr().cast(), self.len) };
        if rc == 0 {
            self.pinned = true;
            self.pin_error = None;
        } else {
            self.pinned = false;
            self.pin_error = Some(std::io::Error::last_os_error().to_string());
        }
    }

    #[cfg(not(unix))]
    fn try_mlock(&mut self) {
        self.pinned = false;
        self.pin_error = Some("mlock unsupported on this platform".to_string());
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn alignment(&self) -> usize {
        self.align
    }

    pub fn is_aligned(&self) -> bool {
        self.len == 0 || (self.ptr.as_ptr() as usize) % self.align == 0
    }

    /// Assert 4 KiB page alignment for both pointer and byte length (required for `O_DIRECT`).
    pub fn validate_page_aligned(&self) -> Result<(), IoError> {
        if self.len % PAGE_ALIGN != 0 {
            return Err(IoError::InvalidArgument(format!(
                "buffer length {} is not a multiple of PAGE_ALIGN ({PAGE_ALIGN})",
                self.len
            )));
        }
        if self.len > 0 && (self.ptr.as_ptr() as usize) % PAGE_ALIGN != 0 {
            return Err(IoError::InvalidArgument(format!(
                "buffer pointer {:p} is not aligned to PAGE_ALIGN ({PAGE_ALIGN})",
                self.ptr.as_ptr()
            )));
        }
        Ok(())
    }

    pub fn is_pinned(&self) -> bool {
        self.pinned
    }

    pub fn pin_error(&self) -> Option<&str> {
        self.pin_error.as_deref()
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: ptr is valid for len initialized bytes for the lifetime of &self.
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 {
            return &mut [];
        }
        // SAFETY: ptr is uniquely owned and valid for len initialized bytes.
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if self.len == 0 {
            return;
        }
        #[cfg(unix)]
        if self.pinned {
            // SAFETY: self.ptr was successfully mlock'd for self.len bytes.
            unsafe {
                let _ = munlock(self.ptr.as_ptr().cast(), self.len);
            }
        }
        if let Ok(layout) = Layout::from_size_align(self.len, self.align) {
            // SAFETY: ptr came from alloc_zeroed with the exact same layout.
            unsafe { dealloc(self.ptr.as_ptr(), layout) };
        }
    }
}
