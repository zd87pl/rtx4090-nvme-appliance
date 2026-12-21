//! Safe Rust wrapper over `engine/cuda/include/emoe_cuda.h`.
//!
//! - Default (no features): pure-Rust stub requiring zero C/CUDA build artifacts.
//! - `--features cuda-ref`: links `libemoe_cuda_cpu_ref.a` from `EMOE_CUDA_BUILD_DIR`.
//! - `--features cuda`: links `libemoe_cuda.a` (`sm_89`) from `EMOE_CUDA_BUILD_DIR`.

use std::ffi::CStr;
use std::fmt;
use std::os::raw::c_char;

#[cfg(any(feature = "cuda", feature = "cuda-ref"))]
use std::os::raw::{c_int, c_void};
#[cfg(any(feature = "cuda", feature = "cuda-ref"))]
use std::ptr::NonNull;

pub const EMOE_CUDA_MAX_EVENTS: u32 = 64;

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaStatus {
    Ok = 0,
    InvalidArg = 1,
    NoDevice = 2,
    OutOfMemory = 3,
    CudaError = 4,
    Unsupported = 5,
    Internal = 6,
}

impl CudaStatus {
    #[cfg(any(feature = "cuda", feature = "cuda-ref"))]
    fn from_raw(v: i32) -> Self {
        match v {
            0 => Self::Ok,
            1 => Self::InvalidArg,
            2 => Self::NoDevice,
            3 => Self::OutOfMemory,
            4 => Self::CudaError,
            5 => Self::Unsupported,
            _ => Self::Internal,
        }
    }
}

impl fmt::Display for CudaStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for CudaStatus {}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RawDeviceInfo {
    pub compute_major: i32,
    pub compute_minor: i32,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
    pub sm_count: u32,
    pub is_cpu_ref: u32,
    pub name: [c_char; 128],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RawPinnedBuf {
    pub ptr: *mut core::ffi::c_void,
    pub bytes: usize,
    pub is_cuda_pinned: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Q4_0Block {
    pub d: u16,
    pub qs: [u8; 16],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Q8_0Block {
    pub d: u16,
    pub qs: [i8; 32],
}

/// Safe owned view of device capabilities.
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub compute_major: i32,
    pub compute_minor: i32,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
    pub sm_count: u32,
    pub is_cpu_ref: bool,
    pub is_stub: bool,
    pub name: String,
}

impl From<RawDeviceInfo> for DeviceInfo {
    fn from(raw: RawDeviceInfo) -> Self {
        // SAFETY: C side guarantees NUL-terminated fixed char buffer.
        let cstr = unsafe { CStr::from_ptr(raw.name.as_ptr()) };
        Self {
            compute_major: raw.compute_major,
            compute_minor: raw.compute_minor,
            total_vram_bytes: raw.total_vram_bytes,
            free_vram_bytes: raw.free_vram_bytes,
            sm_count: raw.sm_count,
            is_cpu_ref: raw.is_cpu_ref != 0,
            is_stub: false,
            name: cstr.to_string_lossy().into_owned(),
        }
    }
}

#[cfg(any(feature = "cuda", feature = "cuda-ref"))]
#[repr(C)]
struct OpaqueCtx {
    _private: [u8; 0],
}

#[cfg(any(feature = "cuda", feature = "cuda-ref"))]
extern "C" {
    fn emoe_cuda_get_device_info(device_id: c_int, out: *mut RawDeviceInfo) -> i32;
    fn emoe_cuda_init(device_id: c_int, num_streams: u32, out: *mut *mut OpaqueCtx) -> i32;
    fn emoe_cuda_destroy(ctx: *mut OpaqueCtx);
    fn emoe_cuda_alloc_pinned(bytes: usize, out: *mut RawPinnedBuf) -> i32;
    fn emoe_cuda_free_pinned(buf: *mut RawPinnedBuf);
    fn emoe_cuda_alloc_device(ctx: *mut OpaqueCtx, bytes: usize, d_ptr: *mut *mut c_void) -> i32;
    fn emoe_cuda_free_device(ctx: *mut OpaqueCtx, d_ptr: *mut c_void);
    fn emoe_cuda_memcpy_h2d_async(
        ctx: *mut OpaqueCtx,
        stream_id: u32,
        d_dst: *mut c_void,
        h_src: *const c_void,
        bytes: usize,
    ) -> i32;
    fn emoe_cuda_memcpy_d2h_async(
        ctx: *mut OpaqueCtx,
        stream_id: u32,
        h_dst: *mut c_void,
        d_src: *const c_void,
        bytes: usize,
    ) -> i32;
    fn emoe_cuda_record_event(ctx: *mut OpaqueCtx, stream_id: u32, event_id: u32) -> i32;
    fn emoe_cuda_event_elapsed_ms(
        ctx: *mut OpaqueCtx,
        start_ev: u32,
        end_ev: u32,
        ms_out: *mut f32,
    ) -> i32;
    fn emoe_cuda_stream_sync(ctx: *mut OpaqueCtx, stream_id: u32) -> i32;
    fn emoe_cuda_record_sync_event(ctx: *mut OpaqueCtx, stream_id: u32, sync_event_id: u32)
        -> i32;
    fn emoe_cuda_stream_wait_sync_event(
        ctx: *mut OpaqueCtx,
        stream_id: u32,
        sync_event_id: u32,
    ) -> i32;
    fn emoe_cuda_sync_event_query(
        ctx: *mut OpaqueCtx,
        sync_event_id: u32,
        ready_out: *mut u32,
    ) -> i32;
    fn emoe_cuda_moe_gemv_q4_0(
        ctx: *mut OpaqueCtx,
        stream_id: u32,
        d_weights: *const c_void,
        d_input: *const f32,
        d_output: *mut f32,
        out_dim: u32,
        in_dim: u32,
    ) -> i32;
    fn emoe_cuda_moe_gemv_q8_0(
        ctx: *mut OpaqueCtx,
        stream_id: u32,
        d_weights: *const c_void,
        d_input: *const f32,
        d_output: *mut f32,
        out_dim: u32,
        in_dim: u32,
    ) -> i32;
}

/// Active backend identifier compiled into this build.
pub const fn active_backend() -> &'static str {
    #[cfg(feature = "cuda")]
    {
        "cuda-sm89"
    }
    #[cfg(all(not(feature = "cuda"), feature = "cuda-ref"))]
    {
        "cuda-cpu-ref"
    }
    #[cfg(all(not(feature = "cuda"), not(feature = "cuda-ref")))]
    {
        "stub"
    }
}

/// Query CUDA (or CPU reference / stub) device metadata.
pub fn get_device_info(device_id: i32) -> Result<DeviceInfo, CudaStatus> {
    #[cfg(any(feature = "cuda", feature = "cuda-ref"))]
    {
        let mut raw = RawDeviceInfo {
            compute_major: 0,
            compute_minor: 0,
            total_vram_bytes: 0,
            free_vram_bytes: 0,
            sm_count: 0,
            is_cpu_ref: 0,
            name: [0; 128],
        };
        let rc = unsafe { emoe_cuda_get_device_info(device_id, &mut raw) };
        let st = CudaStatus::from_raw(rc);
        if st != CudaStatus::Ok {
            return Err(st);
        }
        Ok(DeviceInfo::from(raw))
    }
    #[cfg(all(not(feature = "cuda"), not(feature = "cuda-ref")))]
    {
        if device_id < 0 {
            return Err(CudaStatus::InvalidArg);
        }
        Ok(DeviceInfo {
            compute_major: 8,
            compute_minor: 9,
            total_vram_bytes: 24 * 1024 * 1024 * 1024,
            free_vram_bytes: 24 * 1024 * 1024 * 1024,
            sm_count: 128,
            is_cpu_ref: true,
            is_stub: true,
            name: "emoe-stub (no native backend linked)".to_string(),
        })
    }
}

/// Safe RAII wrapper over `emoe_pinned_buf_t`.
#[cfg(any(feature = "cuda", feature = "cuda-ref"))]
pub struct PinnedBuffer {
    raw: RawPinnedBuf,
}

#[cfg(any(feature = "cuda", feature = "cuda-ref"))]
impl PinnedBuffer {
    pub fn alloc(bytes: usize) -> Result<Self, CudaStatus> {
        let mut raw = RawPinnedBuf {
            ptr: core::ptr::null_mut(),
            bytes: 0,
            is_cuda_pinned: 0,
            reserved: 0,
        };
        let st = CudaStatus::from_raw(unsafe { emoe_cuda_alloc_pinned(bytes, &mut raw) });
        if st != CudaStatus::Ok {
            return Err(st);
        }
        Ok(Self { raw })
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.raw.ptr.cast::<u8>(), self.raw.bytes) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.raw.ptr.cast::<u8>(), self.raw.bytes) }
    }

    pub fn len(&self) -> usize {
        self.raw.bytes
    }

    pub fn is_empty(&self) -> bool {
        self.raw.bytes == 0
    }

    pub fn is_cuda_pinned(&self) -> bool {
        self.raw.is_cuda_pinned != 0
    }
}

#[cfg(any(feature = "cuda", feature = "cuda-ref"))]
impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        unsafe { emoe_cuda_free_pinned(&mut self.raw) };
    }
}

/// Safe RAII wrapper over `emoe_cuda_ctx_t`.
#[cfg(any(feature = "cuda", feature = "cuda-ref"))]
pub struct CudaContext {
    ptr: NonNull<OpaqueCtx>,
    num_streams: u32,
}

#[cfg(any(feature = "cuda", feature = "cuda-ref"))]
unsafe impl Send for CudaContext {}

#[cfg(any(feature = "cuda", feature = "cuda-ref"))]
impl CudaContext {
    pub fn new(device_id: i32, num_streams: u32) -> Result<Self, CudaStatus> {
        let mut raw: *mut OpaqueCtx = core::ptr::null_mut();
        let st = CudaStatus::from_raw(unsafe { emoe_cuda_init(device_id, num_streams, &mut raw) });
        if st != CudaStatus::Ok {
            return Err(st);
        }
        let ptr = NonNull::new(raw).ok_or(CudaStatus::Internal)?;
        Ok(Self { ptr, num_streams })
    }

    pub fn num_streams(&self) -> u32 {
        self.num_streams
    }

    pub fn alloc_device(&self, bytes: usize) -> Result<*mut c_void, CudaStatus> {
        let mut d_ptr: *mut c_void = core::ptr::null_mut();
        let st = CudaStatus::from_raw(unsafe {
            emoe_cuda_alloc_device(self.ptr.as_ptr(), bytes, &mut d_ptr)
        });
        if st != CudaStatus::Ok {
            return Err(st);
        }
        Ok(d_ptr)
    }

    /// # Safety
    /// `d_ptr` must have been allocated by [`Self::alloc_device`] on this context and not yet freed.
    pub unsafe fn free_device(&self, d_ptr: *mut c_void) {
        unsafe { emoe_cuda_free_device(self.ptr.as_ptr(), d_ptr) };
    }

    /// # Safety
    /// `d_dst` must point to at least `src.len()` bytes of valid device memory allocated on `self`.
    pub unsafe fn memcpy_h2d_async(
        &self,
        stream_id: u32,
        d_dst: *mut c_void,
        src: &[u8],
    ) -> Result<(), CudaStatus> {
        let st = CudaStatus::from_raw(unsafe {
            emoe_cuda_memcpy_h2d_async(
                self.ptr.as_ptr(),
                stream_id,
                d_dst,
                src.as_ptr().cast(),
                src.len(),
            )
        });
        if st == CudaStatus::Ok {
            Ok(())
        } else {
            Err(st)
        }
    }

    /// # Safety
    /// `d_src` must point to at least `dst.len()` bytes of valid device memory allocated on `self`.
    pub unsafe fn memcpy_d2h_async(
        &self,
        stream_id: u32,
        dst: &mut [u8],
        d_src: *const c_void,
    ) -> Result<(), CudaStatus> {
        let st = CudaStatus::from_raw(unsafe {
            emoe_cuda_memcpy_d2h_async(
                self.ptr.as_ptr(),
                stream_id,
                dst.as_mut_ptr().cast(),
                d_src,
                dst.len(),
            )
        });
        if st == CudaStatus::Ok {
            Ok(())
        } else {
            Err(st)
        }
    }

    pub fn record_event(&self, stream_id: u32, event_id: u32) -> Result<(), CudaStatus> {
        let st = CudaStatus::from_raw(unsafe {
            emoe_cuda_record_event(self.ptr.as_ptr(), stream_id, event_id)
        });
        if st == CudaStatus::Ok {
            Ok(())
        } else {
            Err(st)
        }
    }

    pub fn event_elapsed_ms(&self, start_ev: u32, end_ev: u32) -> Result<f32, CudaStatus> {
        let mut ms = 0.0f32;
        let st = CudaStatus::from_raw(unsafe {
            emoe_cuda_event_elapsed_ms(self.ptr.as_ptr(), start_ev, end_ev, &mut ms)
        });
        if st == CudaStatus::Ok {
            Ok(ms)
        } else {
            Err(st)
        }
    }

    pub fn stream_sync(&self, stream_id: u32) -> Result<(), CudaStatus> {
        let st =
            CudaStatus::from_raw(unsafe { emoe_cuda_stream_sync(self.ptr.as_ptr(), stream_id) });
        if st == CudaStatus::Ok {
            Ok(())
        } else {
            Err(st)
        }
    }

    /// Record a partitioned sync-only event (`cudaEventDisableTiming`).
    pub fn record_sync_event(&self, stream_id: u32, sync_event_id: u32) -> Result<(), CudaStatus> {
        let st = CudaStatus::from_raw(unsafe {
            emoe_cuda_record_sync_event(self.ptr.as_ptr(), stream_id, sync_event_id)
        });
        if st == CudaStatus::Ok {
            Ok(())
        } else {
            Err(st)
        }
    }

    /// Make `stream_id` wait on a previously recorded sync-only event without stalling host CPU.
    pub fn stream_wait_sync_event(
        &self,
        stream_id: u32,
        sync_event_id: u32,
    ) -> Result<(), CudaStatus> {
        let st = CudaStatus::from_raw(unsafe {
            emoe_cuda_stream_wait_sync_event(self.ptr.as_ptr(), stream_id, sync_event_id)
        });
        if st == CudaStatus::Ok {
            Ok(())
        } else {
            Err(st)
        }
    }

    /// Non-polling readiness query over a partitioned sync-only event.
    pub fn sync_event_query(&self, sync_event_id: u32) -> Result<bool, CudaStatus> {
        let mut ready = 0u32;
        let st = CudaStatus::from_raw(unsafe {
            emoe_cuda_sync_event_query(self.ptr.as_ptr(), sync_event_id, &mut ready)
        });
        if st == CudaStatus::Ok {
            Ok(ready != 0)
        } else {
            Err(st)
        }
    }

    /// Run quantized Q4_0 MoE GEMV on device buffers.
    ///
    /// # Safety
    /// Pointers must reference valid device allocations sized for `out_dim x in_dim`.
    pub unsafe fn moe_gemv_q4_0(
        &self,
        stream_id: u32,
        d_weights: *const c_void,
        d_input: *const f32,
        d_output: *mut f32,
        out_dim: u32,
        in_dim: u32,
    ) -> Result<(), CudaStatus> {
        let st = CudaStatus::from_raw(unsafe {
            emoe_cuda_moe_gemv_q4_0(
                self.ptr.as_ptr(),
                stream_id,
                d_weights,
                d_input,
                d_output,
                out_dim,
                in_dim,
            )
        });
        if st == CudaStatus::Ok {
            Ok(())
        } else {
            Err(st)
        }
    }

    /// Run quantized Q8_0 MoE GEMV on device buffers.
    ///
    /// # Safety
    /// Pointers must reference valid device allocations sized for `out_dim x in_dim`.
    pub unsafe fn moe_gemv_q8_0(
        &self,
        stream_id: u32,
        d_weights: *const c_void,
        d_input: *const f32,
        d_output: *mut f32,
        out_dim: u32,
        in_dim: u32,
    ) -> Result<(), CudaStatus> {
        let st = CudaStatus::from_raw(unsafe {
            emoe_cuda_moe_gemv_q8_0(
                self.ptr.as_ptr(),
                stream_id,
                d_weights,
                d_input,
                d_output,
                out_dim,
                in_dim,
            )
        });
        if st == CudaStatus::Ok {
            Ok(())
        } else {
            Err(st)
        }
    }
}

#[cfg(any(feature = "cuda", feature = "cuda-ref"))]
impl Drop for CudaContext {
    fn drop(&mut self) {
        unsafe { emoe_cuda_destroy(self.ptr.as_ptr()) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn abi_struct_sizes_match_c_header() {
        assert_eq!(size_of::<Q4_0Block>(), 18);
        assert_eq!(size_of::<Q8_0Block>(), 34);
        assert_eq!(size_of::<RawPinnedBuf>(), 24);
        assert_eq!(size_of::<RawDeviceInfo>(), 160);
    }

    #[test]
    fn device_info_works_in_all_modes() {
        let info = get_device_info(0).expect("device info");
        assert_eq!(info.compute_major, 8);
        assert_eq!(info.compute_minor, 9);
        assert!(info.total_vram_bytes >= 24 * 1024 * 1024 * 1024);
    }

    #[cfg(any(feature = "cuda", feature = "cuda-ref"))]
    #[test]
    fn native_ffi_roundtrip_and_gemv() {
        let ctx = CudaContext::new(0, 2).expect("init");
        let mut pinned = PinnedBuffer::alloc(4096).expect("pinned");
        assert_eq!((pinned.as_slice().as_ptr() as usize) % 4096, 0);
        pinned.as_mut_slice()[..8].copy_from_slice(&0x0123_4567_89AB_CDEFu64.to_le_bytes());

        let d_buf = ctx.alloc_device(64).expect("alloc dev");
        ctx.record_event(0, 0).expect("ev0");
        unsafe {
            ctx.memcpy_h2d_async(0, d_buf, &pinned.as_slice()[..8])
                .expect("h2d");
        }
        ctx.record_event(0, 1).expect("ev1");
        let elapsed = ctx.event_elapsed_ms(0, 1).expect("elapsed");
        assert!(elapsed >= 0.0);

        ctx.record_sync_event(0, 0).expect("sync ev");
        ctx.stream_wait_sync_event(1, 0).expect("wait sync ev");
        assert!(ctx.sync_event_query(0).expect("query sync ev"));

        let mut out = [0u8; 8];
        unsafe {
            ctx.memcpy_d2h_async(0, &mut out, d_buf).expect("d2h");
        }
        ctx.stream_sync(0).expect("sync");
        assert_eq!(out, 0x0123_4567_89AB_CDEFu64.to_le_bytes());

        // Verify Q4_0 GEMV over FFI: 1 row, 32 elements, scale = 1.0 (0x3C00), all nibbles = 9 (+1).
        let w = Q4_0Block {
            d: 0x3C00,
            qs: [0x99; 16],
        };
        let w_bytes = unsafe {
            std::slice::from_raw_parts(
                (&w as *const Q4_0Block).cast::<u8>(),
                size_of::<Q4_0Block>(),
            )
        };
        let x = [1.0f32; 32];
        let x_bytes = unsafe { std::slice::from_raw_parts(x.as_ptr().cast::<u8>(), 32 * 4) };
        let d_w = ctx.alloc_device(w_bytes.len()).expect("dw");
        let d_x = ctx.alloc_device(x_bytes.len()).expect("dx");
        let d_y = ctx.alloc_device(4).expect("dy");
        unsafe {
            ctx.memcpy_h2d_async(0, d_w, w_bytes).expect("h2d w");
            ctx.memcpy_h2d_async(0, d_x, x_bytes).expect("h2d x");
            ctx.moe_gemv_q4_0(0, d_w, d_x.cast::<f32>(), d_y.cast::<f32>(), 1, 32)
                .expect("gemv q4");
            let mut y = [0f32; 1];
            let yb = std::slice::from_raw_parts_mut(y.as_mut_ptr().cast::<u8>(), 4);
            ctx.memcpy_d2h_async(0, yb, d_y).expect("d2h y");
            ctx.stream_sync(0).expect("sync y");
            assert!((y[0] - 32.0).abs() < 1e-4, "expected 32.0, got {}", y[0]);
            ctx.free_device(d_w);
            ctx.free_device(d_x);
            ctx.free_device(d_y);
            ctx.free_device(d_buf);
        }
    }
}
