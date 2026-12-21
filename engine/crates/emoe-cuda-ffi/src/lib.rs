//! Safe Rust wrapper over `engine/cuda/include/emoe_cuda.h`.
//!
//! - Default (no features): pure-Rust stub requiring zero C/CUDA build artifacts.
//! - `--features cuda-ref`: links `libemoe_cuda_cpu_ref.a` from `EMOE_CUDA_BUILD_DIR`.
//! - `--features cuda`: links `libemoe_cuda.a` (`sm_89`) from `EMOE_CUDA_BUILD_DIR`.

use std::ffi::CStr;
use std::fmt;
use std::os::raw::c_char;

#[cfg(any(feature = "cuda", feature = "cuda-ref"))]
use std::marker::PhantomData;
#[cfg(any(feature = "cuda", feature = "cuda-ref"))]
use std::os::raw::{c_int, c_void};
#[cfg(any(feature = "cuda", feature = "cuda-ref"))]
use std::ptr::NonNull;

pub const EMOE_CUDA_MAX_EVENTS: u32 = 64;
pub const EMOE_Q4_0_BLOCK_ELEMS: u32 = 32;
pub const EMOE_Q8_0_BLOCK_ELEMS: u32 = 32;
pub const EMOE_Q4_K_BLOCK_ELEMS: u32 = 256;
pub const EMOE_Q6_K_BLOCK_ELEMS: u32 = 256;
pub const EMOE_IQ2_XXS_BLOCK_ELEMS: u32 = 256;
pub const EMOE_DISPATCH_MAX_FUSED: u32 = 16;

pub const EMOE_PIN_OWNED_ALLOC: u32 = 0;
pub const EMOE_PIN_REGISTERED: u32 = 1;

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

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Q4KBlock {
    pub d: u16,
    pub dmin: u16,
    pub scales: [u8; 12],
    pub qs: [u8; 128],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Q6KBlock {
    pub ql: [u8; 128],
    pub qh: [u8; 64],
    pub scales: [i8; 16],
    pub d: u16,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Iq2XxsBlock {
    pub d: u16,
    pub qs: [u16; 32],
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
    fn emoe_cuda_host_register(ptr: *mut c_void, bytes: usize, out: *mut RawPinnedBuf) -> i32;
    fn emoe_cuda_host_unregister(buf: *mut RawPinnedBuf) -> i32;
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
    fn emoe_cuda_moe_gemv_q4_k(
        ctx: *mut OpaqueCtx,
        stream_id: u32,
        d_weights: *const c_void,
        d_input: *const f32,
        d_output: *mut f32,
        out_dim: u32,
        in_dim: u32,
    ) -> i32;
    fn emoe_cuda_moe_gemv_q6_k(
        ctx: *mut OpaqueCtx,
        stream_id: u32,
        d_weights: *const c_void,
        d_input: *const f32,
        d_output: *mut f32,
        out_dim: u32,
        in_dim: u32,
    ) -> i32;
    fn emoe_cuda_moe_gemv_iq2_xxs(
        ctx: *mut OpaqueCtx,
        stream_id: u32,
        d_weights: *const c_void,
        d_input: *const f32,
        d_output: *mut f32,
        out_dim: u32,
        in_dim: u32,
    ) -> i32;
    fn emoe_cuda_moe_dispatch_batch(
        ctx: *mut OpaqueCtx,
        stream_id: u32,
        d_expert_outputs: *const *const f32,
        h_routing_weights: *const f32,
        num_active: u32,
        out_dim: u32,
        d_final_out: *mut f32,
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

/// Safe RAII wrapper over `emoe_pinned_buf_t` allocated via `emoe_cuda_alloc_pinned`.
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
            reserved: EMOE_PIN_OWNED_ALLOC,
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

/// Borrow-checked RAII guard pinning caller-owned host memory via `cudaHostRegister`.
/// Automatically calls `cudaHostUnregister` on drop without freeing the underlying slice.
#[cfg(any(feature = "cuda", feature = "cuda-ref"))]
pub struct RegisteredPinned<'a> {
    raw: RawPinnedBuf,
    _borrow: PhantomData<&'a mut [u8]>,
}

#[cfg(any(feature = "cuda", feature = "cuda-ref"))]
impl<'a> RegisteredPinned<'a> {
    pub fn register(buf: &'a mut [u8]) -> Result<Self, CudaStatus> {
        let mut raw = RawPinnedBuf {
            ptr: core::ptr::null_mut(),
            bytes: 0,
            is_cuda_pinned: 0,
            reserved: EMOE_PIN_REGISTERED,
        };
        let st = CudaStatus::from_raw(unsafe {
            emoe_cuda_host_register(buf.as_mut_ptr().cast(), buf.len(), &mut raw)
        });
        if st != CudaStatus::Ok {
            return Err(st);
        }
        Ok(Self {
            raw,
            _borrow: PhantomData,
        })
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

    pub fn unregister(mut self) -> Result<(), CudaStatus> {
        let st = CudaStatus::from_raw(unsafe { emoe_cuda_host_unregister(&mut self.raw) });
        if st == CudaStatus::Ok {
            self.raw.ptr = core::ptr::null_mut();
            Ok(())
        } else {
            Err(st)
        }
    }
}

#[cfg(any(feature = "cuda", feature = "cuda-ref"))]
impl Drop for RegisteredPinned<'_> {
    fn drop(&mut self) {
        if !self.raw.ptr.is_null() {
            let _ = unsafe { emoe_cuda_host_unregister(&mut self.raw) };
        }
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

    /// Run quantized Q4_K MoE GEMV on device buffers (`in_dim % 256 == 0`).
    ///
    /// # Safety
    /// Pointers must reference valid device allocations sized for `out_dim x in_dim`.
    pub unsafe fn moe_gemv_q4_k(
        &self,
        stream_id: u32,
        d_weights: *const c_void,
        d_input: *const f32,
        d_output: *mut f32,
        out_dim: u32,
        in_dim: u32,
    ) -> Result<(), CudaStatus> {
        let st = CudaStatus::from_raw(unsafe {
            emoe_cuda_moe_gemv_q4_k(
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

    /// Run quantized Q6_K MoE GEMV on device buffers (`in_dim % 256 == 0`).
    ///
    /// # Safety
    /// Pointers must reference valid device allocations sized for `out_dim x in_dim`.
    pub unsafe fn moe_gemv_q6_k(
        &self,
        stream_id: u32,
        d_weights: *const c_void,
        d_input: *const f32,
        d_output: *mut f32,
        out_dim: u32,
        in_dim: u32,
    ) -> Result<(), CudaStatus> {
        let st = CudaStatus::from_raw(unsafe {
            emoe_cuda_moe_gemv_q6_k(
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

    /// Run quantized IQ2_XXS MoE GEMV on device buffers (`in_dim % 256 == 0`).
    ///
    /// # Safety
    /// Pointers must reference valid device allocations sized for `out_dim x in_dim`.
    pub unsafe fn moe_gemv_iq2_xxs(
        &self,
        stream_id: u32,
        d_weights: *const c_void,
        d_input: *const f32,
        d_output: *mut f32,
        out_dim: u32,
        in_dim: u32,
    ) -> Result<(), CudaStatus> {
        let st = CudaStatus::from_raw(unsafe {
            emoe_cuda_moe_gemv_iq2_xxs(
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

    /// Run fused weighted top_k expert output accumulation on `stream_id`.
    /// Single kernel launch for `d_expert_outputs.len() <= EMOE_DISPATCH_MAX_FUSED` (16).
    ///
    /// # Safety
    /// Every pointer in `d_expert_outputs` and `d_final_out` must reference valid device
    /// memory containing at least `out_dim` floats on `self`.
    pub unsafe fn moe_dispatch_batch(
        &self,
        stream_id: u32,
        d_expert_outputs: &[*const f32],
        h_routing_weights: &[f32],
        out_dim: u32,
        d_final_out: *mut f32,
    ) -> Result<(), CudaStatus> {
        if d_expert_outputs.len() != h_routing_weights.len() {
            return Err(CudaStatus::InvalidArg);
        }
        let num_active = u32::try_from(d_expert_outputs.len()).map_err(|_| CudaStatus::InvalidArg)?;
        let st = CudaStatus::from_raw(unsafe {
            emoe_cuda_moe_dispatch_batch(
                self.ptr.as_ptr(),
                stream_id,
                d_expert_outputs.as_ptr(),
                h_routing_weights.as_ptr(),
                num_active,
                out_dim,
                d_final_out,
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
        assert_eq!(size_of::<Q4KBlock>(), 144);
        assert_eq!(size_of::<Q6KBlock>(), 210);
        assert_eq!(size_of::<Iq2XxsBlock>(), 66);
        assert_eq!(size_of::<RawPinnedBuf>(), 24);
        assert_eq!(size_of::<RawDeviceInfo>(), 160);
    }

    #[test]
    fn device_info_works_in_all_modes() {
        let info = get_device_info(0).expect("device info");
        assert!(info.compute_major > 0);
        if info.is_cpu_ref {
            assert_eq!(info.compute_major, 8);
            assert_eq!(info.compute_minor, 9);
        }
        assert!(info.total_vram_bytes > 0);
    }

    #[cfg(any(feature = "cuda", feature = "cuda-ref"))]
    fn as_byte_slice<T: Copy>(val: &[T]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(val.as_ptr().cast::<u8>(), size_of_val(val)) }
    }

    #[cfg(any(feature = "cuda", feature = "cuda-ref"))]
    #[test]
    fn native_ffi_roundtrip_register_quants_and_dispatch() {
        let ctx = CudaContext::new(0, 2).expect("init");
        let mut pinned = PinnedBuffer::alloc(4096).expect("pinned");
        assert_eq!((pinned.as_slice().as_ptr() as usize) % 4096, 0);
        pinned.as_mut_slice()[..8].copy_from_slice(&0x0123_4567_89AB_CDEFu64.to_le_bytes());

        // Host register / unregister round-trip without freeing caller-owned vec.
        let mut caller_vec = vec![0xABu8; 4096];
        {
            let mut reg = RegisteredPinned::register(&mut caller_vec).expect("register");
            assert_eq!(reg.len(), 4096);
            reg.as_mut_slice()[0] = 0x5A;
            reg.unregister().expect("unregister");
        }
        assert_eq!(caller_vec[0], 0x5A);
        {
            let reg_drop = RegisteredPinned::register(&mut caller_vec).expect("register drop");
            assert_eq!(reg_drop.as_slice()[0], 0x5A);
        }
        assert_eq!(caller_vec[0], 0x5A);
        let mut empty: [u8; 0] = [];
        assert_eq!(
            RegisteredPinned::register(&mut empty).err(),
            Some(CudaStatus::InvalidArg)
        );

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

        // Q4_0 with odd block count (3 blocks = 96 elems) at +1B unaligned offset:
        // scale=1.0 (0x3C00), all nibbles=9 (+1), x=1.0 -> expected 96.0.
        let w_q4 = [Q4_0Block {
            d: 0x3C00,
            qs: [0x99; 16],
        }; 3];
        let mut w_q4_unaligned = vec![0xEEu8; 1 + size_of_val(&w_q4)];
        w_q4_unaligned[1..].copy_from_slice(as_byte_slice(&w_q4));
        let x256 = [1.0f32; 256];
        let x_bytes = as_byte_slice(&x256);

        // Q8_0 with 3 blocks at +1B unaligned offset: scale=0.5 (0x3800), q=2 -> expected 96.0.
        let w_q8 = [Q8_0Block {
            d: 0x3800,
            qs: [2i8; 32],
        }; 3];
        let mut w_q8_unaligned = vec![0xDDu8; 1 + size_of_val(&w_q8)];
        w_q8_unaligned[1..].copy_from_slice(as_byte_slice(&w_q8));

        // Q4_K: 1 super-block (256 elems), d=1.0 (0x3C00), dmin=0.0, all scales=1, all qs=0x33 (3)
        // -> 256 * 1.0 * 1 * 3 = 768.0.
        let w_q4k = [Q4KBlock {
            d: 0x3C00,
            dmin: 0x0000,
            scales: [1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1],
            qs: [0x33; 128],
        }];

        // Q6_K: 1 super-block (256 elems), d=1.0 (0x3C00), scales=1, ql=0x11, qh=0xAA (top bits=2 -> 0x21=33 -> 33-32=+1)
        // -> 256 * 1.0 * 1 * 1 = 256.0.
        let w_q6k = [Q6KBlock {
            ql: [0x11; 128],
            qh: [0xAA; 64],
            scales: [1i8; 16],
            d: 0x3C00,
        }];

        // IQ2_XXS: 1 super-block (256 elems), d=1.0 (0x3C00), grid_idx=0 (all 0x08 = 8),
        // aux1=0x00000000 (scale nibble=0 -> db = 0.5*0.25 = 0.125, signs=0 -> all +1)
        // -> 256 * 0.125 * 8 = 256.0.
        let w_iq2 = [Iq2XxsBlock {
            d: 0x3C00,
            qs: [0u16; 32],
        }];

        let d_w4 = ctx.alloc_device(w_q4_unaligned.len()).expect("dw4");
        let d_w8 = ctx.alloc_device(w_q8_unaligned.len()).expect("dw8");
        let d_w4k = ctx.alloc_device(size_of_val(&w_q4k)).expect("dw4k");
        let d_w6k = ctx.alloc_device(size_of_val(&w_q6k)).expect("dw6k");
        let d_wiq2 = ctx.alloc_device(size_of_val(&w_iq2)).expect("dwiq2");
        let d_x = ctx.alloc_device(x_bytes.len()).expect("dx");
        let d_y0 = ctx.alloc_device(4).expect("dy0");
        let d_y1 = ctx.alloc_device(4).expect("dy1");
        let d_yf = ctx.alloc_device(4).expect("dyf");

        unsafe {
            ctx.memcpy_h2d_async(0, d_w4, &w_q4_unaligned).expect("h2d w4");
            ctx.memcpy_h2d_async(0, d_w8, &w_q8_unaligned).expect("h2d w8");
            ctx.memcpy_h2d_async(0, d_w4k, as_byte_slice(&w_q4k))
                .expect("h2d w4k");
            ctx.memcpy_h2d_async(0, d_w6k, as_byte_slice(&w_q6k))
                .expect("h2d w6k");
            ctx.memcpy_h2d_async(0, d_wiq2, as_byte_slice(&w_iq2))
                .expect("h2d wiq2");
            ctx.memcpy_h2d_async(0, d_x, x_bytes).expect("h2d x");

            let read_scalar = |d_ptr: *const c_void| -> f32 {
                let mut y = [0f32; 1];
                let yb = std::slice::from_raw_parts_mut(y.as_mut_ptr().cast::<u8>(), 4);
                ctx.memcpy_d2h_async(0, yb, d_ptr).expect("d2h y");
                ctx.stream_sync(0).expect("sync y");
                y[0]
            };

            ctx.moe_gemv_q4_0(
                0,
                d_w4.cast::<u8>().add(1).cast(),
                d_x.cast::<f32>(),
                d_y0.cast::<f32>(),
                1,
                96,
            )
            .expect("gemv q4");
            let y0 = read_scalar(d_y0);
            assert!((y0 - 96.0).abs() < 1e-3, "q4_0 expected 96.0, got {y0}");

            ctx.moe_gemv_q8_0(
                0,
                d_w8.cast::<u8>().add(1).cast(),
                d_x.cast::<f32>(),
                d_y1.cast::<f32>(),
                1,
                96,
            )
            .expect("gemv q8");
            let y1 = read_scalar(d_y1);
            assert!((y1 - 96.0).abs() < 1e-3, "q8_0 expected 96.0, got {y1}");

            ctx.moe_gemv_q4_k(0, d_w4k, d_x.cast::<f32>(), d_yf.cast::<f32>(), 1, 256)
                .expect("gemv q4_k");
            let y4k = read_scalar(d_yf);
            assert!((y4k - 768.0).abs() < 1e-2, "q4_k expected 768.0, got {y4k}");

            ctx.moe_gemv_q6_k(0, d_w6k, d_x.cast::<f32>(), d_yf.cast::<f32>(), 1, 256)
                .expect("gemv q6_k");
            let y6k = read_scalar(d_yf);
            assert!((y6k - 256.0).abs() < 1e-2, "q6_k expected 256.0, got {y6k}");

            ctx.moe_gemv_iq2_xxs(0, d_wiq2, d_x.cast::<f32>(), d_yf.cast::<f32>(), 1, 256)
                .expect("gemv iq2_xxs");
            let yiq2 = read_scalar(d_yf);
            assert!(
                (yiq2 - 256.0).abs() < 1e-2,
                "iq2_xxs expected 256.0, got {yiq2}"
            );

            // Dispatch batch: mismatch rejected, 2 active, 18 active, 0 active.
            let outs2: [*const f32; 2] = [d_y0.cast::<f32>(), d_y1.cast::<f32>()];
            assert_eq!(
                ctx.moe_dispatch_batch(0, &outs2, &[0.5], 1, d_yf.cast::<f32>()),
                Err(CudaStatus::InvalidArg)
            );
            ctx.moe_dispatch_batch(0, &outs2, &[0.75, 0.25], 1, d_yf.cast::<f32>())
                .expect("dispatch 2");
            let yf2 = read_scalar(d_yf);
            assert!((yf2 - 96.0).abs() < 1e-3, "dispatch 2 expected 96.0, got {yf2}");

            let outs18: [*const f32; 18] = [d_y0.cast::<f32>(); 18];
            let w18 = [0.25f32; 18];
            ctx.moe_dispatch_batch(0, &outs18, &w18, 1, d_yf.cast::<f32>())
                .expect("dispatch 18");
            let yf18 = read_scalar(d_yf);
            assert!(
                (yf18 - 432.0).abs() < 1e-2,
                "dispatch 18 expected 432.0, got {yf18}"
            );

            ctx.moe_dispatch_batch(0, &[], &[], 1, d_yf.cast::<f32>())
                .expect("dispatch 0");
            assert_eq!(read_scalar(d_yf), 0.0);

            ctx.free_device(d_w4);
            ctx.free_device(d_w8);
            ctx.free_device(d_w4k);
            ctx.free_device(d_w6k);
            ctx.free_device(d_wiq2);
            ctx.free_device(d_x);
            ctx.free_device(d_y0);
            ctx.free_device(d_y1);
            ctx.free_device(d_yf);
            ctx.free_device(d_buf);
        }
    }
}
