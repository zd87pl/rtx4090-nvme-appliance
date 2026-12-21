//! Core async I/O backend trait and request/completion types.

use std::fmt;
use std::time::{Duration, Instant};

use crate::aligned::{AlignedBuf, PAGE_ALIGN};

#[derive(Debug)]
pub enum IoError {
    Os(std::io::Error),
    InvalidArgument(String),
    AllocationFailed(String),
    QueueFull,
    Closed,
    ChecksumMismatch { expected: u32, actual: u32 },
    Unsupported(String),
    BackpressureTimeout,
    InvalidSlotState(String),
}

impl fmt::Display for IoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Os(e) => write!(f, "OS I/O error: {e}"),
            Self::InvalidArgument(m) => write!(f, "invalid argument: {m}"),
            Self::AllocationFailed(m) => write!(f, "allocation failed: {m}"),
            Self::QueueFull => write!(f, "I/O submission queue full"),
            Self::Closed => write!(f, "I/O backend closed"),
            Self::ChecksumMismatch { expected, actual } => {
                write!(
                    f,
                    "CRC32C mismatch: expected 0x{expected:08x}, got 0x{actual:08x}"
                )
            }
            Self::Unsupported(m) => write!(f, "unsupported I/O operation: {m}"),
            Self::BackpressureTimeout => write!(f, "staging ring backpressure timeout"),
            Self::InvalidSlotState(m) => write!(f, "invalid staging slot state: {m}"),
        }
    }
}

impl std::error::Error for IoError {}

impl From<std::io::Error> for IoError {
    fn from(e: std::io::Error) -> Self {
        Self::Os(e)
    }
}

/// Asynchronous slab read descriptor.
#[derive(Debug, Clone, Copy)]
pub struct IoRequest {
    pub req_id: u64,
    pub slab_offset: u64,
    pub read_len: usize,
    pub slot_idx: usize,
    /// Optional CRC32C verification over the first `payload_len` bytes.
    pub verify_crc32c: Option<(u32, usize)>,
}

impl IoRequest {
    /// Returns true if offset and read length are exact multiples of 4096 B (`PAGE_ALIGN`).
    pub const fn is_page_aligned(&self) -> bool {
        (self.slab_offset % PAGE_ALIGN as u64 == 0) && (self.read_len % PAGE_ALIGN == 0)
    }

    /// Enforce strict 4 KiB page alignment on offset, length, and destination buffer for `O_DIRECT`.
    pub fn validate_direct_io(&self, dst: *const u8) -> Result<(), IoError> {
        if self.slab_offset % PAGE_ALIGN as u64 != 0 {
            return Err(IoError::InvalidArgument(format!(
                "O_DIRECT slab_offset {} is not aligned to PAGE_ALIGN ({PAGE_ALIGN})",
                self.slab_offset
            )));
        }
        if self.read_len % PAGE_ALIGN != 0 {
            return Err(IoError::InvalidArgument(format!(
                "O_DIRECT read_len {} is not a multiple of PAGE_ALIGN ({PAGE_ALIGN})",
                self.read_len
            )));
        }
        if self.read_len > 0 && (dst as usize) % PAGE_ALIGN != 0 {
            return Err(IoError::InvalidArgument(format!(
                "O_DIRECT buffer pointer {:p} is not aligned to PAGE_ALIGN ({PAGE_ALIGN})",
                dst
            )));
        }
        Ok(())
    }
}

/// Completion emitted when an [`IoRequest`] finishes.
#[derive(Debug)]
pub struct IoCompletion {
    pub req_id: u64,
    pub slot_idx: usize,
    pub bytes_read: usize,
    pub elapsed_ns: u64,
    pub result: Result<(), IoError>,
}

/// Async block-aligned reader abstraction implemented by POSIX `pread`, Linux `O_DIRECT`,
/// and Linux `io_uring`.
///
/// Includes MFlashKV-style split issue/finish primitives (`queue_read` -> `flush_submit` ->
/// `finish_ready` / `wait_with_timeout`) with safe defaults for existing backends.
pub trait IoBackend: Send + Sync {
    fn backend_name(&self) -> &'static str;
    fn supports_direct_io(&self) -> bool;
    fn queue_depth(&self) -> usize;

    /// Submit an async read into the caller-owned buffer `[dst, dst + cap)`.
    ///
    /// # Safety
    /// Caller must ensure `dst` remains valid, uniquely writable for `req.read_len` bytes
    /// (and `req.read_len <= cap`), and unaliased until the corresponding completion for
    /// `req.req_id` is observed via `poll` or `wait_one`.
    unsafe fn submit(&self, req: IoRequest, dst: *mut u8, cap: usize) -> Result<(), IoError>;

    /// Stage an async read without immediately kicking the kernel/worker doorbell.
    /// Call [`Self::flush_submit`] to submit the entire queued wave in one transition.
    ///
    /// # Safety
    /// Same lifetime and aliasing contract as [`Self::submit`].
    unsafe fn queue_read(&self, req: IoRequest, dst: *mut u8, cap: usize) -> Result<(), IoError> {
        unsafe { self.submit(req, dst, cap) }
    }

    /// Submit all reads staged via [`Self::queue_read`] in a single batched operation.
    /// Returns the number of requests newly submitted.
    fn flush_submit(&self) -> Result<usize, IoError> {
        Ok(0)
    }

    /// Drain up to `max` ready completions into `out`.
    fn poll(&self, max: usize, out: &mut Vec<IoCompletion>) -> usize;

    /// Non-blocking completion reaper for split issue/finish pipelines (zero polling sleep).
    fn finish_ready(&self, max: usize, out: &mut Vec<IoCompletion>) -> usize {
        self.poll(max, out)
    }

    /// Wait up to `timeout` for a single completion.
    fn wait_one(&self, timeout: Duration) -> Option<IoCompletion>;

    /// Wait up to `timeout` for at least one completion without busy-waiting.
    fn wait_with_timeout(&self, timeout: Duration) -> Option<IoCompletion> {
        self.wait_one(timeout)
    }

    /// Number of requests currently queued or in flight.
    fn pending_count(&self) -> usize {
        0
    }

    /// Synchronous aligned read helper for benchmarking and verification.
    fn read_sync_aligned(&self, offset: u64, dst: &mut AlignedBuf) -> Result<usize, IoError>;
}

/// Non-blocking drain of up to `max` ready completions in a split issue/finish wave.
pub fn drain_wave_nonblocking(
    backend: &dyn IoBackend,
    max: usize,
    out: &mut Vec<IoCompletion>,
) -> usize {
    backend.finish_ready(max, out)
}

/// Wait for up to `expected` completions using blocking timeout waits (zero busy-wait loops).
/// Returns the total number of completions appended to `out`.
pub fn wait_wave_completions(
    backend: &dyn IoBackend,
    expected: usize,
    timeout: Duration,
    out: &mut Vec<IoCompletion>,
) -> Result<usize, IoError> {
    if expected == 0 {
        return Ok(0);
    }
    let deadline = Instant::now() + timeout;
    let mut got = backend.finish_ready(expected, out);
    while got < expected {
        let now = Instant::now();
        if now >= deadline {
            return Err(IoError::BackpressureTimeout);
        }
        let remaining = deadline - now;
        match backend.wait_with_timeout(remaining) {
            Some(c) => {
                out.push(c);
                got += 1;
                if got < expected {
                    got += backend.finish_ready(expected - got, out);
                }
            }
            None => return Err(IoError::BackpressureTimeout),
        }
    }
    Ok(got)
}
