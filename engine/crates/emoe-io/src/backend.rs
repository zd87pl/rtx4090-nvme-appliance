//! Core async I/O backend trait and request/completion types.

use std::fmt;
use std::time::Duration;

use crate::aligned::AlignedBuf;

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

    /// Drain up to `max` ready completions into `out`.
    fn poll(&self, max: usize, out: &mut Vec<IoCompletion>) -> usize;

    /// Wait up to `timeout` for a single completion.
    fn wait_one(&self, timeout: Duration) -> Option<IoCompletion>;

    /// Synchronous aligned read helper for benchmarking and verification.
    fn read_sync_aligned(&self, offset: u64, dst: &mut AlignedBuf) -> Result<usize, IoError>;
}
