//! Zero-dependency Linux `io_uring` direct syscall backend + cross-platform UAPI ABI structs,
//! fixed slot table, and registered-buffer matcher.
//!
//! `uring_abi`, [`UringOpenOptions`], [`FixedSlotTable`], and [`RegisteredBuffer`] compile and
//! are unit-tested on ALL platforms (including macOS).

use std::sync::Arc;
use std::time::Duration;

use crate::aligned::AlignedBuf;
use crate::backend::{IoBackend, IoCompletion, IoError, IoRequest};
use crate::staging::StagingRing;

/// Linux `io_uring` kernel UAPI definitions (Linux 5.1+ / 5.6+ `IORING_OP_READ` / 5.11+ `EXT_ARG`).
pub mod uring_abi {
    pub const SYS_IO_URING_SETUP: i64 = 425;
    pub const SYS_IO_URING_ENTER: i64 = 426;
    pub const SYS_IO_URING_REGISTER: i64 = 427;

    // `enum io_uring_op`
    pub const IORING_OP_NOP: u8 = 0;
    pub const IORING_OP_READ_FIXED: u8 = 4;
    pub const IORING_OP_READ: u8 = 22;

    // `sqe->flags`
    pub const IOSQE_FIXED_FILE: u8 = 1 << 0;

    // `io_uring_setup` `params.flags`
    pub const IORING_SETUP_SQPOLL: u32 = 1 << 1;
    pub const IORING_SETUP_CQSIZE: u32 = 1 << 3;

    // `sq_ring->flags`
    pub const IORING_SQ_NEED_WAKEUP: u32 = 1 << 0;

    // `io_uring_enter` flags
    pub const IORING_ENTER_GETEVENTS: u32 = 1 << 0;
    pub const IORING_ENTER_SQ_WAKEUP: u32 = 1 << 1;
    pub const IORING_ENTER_EXT_ARG: u32 = 1 << 3;

    // `enum io_uring_register_op`
    pub const IORING_REGISTER_BUFFERS: u32 = 0;
    pub const IORING_UNREGISTER_BUFFERS: u32 = 1;
    pub const IORING_REGISTER_FILES: u32 = 2;
    pub const IORING_UNREGISTER_FILES: u32 = 3;

    pub const IORING_OFF_SQ_RING: u64 = 0;
    pub const IORING_OFF_CQ_RING: u64 = 0x0800_0000;
    pub const IORING_OFF_SQES: u64 = 0x1000_0000;

    /// Linux/POSIX `struct iovec` passed to `IORING_REGISTER_BUFFERS` (16 bytes on 64-bit).
    #[repr(C)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct IoVec {
        pub iov_base: *mut core::ffi::c_void,
        pub iov_len: usize,
    }

    impl Default for IoVec {
        fn default() -> Self {
            Self {
                iov_base: core::ptr::null_mut(),
                iov_len: 0,
            }
        }
    }

    /// Linux `__kernel_timespec` passed via `IORING_ENTER_EXT_ARG` (16 bytes).
    #[repr(C)]
    #[derive(Debug, Default, Clone, Copy)]
    pub struct KernelTimespec {
        pub tv_sec: i64,
        pub tv_nsec: i64,
    }

    /// Linux `struct io_uring_getevents_arg` passed to `io_uring_enter(2)` (24 bytes).
    #[repr(C)]
    #[derive(Debug, Default, Clone, Copy)]
    pub struct IoUringGeteventsArg {
        pub sigmask: u64,
        pub sigmask_sz: u32,
        pub pad: u32,
        pub ts: u64,
    }

    /// Submission queue ring offsets (`struct io_sqring_offsets`, 40 bytes).
    #[repr(C)]
    #[derive(Debug, Default, Clone, Copy)]
    pub struct IoSqringOffsets {
        pub head: u32,
        pub tail: u32,
        pub ring_mask: u32,
        pub ring_entries: u32,
        pub flags: u32,
        pub dropped: u32,
        pub array: u32,
        pub resv1: u32,
        pub user_addr: u64,
    }

    /// Completion queue ring offsets (`struct io_cqring_offsets`, 40 bytes).
    #[repr(C)]
    #[derive(Debug, Default, Clone, Copy)]
    pub struct IoCqringOffsets {
        pub head: u32,
        pub tail: u32,
        pub ring_mask: u32,
        pub ring_entries: u32,
        pub overflow: u32,
        pub cqes: u32,
        pub flags: u32,
        pub resv1: u32,
        pub user_addr: u64,
    }

    /// Setup parameters passed to `io_uring_setup(2)` (`struct io_uring_params`, 120 bytes).
    #[repr(C)]
    #[derive(Debug, Default, Clone, Copy)]
    pub struct IoUringParams {
        pub sq_entries: u32,
        pub cq_entries: u32,
        pub flags: u32,
        pub sq_thread_cpu: u32,
        pub sq_thread_idle: u32,
        pub features: u32,
        pub wq_fd: u32,
        pub resv: [u32; 3],
        pub sq_off: IoSqringOffsets,
        pub cq_off: IoCqringOffsets,
    }

    /// Submission queue entry (`struct io_uring_sqe`, 64 bytes).
    #[repr(C)]
    #[derive(Debug, Default, Clone, Copy)]
    pub struct IoUringSqe {
        pub opcode: u8,
        pub flags: u8,
        pub ioprio: u16,
        pub fd: i32,
        pub off: u64,
        pub addr: u64,
        pub len: u32,
        pub op_flags: u32,
        pub user_data: u64,
        pub buf_index_or_group: u16,
        pub personality: u16,
        pub splice_fd_in: i32,
        pub addr3: u64,
        pub resv: u64,
    }

    /// Completion queue entry (`struct io_uring_cqe`, 16 bytes).
    #[repr(C)]
    #[derive(Debug, Default, Clone, Copy)]
    pub struct IoUringCqe {
        pub user_data: u64,
        pub res: i32,
        pub flags: u32,
    }
}

/// Options controlling `LinuxIoUringBackend::open_with_options`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UringOpenOptions {
    pub use_direct: bool,
    pub register_files: bool,
    pub enable_sqpoll: bool,
    pub sq_thread_idle_ms: u32,
}

impl Default for UringOpenOptions {
    fn default() -> Self {
        Self {
            use_direct: true,
            register_files: true,
            enable_sqpoll: false,
            sq_thread_idle_ms: 2000,
        }
    }
}

struct SlotEntry<T> {
    generation: u32,
    value: Option<T>,
}

/// Fixed-capacity O(1) inflight request slot table replacing `HashMap` on the hot path.
///
/// Encodes `(generation << 32) | slot_index` into `sqe.user_data` so stale or duplicate
/// completions are rejected safely in constant time with zero hashing or heap allocation.
pub struct FixedSlotTable<T> {
    slots: Vec<SlotEntry<T>>,
    free: Vec<u32>,
    len: usize,
    next_gen: u32,
}

impl<T> FixedSlotTable<T> {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.min(u32::MAX as usize);
        let mut slots = Vec::with_capacity(cap);
        for _ in 0..cap {
            slots.push(SlotEntry {
                generation: 0,
                value: None,
            });
        }
        // Push in reverse so low indices are popped first for cache locality.
        let mut free = Vec::with_capacity(cap);
        for i in (0..cap).rev() {
            free.push(i as u32);
        }
        Self {
            slots,
            free,
            len: 0,
            next_gen: 1,
        }
    }

    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn is_full(&self) -> bool {
        self.free.is_empty()
    }

    pub fn pack_user_data(slot_idx: u32, generation: u32) -> u64 {
        (u64::from(generation) << 32) | u64::from(slot_idx)
    }

    pub fn unpack_user_data(user_data: u64) -> (usize, u32) {
        ((user_data & 0xFFFF_FFFF) as usize, (user_data >> 32) as u32)
    }

    /// Insert `value` into a free slot and return its generation-tagged `user_data`.
    pub fn insert(&mut self, value: T) -> Result<u64, T> {
        let Some(idx) = self.free.pop() else {
            return Err(value);
        };
        let generation = self.alloc_gen();
        let entry = &mut self.slots[idx as usize];
        entry.generation = generation;
        entry.value = Some(value);
        self.len += 1;
        Ok(Self::pack_user_data(idx, generation))
    }

    /// Remove and return the value matching `user_data`, rejecting stale/invalid tokens.
    pub fn take(&mut self, user_data: u64) -> Option<T> {
        let (idx, generation) = Self::unpack_user_data(user_data);
        if generation == 0 {
            return None;
        }
        let entry = self.slots.get_mut(idx)?;
        if entry.generation != generation {
            return None;
        }
        let val = entry.value.take()?;
        entry.generation = 0;
        self.free.push(idx as u32);
        self.len = self.len.saturating_sub(1);
        Some(val)
    }

    /// Roll back a just-inserted slot on synchronous submission failure.
    pub fn rollback(&mut self, user_data: u64) -> Option<T> {
        self.take(user_data)
    }

    fn alloc_gen(&mut self) -> u32 {
        let g = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1);
        if self.next_gen == 0 {
            self.next_gen = 1;
        }
        g
    }
}

/// Registered fixed-buffer range matching an `IORING_REGISTER_BUFFERS` `iovec` slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegisteredBuffer {
    pub base: usize,
    pub len: usize,
    pub buf_index: u16,
}

/// Validate raw `(base, len)` buffer ranges for `IORING_REGISTER_BUFFERS`.
///
/// Rejects empty sets, counts exceeding `u16::MAX + 1` (since `sqe.buf_index` is `u16`),
/// null/zero-length buffers, and address-range overflows.
pub fn validate_buffer_registration_ranges(
    ranges: &[(usize, usize)],
) -> Result<Vec<RegisteredBuffer>, IoError> {
    if ranges.is_empty() {
        return Err(IoError::InvalidArgument(
            "cannot register an empty buffer set with io_uring".into(),
        ));
    }
    if ranges.len() > (u16::MAX as usize + 1) {
        return Err(IoError::InvalidArgument(format!(
            "cannot register {} buffers with io_uring (max {})",
            ranges.len(),
            u16::MAX as usize + 1
        )));
    }
    let mut out = Vec::with_capacity(ranges.len());
    for (idx, &(base, len)) in ranges.iter().enumerate() {
        if base == 0 || len == 0 {
            return Err(IoError::InvalidArgument(format!(
                "registered buffer {idx} must have non-null base and non-zero length"
            )));
        }
        if base.checked_add(len).is_none() {
            return Err(IoError::InvalidArgument(format!(
                "registered buffer {idx} address range overflows usize"
            )));
        }
        out.push(RegisteredBuffer {
            base,
            len,
            buf_index: idx as u16,
        });
    }
    Ok(out)
}

/// Look up a registered fixed buffer covering `[dst, dst + read_len)`.
///
/// Checks `preferred_slot` in O(1) first (matching `StagingRing` slot numbering) before
/// scanning the remaining registered ranges.
pub fn find_fixed_buffer(
    ranges: &[RegisteredBuffer],
    preferred_slot: usize,
    dst: usize,
    read_len: usize,
) -> Option<u16> {
    let end = dst.checked_add(read_len)?;
    let contains = |r: &RegisteredBuffer| -> bool {
        if let Some(rend) = r.base.checked_add(r.len) {
            dst >= r.base && end <= rend
        } else {
            false
        }
    };
    if let Some(r) = ranges.get(preferred_slot) {
        if contains(r) {
            return Some(r.buf_index);
        }
    }
    ranges.iter().find(|r| contains(r)).map(|r| r.buf_index)
}

#[cfg(target_os = "linux")]
mod linux_impl {
    use super::*;
    use std::fs::{File, OpenOptions};
    use std::os::unix::fs::OpenOptionsExt;
    use std::os::unix::io::AsRawFd;
    use std::ptr;
    use std::sync::atomic::{fence, AtomicU32, Ordering};
    use std::sync::Mutex;
    use std::time::Instant;
    use uring_abi::*;

    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const MAP_SHARED: i32 = 0x01;
    const MAP_POPULATE: i32 = 0x08000;
    const MAP_FAILED: *mut core::ffi::c_void = !0usize as *mut core::ffi::c_void;

    const EPERM: i32 = 1;
    const ENOMEM: i32 = 12;
    const EACCES: i32 = 13;
    const EINVAL: i32 = 22;
    const ETIME: i32 = 62;
    const EOPNOTSUPP: i32 = 95;

    extern "C" {
        fn syscall(num: core::ffi::c_long, ...) -> core::ffi::c_long;
        fn mmap(
            addr: *mut core::ffi::c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut core::ffi::c_void;
        fn munmap(addr: *mut core::ffi::c_void, length: usize) -> i32;
        fn close(fd: i32) -> i32;
    }

    struct InflightMeta {
        req: IoRequest,
        dst: usize,
        start: Instant,
    }

    struct RingState {
        slots: FixedSlotTable<InflightMeta>,
        registered_buffers: Vec<RegisteredBuffer>,
        // Keeps StagingRing buffer allocations alive until after IORING_UNREGISTER_BUFFERS.
        registered_ring_keepalive: Option<Arc<StagingRing>>,
        buffers_fallback_reason: Option<String>,
        queued_to_submit: u32,
        last_overflow_raw: u32,
        overflow_total: u64,
    }

    /// Direct zero-dependency Linux `io_uring` backend supporting `IORING_REGISTER_BUFFERS`
    /// (`READ_FIXED`), `IORING_REGISTER_FILES` (`IOSQE_FIXED_FILE`), fixed slot lookup, and
    /// optional `IORING_SETUP_SQPOLL` with clean fallback.
    pub struct LinuxIoUringBackend {
        file: File,
        ring_fd: i32,
        direct_active: bool,
        fixed_files_active: bool,
        fixed_files_fallback_reason: Option<String>,
        sqpoll_active: bool,
        sqpoll_fallback_reason: Option<String>,
        depth: usize,
        sq_ring: *mut u8,
        sq_ring_len: usize,
        cq_ring: *mut u8,
        cq_ring_len: usize,
        sqes: *mut IoUringSqe,
        sqes_len: usize,
        sq_off: IoSqringOffsets,
        cq_off: IoCqringOffsets,
        state: Mutex<RingState>,
    }

    // SAFETY: access to rings, slot table, and registered buffer list is serialized through `state`.
    unsafe impl Send for LinuxIoUringBackend {}
    unsafe impl Sync for LinuxIoUringBackend {}

    impl LinuxIoUringBackend {
        pub fn open<P: AsRef<std::path::Path>>(
            path: P,
            queue_depth: usize,
            use_direct: bool,
        ) -> Result<Self, IoError> {
            Self::open_with_options(
                path,
                queue_depth,
                UringOpenOptions {
                    use_direct,
                    ..UringOpenOptions::default()
                },
            )
        }

        pub fn open_with_options<P: AsRef<std::path::Path>>(
            path: P,
            queue_depth: usize,
            opts: UringOpenOptions,
        ) -> Result<Self, IoError> {
            let depth = queue_depth.max(4).next_power_of_two() as u32;
            let (file, direct_active) = if opts.use_direct {
                match OpenOptions::new()
                    .read(true)
                    .custom_flags(crate::linux_direct::LINUX_O_DIRECT)
                    .open(path.as_ref())
                {
                    Ok(f) => {
                        // Probe a 4096-byte aligned read to detect FS-level EINVAL (e.g. tmpfs).
                        let mut probe = AlignedBuf::new_page_aligned(4096, false)?;
                        match crate::posix::pread_exact(&f, 0, probe.as_mut_slice()) {
                            Ok(_) => (f, true),
                            Err(IoError::Os(e)) if e.raw_os_error() == Some(EINVAL) => {
                                (File::open(path.as_ref())?, false)
                            }
                            Err(_) => (f, true),
                        }
                    }
                    Err(e) if e.raw_os_error() == Some(EINVAL) => {
                        (File::open(path.as_ref())?, false)
                    }
                    Err(e) => return Err(IoError::Os(e)),
                }
            } else {
                (File::open(path.as_ref())?, false)
            };

            let mut sqpoll_active = opts.enable_sqpoll;
            let mut sqpoll_fallback_reason: Option<String> = None;
            let initial_flags = IORING_SETUP_CQSIZE
                | if opts.enable_sqpoll {
                    IORING_SETUP_SQPOLL
                } else {
                    0
                };
            let mut params = IoUringParams {
                flags: initial_flags,
                cq_entries: depth.saturating_mul(2),
                sq_thread_idle: if opts.enable_sqpoll {
                    opts.sq_thread_idle_ms
                } else {
                    0
                },
                ..IoUringParams::default()
            };
            // SAFETY: io_uring_setup expects a valid pointer to IoUringParams.
            let mut ring_fd = unsafe {
                syscall(
                    SYS_IO_URING_SETUP as core::ffi::c_long,
                    depth as core::ffi::c_long,
                    &mut params as *mut IoUringParams,
                )
            };
            if ring_fd < 0 && opts.enable_sqpoll {
                let err = std::io::Error::last_os_error();
                if matches!(
                    err.raw_os_error(),
                    Some(EPERM | EACCES | EINVAL | EOPNOTSUPP)
                ) {
                    sqpoll_active = false;
                    sqpoll_fallback_reason = Some(format!(
                        "IORING_SETUP_SQPOLL unavailable ({err}); fell back to interrupt/enter ring"
                    ));
                    params = IoUringParams {
                        flags: IORING_SETUP_CQSIZE,
                        cq_entries: depth.saturating_mul(2),
                        ..IoUringParams::default()
                    };
                    ring_fd = unsafe {
                        syscall(
                            SYS_IO_URING_SETUP as core::ffi::c_long,
                            depth as core::ffi::c_long,
                            &mut params as *mut IoUringParams,
                        )
                    };
                }
            }
            if ring_fd < 0 && std::io::Error::last_os_error().raw_os_error() == Some(EINVAL) {
                // Retry without IORING_SETUP_CQSIZE on older kernels (< 5.5).
                if sqpoll_active {
                    sqpoll_active = false;
                    sqpoll_fallback_reason = Some(
                        "io_uring setup required fallback to default params (no CQSIZE/SQPOLL)"
                            .into(),
                    );
                }
                params = IoUringParams::default();
                ring_fd = unsafe {
                    syscall(
                        SYS_IO_URING_SETUP as core::ffi::c_long,
                        depth as core::ffi::c_long,
                        &mut params as *mut IoUringParams,
                    )
                };
            }
            if ring_fd < 0 {
                return Err(IoError::Os(std::io::Error::last_os_error()));
            }
            let ring_fd = ring_fd as i32;

            let sq_ring_len = params.sq_off.array as usize
                + params.sq_entries as usize * std::mem::size_of::<u32>();
            let cq_ring_len = params.cq_off.cqes as usize
                + params.cq_entries as usize * std::mem::size_of::<IoUringCqe>();
            if (params.sq_off.head as usize).saturating_add(4) > sq_ring_len
                || (params.sq_off.tail as usize).saturating_add(4) > sq_ring_len
                || (params.sq_off.ring_mask as usize).saturating_add(4) > sq_ring_len
                || (params.sq_off.flags as usize).saturating_add(4) > sq_ring_len
                || (params.cq_off.head as usize).saturating_add(4) > cq_ring_len
                || (params.cq_off.tail as usize).saturating_add(4) > cq_ring_len
                || (params.cq_off.ring_mask as usize).saturating_add(4) > cq_ring_len
                || (params.cq_off.overflow as usize).saturating_add(4) > cq_ring_len
            {
                unsafe { close(ring_fd) };
                return Err(IoError::InvalidArgument(
                    "io_uring ring offsets out of bounds".into(),
                ));
            }
            let sqes_len = params.sq_entries as usize * std::mem::size_of::<IoUringSqe>();

            // SAFETY: mapping valid offsets returned by io_uring_setup.
            let sq_ring = unsafe {
                mmap(
                    ptr::null_mut(),
                    sq_ring_len,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED | MAP_POPULATE,
                    ring_fd,
                    IORING_OFF_SQ_RING as i64,
                )
            };
            if sq_ring == MAP_FAILED {
                unsafe { close(ring_fd) };
                return Err(IoError::Os(std::io::Error::last_os_error()));
            }
            let cq_ring = unsafe {
                mmap(
                    ptr::null_mut(),
                    cq_ring_len,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED | MAP_POPULATE,
                    ring_fd,
                    IORING_OFF_CQ_RING as i64,
                )
            };
            if cq_ring == MAP_FAILED {
                unsafe {
                    munmap(sq_ring, sq_ring_len);
                    close(ring_fd);
                }
                return Err(IoError::Os(std::io::Error::last_os_error()));
            }
            let sqes = unsafe {
                mmap(
                    ptr::null_mut(),
                    sqes_len,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED | MAP_POPULATE,
                    ring_fd,
                    IORING_OFF_SQES as i64,
                )
            };
            if sqes == MAP_FAILED {
                unsafe {
                    munmap(cq_ring, cq_ring_len);
                    munmap(sq_ring, sq_ring_len);
                    close(ring_fd);
                }
                return Err(IoError::Os(std::io::Error::last_os_error()));
            }

            let mut fixed_files_active = false;
            let mut fixed_files_fallback_reason: Option<String> = None;
            if opts.register_files {
                let raw_fd: i32 = file.as_raw_fd();
                // SAFETY: `raw_fd` is valid and remains owned by `self.file` until after
                // `IORING_UNREGISTER_FILES` and `close(ring_fd)` run in `Drop::drop`.
                let rc = unsafe {
                    syscall(
                        SYS_IO_URING_REGISTER as core::ffi::c_long,
                        ring_fd as core::ffi::c_long,
                        IORING_REGISTER_FILES as core::ffi::c_long,
                        &raw_fd as *const i32 as *const core::ffi::c_void,
                        1 as core::ffi::c_long,
                    )
                };
                if rc == 0 {
                    fixed_files_active = true;
                } else {
                    let err = std::io::Error::last_os_error();
                    fixed_files_fallback_reason = Some(format!(
                        "IORING_REGISTER_FILES failed ({err}); using raw fd submissions"
                    ));
                }
            }

            Ok(Self {
                file,
                ring_fd,
                direct_active,
                fixed_files_active,
                fixed_files_fallback_reason,
                sqpoll_active,
                sqpoll_fallback_reason,
                depth: params.sq_entries as usize,
                sq_ring: sq_ring.cast(),
                sq_ring_len,
                cq_ring: cq_ring.cast(),
                cq_ring_len,
                sqes: sqes.cast(),
                sqes_len,
                sq_off: params.sq_off,
                cq_off: params.cq_off,
                state: Mutex::new(RingState {
                    slots: FixedSlotTable::new(params.sq_entries as usize),
                    registered_buffers: Vec::new(),
                    registered_ring_keepalive: None,
                    buffers_fallback_reason: None,
                    queued_to_submit: 0,
                    last_overflow_raw: 0,
                    overflow_total: 0,
                }),
            })
        }

        /// Register all slot buffers of `ring` via `IORING_REGISTER_BUFFERS` so matching reads
        /// automatically issue `IORING_OP_READ_FIXED`.
        ///
        /// Retains an `Arc<StagingRing>` clone until `unregister_buffers()` or `Drop`, ensuring
        /// registered kernel buffer pointers never dangle. Returns `Ok(false)` on graceful
        /// fallback (`EPERM`/`ENOMEM`/`EINVAL`/`EOPNOTSUPP`).
        pub fn try_register_staging_ring(&self, ring: &Arc<StagingRing>) -> Result<bool, IoError> {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(ref existing) = st.registered_ring_keepalive {
                if Arc::ptr_eq(existing, ring) {
                    return Ok(true);
                }
                return Err(IoError::InvalidArgument(
                    "another StagingRing is already registered; unregister first".into(),
                ));
            }
            if !st.slots.is_empty() {
                return Err(IoError::InvalidArgument(
                    "cannot register buffers with inflight io_uring requests".into(),
                ));
            }

            let raw_ranges = ring.slot_buffer_ranges();
            let usize_ranges: Vec<(usize, usize)> =
                raw_ranges.iter().map(|&(p, l)| (p as usize, l)).collect();
            let validated = validate_buffer_registration_ranges(&usize_ranges)?;
            let iovecs: Vec<IoVec> = raw_ranges
                .into_iter()
                .map(|(p, l)| IoVec {
                    iov_base: p.cast(),
                    iov_len: l,
                })
                .collect();

            // SAFETY: `iovecs` is read synchronously by the kernel during io_uring_register,
            // and `ring`'s buffers stay pinned at stable addresses via `registered_ring_keepalive`
            // until after IORING_UNREGISTER_BUFFERS completes.
            let rc = unsafe {
                syscall(
                    SYS_IO_URING_REGISTER as core::ffi::c_long,
                    self.ring_fd as core::ffi::c_long,
                    IORING_REGISTER_BUFFERS as core::ffi::c_long,
                    iovecs.as_ptr() as *const core::ffi::c_void,
                    iovecs.len() as core::ffi::c_long,
                )
            };
            if rc == 0 {
                st.registered_buffers = validated;
                st.registered_ring_keepalive = Some(Arc::clone(ring));
                st.buffers_fallback_reason = None;
                Ok(true)
            } else {
                let err = std::io::Error::last_os_error();
                if matches!(
                    err.raw_os_error(),
                    Some(EPERM | ENOMEM | EINVAL | EOPNOTSUPP)
                ) {
                    st.buffers_fallback_reason = Some(format!(
                        "IORING_REGISTER_BUFFERS unavailable ({err}); using IORING_OP_READ"
                    ));
                    Ok(false)
                } else {
                    Err(IoError::Os(err))
                }
            }
        }

        /// Unregister previously registered staging buffers (must have zero inflight requests).
        pub fn unregister_buffers(&self) -> Result<(), IoError> {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if st.registered_buffers.is_empty() {
                return Ok(());
            }
            if !st.slots.is_empty() {
                return Err(IoError::InvalidArgument(
                    "cannot unregister buffers with inflight io_uring requests".into(),
                ));
            }
            let rc = unsafe {
                syscall(
                    SYS_IO_URING_REGISTER as core::ffi::c_long,
                    self.ring_fd as core::ffi::c_long,
                    IORING_UNREGISTER_BUFFERS as core::ffi::c_long,
                    ptr::null::<core::ffi::c_void>(),
                    0 as core::ffi::c_long,
                )
            };
            if rc < 0 {
                return Err(IoError::Os(std::io::Error::last_os_error()));
            }
            st.registered_buffers.clear();
            st.registered_ring_keepalive = None;
            Ok(())
        }

        pub fn registered_buffers_count(&self) -> usize {
            self.state
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .registered_buffers
                .len()
        }

        pub fn registered_files_active(&self) -> bool {
            self.fixed_files_active
        }

        pub fn sqpoll_active(&self) -> bool {
            self.sqpoll_active
        }

        pub fn sqpoll_fallback_reason(&self) -> Option<&str> {
            self.sqpoll_fallback_reason.as_deref()
        }

        pub fn fixed_files_fallback_reason(&self) -> Option<&str> {
            self.fixed_files_fallback_reason.as_deref()
        }

        pub fn fixed_buffers_fallback_reason(&self) -> Option<String> {
            self.state
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .buffers_fallback_reason
                .clone()
        }

        /// Total number of CQ overflow events observed since ring creation.
        pub fn cq_overflow_count(&self) -> u64 {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            self.record_cq_overflow(&mut st);
            st.overflow_total
        }

        fn sq_need_wakeup(&self) -> bool {
            // Pair with Release store to sq_tail so we never miss a sleeping SQPOLL thread.
            fence(Ordering::SeqCst);
            // SAFETY: sq_off.flags bounds validated in open_with_options().
            unsafe {
                let flags_ptr =
                    self.sq_ring.add(self.sq_off.flags as usize) as *const AtomicU32;
                (*flags_ptr).load(Ordering::Relaxed) & IORING_SQ_NEED_WAKEUP != 0
            }
        }

        fn record_cq_overflow(&self, st: &mut RingState) -> bool {
            // SAFETY: cq_off.overflow bounds validated during open_with_options().
            let cur = unsafe {
                let overflow_ptr =
                    self.cq_ring.add(self.cq_off.overflow as usize) as *const AtomicU32;
                (*overflow_ptr).load(Ordering::Acquire)
            };
            if cur != st.last_overflow_raw {
                let delta = cur.wrapping_sub(st.last_overflow_raw);
                st.last_overflow_raw = cur;
                st.overflow_total = st.overflow_total.saturating_add(u64::from(delta));
                true
            } else {
                false
            }
        }

        /// Enqueue an SQE into the submission ring while holding `st`, returning
        /// `(prev_head, tail_after, user_data)`.
        unsafe fn push_sqe_locked(
            &self,
            st: &mut RingState,
            req: IoRequest,
            dst: *mut u8,
        ) -> Result<(u32, u32, u64), IoError> {
            if st.slots.is_full() {
                return Err(IoError::QueueFull);
            }
            let (head, tail, sq_mask, sq_array, sq_tail_ptr) = unsafe {
                let sq_head_ptr =
                    self.sq_ring.add(self.sq_off.head as usize) as *const AtomicU32;
                let sq_tail_ptr =
                    self.sq_ring.add(self.sq_off.tail as usize) as *const AtomicU32;
                let sq_mask = *(self.sq_ring.add(self.sq_off.ring_mask as usize) as *const u32);
                let sq_array = self.sq_ring.add(self.sq_off.array as usize) as *mut u32;
                (
                    (*sq_head_ptr).load(Ordering::Acquire),
                    (*sq_tail_ptr).load(Ordering::Relaxed),
                    sq_mask,
                    sq_array,
                    sq_tail_ptr,
                )
            };
            if tail.wrapping_sub(head) >= self.depth as u32 {
                return Err(IoError::QueueFull);
            }

            let user_data = match st.slots.insert(InflightMeta {
                req,
                dst: dst as usize,
                start: Instant::now(),
            }) {
                Ok(ud) => ud,
                Err(_) => return Err(IoError::QueueFull),
            };

            let (opcode, buf_index) = match find_fixed_buffer(
                &st.registered_buffers,
                req.slot_idx,
                dst as usize,
                req.read_len,
            ) {
                Some(bidx) => (IORING_OP_READ_FIXED, bidx),
                None => (IORING_OP_READ, 0),
            };
            let (fd, sqe_flags) = if self.fixed_files_active {
                (0i32, IOSQE_FIXED_FILE)
            } else {
                (self.file.as_raw_fd(), 0u8)
            };

            let idx = tail & sq_mask;
            let next_tail = tail.wrapping_add(1);
            unsafe {
                let sqe = self.sqes.add(idx as usize);
                *sqe = IoUringSqe {
                    opcode,
                    flags: sqe_flags,
                    fd,
                    off: req.slab_offset,
                    addr: dst as u64,
                    len: req.read_len as u32,
                    user_data,
                    buf_index_or_group: buf_index,
                    ..IoUringSqe::default()
                };
                *sq_array.add(idx as usize) = idx;
                (*sq_tail_ptr).store(next_tail, Ordering::Release);
            }
            st.queued_to_submit = st.queued_to_submit.saturating_add(1);
            Ok((head, next_tail, user_data))
        }

        /// Drain raw CQEs under the ring mutex, then validate short reads and compute CRC32C
        /// strictly OUTSIDE the mutex to avoid blocking concurrent submit/poll callers.
        fn drain_and_verify(&self, max: usize, out: &mut Vec<IoCompletion>) -> usize {
            let mut raw_done: Vec<(InflightMeta, i32)> = Vec::new();
            {
                let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                self.record_cq_overflow(&mut st);
                // SAFETY: offsets validated at setup; Acquire orders reads after kernel writes.
                unsafe {
                    let cq_head_ptr =
                        self.cq_ring.add(self.cq_off.head as usize) as *const AtomicU32;
                    let cq_tail_ptr =
                        self.cq_ring.add(self.cq_off.tail as usize) as *const AtomicU32;
                    let cq_mask =
                        *(self.cq_ring.add(self.cq_off.ring_mask as usize) as *const u32);
                    let cqes = self.cq_ring.add(self.cq_off.cqes as usize) as *const IoUringCqe;

                    let mut head = (*cq_head_ptr).load(Ordering::Relaxed);
                    let tail = (*cq_tail_ptr).load(Ordering::Acquire);
                    while head != tail && raw_done.len() < max {
                        let cqe = *cqes.add((head & cq_mask) as usize);
                        head = head.wrapping_add(1);
                        if let Some(meta) = st.slots.take(cqe.user_data) {
                            raw_done.push((meta, cqe.res));
                        }
                    }
                    (*cq_head_ptr).store(head, Ordering::Release);
                }
            } // Mutex released BEFORE short-read / CRC32C work!

            let count = raw_done.len();
            for (meta, res_code) in raw_done {
                let elapsed_ns = meta.start.elapsed().as_nanos() as u64;
                let comp = if res_code < 0 {
                    IoCompletion {
                        req_id: meta.req.req_id,
                        slot_idx: meta.req.slot_idx,
                        bytes_read: 0,
                        elapsed_ns,
                        result: Err(IoError::Os(std::io::Error::from_raw_os_error(-res_code))),
                    }
                } else {
                    let n = res_code as usize;
                    let res = if n < meta.req.read_len {
                        Err(IoError::Os(std::io::Error::new(
                            std::io::ErrorKind::UnexpectedEof,
                            format!(
                                "short io_uring read: got {n} bytes, expected {}",
                                meta.req.read_len
                            ),
                        )))
                    } else if let Some((expected, plen)) = meta.req.verify_crc32c {
                        // SAFETY: caller's staging slot stays exclusively reserved until caller
                        // consumes this completion.
                        let slice = unsafe {
                            std::slice::from_raw_parts(meta.dst as *const u8, plen.min(n))
                        };
                        let actual = emoe_format::crc32c(slice);
                        if actual != expected {
                            Err(IoError::ChecksumMismatch { expected, actual })
                        } else {
                            Ok(())
                        }
                    } else {
                        Ok(())
                    };
                    IoCompletion {
                        req_id: meta.req.req_id,
                        slot_idx: meta.req.slot_idx,
                        bytes_read: n,
                        elapsed_ns,
                        result: res,
                    }
                };
                out.push(comp);
            }
            count
        }
    }

    impl Drop for LinuxIoUringBackend {
        fn drop(&mut self) {
            let st = self.state.get_mut().unwrap_or_else(|p| p.into_inner());
            unsafe {
                // Explicitly unregister buffers and files before tearing down mappings/fd,
                // and strictly BEFORE dropping `registered_ring_keepalive` or `self.file`.
                if !st.registered_buffers.is_empty() {
                    let _ = syscall(
                        SYS_IO_URING_REGISTER as core::ffi::c_long,
                        self.ring_fd as core::ffi::c_long,
                        IORING_UNREGISTER_BUFFERS as core::ffi::c_long,
                        ptr::null::<core::ffi::c_void>(),
                        0 as core::ffi::c_long,
                    );
                    st.registered_buffers.clear();
                }
                if self.fixed_files_active {
                    let _ = syscall(
                        SYS_IO_URING_REGISTER as core::ffi::c_long,
                        self.ring_fd as core::ffi::c_long,
                        IORING_UNREGISTER_FILES as core::ffi::c_long,
                        ptr::null::<core::ffi::c_void>(),
                        0 as core::ffi::c_long,
                    );
                    self.fixed_files_active = false;
                }
                munmap(self.sqes.cast(), self.sqes_len);
                munmap(self.cq_ring.cast(), self.cq_ring_len);
                munmap(self.sq_ring.cast(), self.sq_ring_len);
                close(self.ring_fd);
            }
            st.registered_ring_keepalive = None;
        }
    }

    impl IoBackend for LinuxIoUringBackend {
        fn backend_name(&self) -> &'static str {
            match (self.direct_active, self.sqpoll_active) {
                (true, true) => "linux-io-uring-direct-sqpoll",
                (true, false) => "linux-io-uring-direct",
                (false, true) => "linux-io-uring-sqpoll",
                (false, false) => "linux-io-uring",
            }
        }

        fn supports_direct_io(&self) -> bool {
            self.direct_active
        }

        fn queue_depth(&self) -> usize {
            self.depth
        }

        unsafe fn queue_read(
            &self,
            req: IoRequest,
            dst: *mut u8,
            cap: usize,
        ) -> Result<(), IoError> {
            if req.read_len > cap {
                return Err(IoError::InvalidArgument(
                    "read_len exceeds buffer capacity".into(),
                ));
            }
            if self.direct_active {
                req.validate_direct_io(dst)?;
            }
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let _ = unsafe { self.push_sqe_locked(&mut st, req, dst)? };
            Ok(())
        }

        fn flush_submit(&self) -> Result<usize, IoError> {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let to_submit = st.queued_to_submit;
            if to_submit == 0 {
                return Ok(0);
            }
            if self.sqpoll_active {
                if !self.sq_need_wakeup() {
                    st.queued_to_submit = 0;
                    return Ok(to_submit as usize);
                }
                let rc = unsafe {
                    syscall(
                        SYS_IO_URING_ENTER as core::ffi::c_long,
                        self.ring_fd as core::ffi::c_long,
                        to_submit as core::ffi::c_long,
                        0i64 as core::ffi::c_long,
                        IORING_ENTER_SQ_WAKEUP as core::ffi::c_long,
                        ptr::null::<core::ffi::c_void>(),
                        0usize,
                    )
                };
                if rc < 0 {
                    return Err(IoError::Os(std::io::Error::last_os_error()));
                }
                st.queued_to_submit = 0;
                return Ok(to_submit as usize);
            }

            let prev_head = unsafe {
                let sq_head_ptr =
                    self.sq_ring.add(self.sq_off.head as usize) as *const AtomicU32;
                (*sq_head_ptr).load(Ordering::Acquire)
            };
            let rc = unsafe {
                syscall(
                    SYS_IO_URING_ENTER as core::ffi::c_long,
                    self.ring_fd as core::ffi::c_long,
                    to_submit as core::ffi::c_long,
                    0i64 as core::ffi::c_long,
                    0i64 as core::ffi::c_long,
                    ptr::null::<core::ffi::c_void>(),
                    0usize,
                )
            };
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                let new_head = unsafe {
                    let sq_head_ptr =
                        self.sq_ring.add(self.sq_off.head as usize) as *const AtomicU32;
                    (*sq_head_ptr).load(Ordering::Acquire)
                };
                let consumed = new_head.wrapping_sub(prev_head).min(to_submit);
                st.queued_to_submit = to_submit.saturating_sub(consumed);
                return Err(IoError::Os(err));
            }
            let submitted = (rc as u32).min(to_submit);
            st.queued_to_submit = to_submit.saturating_sub(submitted);
            Ok(submitted as usize)
        }

        unsafe fn submit(&self, req: IoRequest, dst: *mut u8, cap: usize) -> Result<(), IoError> {
            if req.read_len > cap {
                return Err(IoError::InvalidArgument(
                    "read_len exceeds buffer capacity".into(),
                ));
            }
            if self.direct_active {
                req.validate_direct_io(dst)?;
            }
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let (_prev_head, next_tail, user_data) =
                unsafe { self.push_sqe_locked(&mut st, req, dst)? };
            let to_submit = st.queued_to_submit;

            if self.sqpoll_active {
                if !self.sq_need_wakeup() {
                    st.queued_to_submit = 0;
                    return Ok(());
                }
                let rc = unsafe {
                    syscall(
                        SYS_IO_URING_ENTER as core::ffi::c_long,
                        self.ring_fd as core::ffi::c_long,
                        to_submit as core::ffi::c_long,
                        0i64 as core::ffi::c_long,
                        IORING_ENTER_SQ_WAKEUP as core::ffi::c_long,
                        ptr::null::<core::ffi::c_void>(),
                        0usize,
                    )
                };
                if rc < 0 {
                    // Under SQPOLL the kernel thread may already have raced to read the SQE,
                    // so do not roll back `sq_tail` or free `user_data` here.
                    return Err(IoError::Os(std::io::Error::last_os_error()));
                }
                st.queued_to_submit = 0;
                return Ok(());
            }

            let rc = unsafe {
                syscall(
                    SYS_IO_URING_ENTER as core::ffi::c_long,
                    self.ring_fd as core::ffi::c_long,
                    to_submit as core::ffi::c_long,
                    0i64 as core::ffi::c_long,
                    0i64 as core::ffi::c_long,
                    ptr::null::<core::ffi::c_void>(),
                    0usize,
                )
            };
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                let new_head = unsafe {
                    let sq_head_ptr =
                        self.sq_ring.add(self.sq_off.head as usize) as *const AtomicU32;
                    (*sq_head_ptr).load(Ordering::Acquire)
                };
                if new_head != next_tail && to_submit == 1 {
                    let prev_tail = next_tail.wrapping_sub(1);
                    unsafe {
                        let sq_tail_ptr =
                            self.sq_ring.add(self.sq_off.tail as usize) as *const AtomicU32;
                        (*sq_tail_ptr).store(prev_tail, Ordering::Release);
                    }
                    let _ = st.slots.rollback(user_data);
                    st.queued_to_submit = 0;
                }
                return Err(IoError::Os(err));
            }
            st.queued_to_submit = to_submit.saturating_sub((rc as u32).min(to_submit));
            Ok(())
        }

        fn poll(&self, max: usize, out: &mut Vec<IoCompletion>) -> usize {
            self.drain_and_verify(max, out)
        }

        fn pending_count(&self) -> usize {
            let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            st.slots.len()
        }

        fn wait_one(&self, timeout: Duration) -> Option<IoCompletion> {
            let mut out = Vec::with_capacity(1);
            let deadline = Instant::now() + timeout;
            loop {
                if self.drain_and_verify(1, &mut out) > 0 {
                    return out.pop();
                }
                {
                    let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                    self.record_cq_overflow(&mut st);
                    if st.slots.is_empty() {
                        return None;
                    }
                }
                let now = Instant::now();
                if now >= deadline {
                    return None;
                }
                let remaining = deadline - now;
                let ts = KernelTimespec {
                    tv_sec: remaining.as_secs() as i64,
                    tv_nsec: remaining.subsec_nanos() as i64,
                };
                let arg = IoUringGeteventsArg {
                    sigmask: 0,
                    sigmask_sz: 0,
                    pad: 0,
                    ts: &ts as *const KernelTimespec as u64,
                };
                let wakeup = if self.sqpoll_active && self.sq_need_wakeup() {
                    IORING_ENTER_SQ_WAKEUP
                } else {
                    0
                };
                let rc = unsafe {
                    syscall(
                        SYS_IO_URING_ENTER as core::ffi::c_long,
                        self.ring_fd as core::ffi::c_long,
                        0i64 as core::ffi::c_long,
                        1i64 as core::ffi::c_long,
                        (IORING_ENTER_GETEVENTS | IORING_ENTER_EXT_ARG | wakeup)
                            as core::ffi::c_long,
                        &arg as *const IoUringGeteventsArg as *const core::ffi::c_void,
                        std::mem::size_of::<IoUringGeteventsArg>(),
                    )
                };
                if rc < 0 {
                    let err = std::io::Error::last_os_error().raw_os_error();
                    if err == Some(EINVAL) {
                        // Older kernel (< 5.11) lacks IORING_ENTER_EXT_ARG; fall back cleanly.
                        unsafe {
                            let _ = syscall(
                                SYS_IO_URING_ENTER as core::ffi::c_long,
                                self.ring_fd as core::ffi::c_long,
                                0i64 as core::ffi::c_long,
                                1i64 as core::ffi::c_long,
                                (IORING_ENTER_GETEVENTS | wakeup) as core::ffi::c_long,
                                ptr::null::<core::ffi::c_void>(),
                                0usize,
                            );
                        }
                    } else if err == Some(ETIME) {
                        // ETIME: timeout expired in kernel.
                        if self.drain_and_verify(1, &mut out) > 0 {
                            return out.pop();
                        }
                        return None;
                    }
                }
            }
        }

        fn read_sync_aligned(&self, offset: u64, dst: &mut AlignedBuf) -> Result<usize, IoError> {
            if self.direct_active {
                dst.validate_page_aligned()?;
                if offset % crate::aligned::PAGE_ALIGN as u64 != 0 {
                    return Err(IoError::InvalidArgument(format!(
                        "O_DIRECT offset {offset} is not 4096-byte aligned"
                    )));
                }
            }
            crate::posix::pread_exact(&self.file, offset, dst.as_mut_slice())
        }
    }
}

#[cfg(target_os = "linux")]
pub use linux_impl::LinuxIoUringBackend;

#[cfg(not(target_os = "linux"))]
pub struct LinuxIoUringBackend;

#[cfg(not(target_os = "linux"))]
impl LinuxIoUringBackend {
    pub fn open<P: AsRef<std::path::Path>>(
        path: P,
        queue_depth: usize,
        use_direct: bool,
    ) -> Result<Self, IoError> {
        Self::open_with_options(
            path,
            queue_depth,
            UringOpenOptions {
                use_direct,
                ..UringOpenOptions::default()
            },
        )
    }

    pub fn open_with_options<P: AsRef<std::path::Path>>(
        _path: P,
        _queue_depth: usize,
        _opts: UringOpenOptions,
    ) -> Result<Self, IoError> {
        Err(IoError::Unsupported(
            "LinuxIoUringBackend requires target_os = \"linux\"".into(),
        ))
    }

    pub fn try_register_staging_ring(&self, _ring: &Arc<StagingRing>) -> Result<bool, IoError> {
        Ok(false)
    }

    pub fn unregister_buffers(&self) -> Result<(), IoError> {
        Ok(())
    }

    pub fn registered_buffers_count(&self) -> usize {
        0
    }

    pub fn registered_files_active(&self) -> bool {
        false
    }

    pub fn sqpoll_active(&self) -> bool {
        false
    }

    pub fn sqpoll_fallback_reason(&self) -> Option<&str> {
        Some("SQPOLL requires target_os = \"linux\"")
    }

    pub fn fixed_files_fallback_reason(&self) -> Option<&str> {
        Some("IORING_REGISTER_FILES requires target_os = \"linux\"")
    }

    pub fn fixed_buffers_fallback_reason(&self) -> Option<String> {
        Some("IORING_REGISTER_BUFFERS requires target_os = \"linux\"".into())
    }

    pub fn cq_overflow_count(&self) -> u64 {
        0
    }
}

#[cfg(not(target_os = "linux"))]
impl IoBackend for LinuxIoUringBackend {
    fn backend_name(&self) -> &'static str {
        "linux-io-uring-stub"
    }
    fn supports_direct_io(&self) -> bool {
        false
    }
    fn queue_depth(&self) -> usize {
        0
    }
    unsafe fn submit(&self, _req: IoRequest, _dst: *mut u8, _cap: usize) -> Result<(), IoError> {
        Err(IoError::Unsupported("not on linux".into()))
    }
    fn poll(&self, _max: usize, _out: &mut Vec<IoCompletion>) -> usize {
        0
    }
    fn wait_one(&self, _timeout: Duration) -> Option<IoCompletion> {
        None
    }
    fn read_sync_aligned(&self, _offset: u64, _dst: &mut AlignedBuf) -> Result<usize, IoError> {
        Err(IoError::Unsupported("not on linux".into()))
    }
}
