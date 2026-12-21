//! Zero-dependency Linux `io_uring` direct syscall backend + cross-platform UAPI ABI structs.
//!
//! `uring_abi` compiles and is layout-verified on ALL platforms (including macOS M5).

use std::time::Duration;

use crate::aligned::AlignedBuf;
use crate::backend::{IoBackend, IoCompletion, IoError, IoRequest};

/// Linux `io_uring` kernel UAPI definitions (Linux 5.1+ / 5.6+ `IORING_OP_READ`).
pub mod uring_abi {
    pub const SYS_IO_URING_SETUP: i64 = 425;
    pub const SYS_IO_URING_ENTER: i64 = 426;
    pub const SYS_IO_URING_REGISTER: i64 = 427;

    pub const IORING_OP_NOP: u8 = 0;
    pub const IORING_OP_READ: u8 = 22;

    pub const IORING_SETUP_CQSIZE: u32 = 1 << 3;
    pub const IORING_ENTER_GETEVENTS: u32 = 1 << 0;
    pub const IORING_ENTER_EXT_ARG: u32 = 1 << 3;
    pub const IORING_OFF_SQ_RING: u64 = 0;
    pub const IORING_OFF_CQ_RING: u64 = 0x0800_0000;
    pub const IORING_OFF_SQES: u64 = 0x1000_0000;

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

#[cfg(target_os = "linux")]
mod linux_impl {
    use super::*;
    use std::collections::HashMap;
    use std::fs::{File, OpenOptions};
    use std::os::unix::fs::OpenOptionsExt;
    use std::os::unix::io::AsRawFd;
    use std::ptr;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::Mutex;
    use std::time::Instant;
    use uring_abi::*;

    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const MAP_SHARED: i32 = 0x01;
    const MAP_POPULATE: i32 = 0x08000;
    const MAP_FAILED: *mut core::ffi::c_void = !0usize as *mut core::ffi::c_void;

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
        pending: HashMap<u64, InflightMeta>,
        queued_to_submit: u32,
        last_overflow_raw: u32,
        overflow_total: u64,
    }

    /// Direct zero-dependency Linux `io_uring` backend with deep queue depth.
    pub struct LinuxIoUringBackend {
        file: File,
        ring_fd: i32,
        direct_active: bool,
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

    // SAFETY: access to rings and pending map is serialized through `self.state` mutex.
    unsafe impl Send for LinuxIoUringBackend {}
    unsafe impl Sync for LinuxIoUringBackend {}

    impl LinuxIoUringBackend {
        pub fn open<P: AsRef<std::path::Path>>(
            path: P,
            queue_depth: usize,
            use_direct: bool,
        ) -> Result<Self, IoError> {
            let depth = queue_depth.max(4).next_power_of_two() as u32;
            let (file, direct_active) = if use_direct {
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
                            Err(IoError::Os(e)) if e.raw_os_error() == Some(22) => {
                                (File::open(path.as_ref())?, false)
                            }
                            Err(_) => (f, true),
                        }
                    }
                    Err(e) if e.raw_os_error() == Some(22) => (File::open(path.as_ref())?, false),
                    Err(e) => return Err(IoError::Os(e)),
                }
            } else {
                (File::open(path.as_ref())?, false)
            };

            let mut params = IoUringParams {
                flags: IORING_SETUP_CQSIZE,
                cq_entries: depth.saturating_mul(2),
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
            if ring_fd < 0 && std::io::Error::last_os_error().raw_os_error() == Some(22) {
                // Retry without IORING_SETUP_CQSIZE on older kernels (< 5.5).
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
            if (params.cq_off.overflow as usize).saturating_add(4) > cq_ring_len {
                unsafe { close(ring_fd) };
                return Err(IoError::InvalidArgument(
                    "io_uring cq_off.overflow out of bounds".into(),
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

            Ok(Self {
                file,
                ring_fd,
                direct_active,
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
                    pending: HashMap::with_capacity(params.sq_entries as usize),
                    queued_to_submit: 0,
                    last_overflow_raw: 0,
                    overflow_total: 0,
                }),
            })
        }

        /// Total number of CQ overflow events observed since ring creation.
        pub fn cq_overflow_count(&self) -> u64 {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            self.record_cq_overflow(&mut st);
            st.overflow_total
        }

        fn record_cq_overflow(&self, st: &mut RingState) -> bool {
            // SAFETY: cq_off.overflow bounds validated during open().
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

        /// Enqueue an SQE into the submission ring while holding `st`, returning `(prev_head, tail_after)`.
        unsafe fn push_sqe_locked(
            &self,
            st: &mut RingState,
            req: IoRequest,
            dst: *mut u8,
        ) -> Result<(u32, u32), IoError> {
            if st.pending.len() >= self.depth {
                return Err(IoError::QueueFull);
            }
            unsafe {
                let sq_head_ptr = self.sq_ring.add(self.sq_off.head as usize) as *const AtomicU32;
                let sq_tail_ptr = self.sq_ring.add(self.sq_off.tail as usize) as *const AtomicU32;
                let sq_mask = *(self.sq_ring.add(self.sq_off.ring_mask as usize) as *const u32);
                let sq_array = self.sq_ring.add(self.sq_off.array as usize) as *mut u32;

                let head = (*sq_head_ptr).load(Ordering::Acquire);
                let tail = (*sq_tail_ptr).load(Ordering::Relaxed);
                if tail.wrapping_sub(head) >= self.depth as u32 {
                    return Err(IoError::QueueFull);
                }

                let idx = tail & sq_mask;
                let sqe = self.sqes.add(idx as usize);
                *sqe = IoUringSqe {
                    opcode: IORING_OP_READ,
                    fd: self.file.as_raw_fd(),
                    off: req.slab_offset,
                    addr: dst as u64,
                    len: req.read_len as u32,
                    user_data: req.req_id,
                    ..IoUringSqe::default()
                };
                *sq_array.add(idx as usize) = idx;
                let next_tail = tail.wrapping_add(1);
                (*sq_tail_ptr).store(next_tail, Ordering::Release);

                st.pending.insert(
                    req.req_id,
                    InflightMeta {
                        req,
                        dst: dst as usize,
                        start: Instant::now(),
                    },
                );
                st.queued_to_submit = st.queued_to_submit.saturating_add(1);
                Ok((head, next_tail))
            }
        }

        /// Drain raw CQEs under the ring mutex, then validate short reads and compute CRC32C
        /// strictly OUTSIDE the mutex to avoid blocking concurrent submit/poll callers.
        fn drain_and_verify(&self, max: usize, out: &mut Vec<IoCompletion>) -> usize {
            let mut raw_done: Vec<(InflightMeta, i32)> = Vec::new();
            {
                let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                self.record_cq_overflow(&mut st);
                // SAFETY: offsets validated by kernel at setup; Acquire orders reads after kernel writes.
                unsafe {
                    let cq_head_ptr =
                        self.cq_ring.add(self.cq_off.head as usize) as *const AtomicU32;
                    let cq_tail_ptr =
                        self.cq_ring.add(self.cq_off.tail as usize) as *const AtomicU32;
                    let cq_mask = *(self.cq_ring.add(self.cq_off.ring_mask as usize) as *const u32);
                    let cqes = self.cq_ring.add(self.cq_off.cqes as usize) as *const IoUringCqe;

                    let mut head = (*cq_head_ptr).load(Ordering::Relaxed);
                    let tail = (*cq_tail_ptr).load(Ordering::Acquire);
                    while head != tail && raw_done.len() < max {
                        let cqe = *cqes.add((head & cq_mask) as usize);
                        head = head.wrapping_add(1);
                        if let Some(meta) = st.pending.remove(&cqe.user_data) {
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
            unsafe {
                munmap(self.sqes.cast(), self.sqes_len);
                munmap(self.cq_ring.cast(), self.cq_ring_len);
                munmap(self.sq_ring.cast(), self.sq_ring_len);
                close(self.ring_fd);
            }
        }
    }

    impl IoBackend for LinuxIoUringBackend {
        fn backend_name(&self) -> &'static str {
            if self.direct_active {
                "linux-io-uring-direct"
            } else {
                "linux-io-uring"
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
            let prev_head = unsafe {
                let sq_head_ptr = self.sq_ring.add(self.sq_off.head as usize) as *const AtomicU32;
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
            let (_prev_head, next_tail) = unsafe { self.push_sqe_locked(&mut st, req, dst)? };
            let to_submit = st.queued_to_submit;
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
                    st.pending.remove(&req.req_id);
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
            st.pending.len()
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
                    if st.pending.is_empty() {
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
                let rc = unsafe {
                    syscall(
                        SYS_IO_URING_ENTER as core::ffi::c_long,
                        self.ring_fd as core::ffi::c_long,
                        0i64 as core::ffi::c_long,
                        1i64 as core::ffi::c_long,
                        (IORING_ENTER_GETEVENTS | IORING_ENTER_EXT_ARG) as core::ffi::c_long,
                        &arg as *const IoUringGeteventsArg as *const core::ffi::c_void,
                        std::mem::size_of::<IoUringGeteventsArg>(),
                    )
                };
                if rc < 0 {
                    let err = std::io::Error::last_os_error().raw_os_error();
                    if err == Some(22) {
                        // Older kernel (< 5.11) lacks IORING_ENTER_EXT_ARG; fall back cleanly.
                        unsafe {
                            let _ = syscall(
                                SYS_IO_URING_ENTER as core::ffi::c_long,
                                self.ring_fd as core::ffi::c_long,
                                0i64 as core::ffi::c_long,
                                1i64 as core::ffi::c_long,
                                IORING_ENTER_GETEVENTS as core::ffi::c_long,
                                ptr::null::<core::ffi::c_void>(),
                                0usize,
                            );
                        }
                    } else if err == Some(62) {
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
        _path: P,
        _queue_depth: usize,
        _use_direct: bool,
    ) -> Result<Self, IoError> {
        Err(IoError::Unsupported(
            "LinuxIoUringBackend requires target_os = \"linux\"".into(),
        ))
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
