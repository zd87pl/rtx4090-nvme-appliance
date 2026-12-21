//! Linux `O_DIRECT` + `pread` async backend with automatic `EINVAL` fallback.

use std::path::Path;
use std::time::Duration;

#[cfg(target_os = "linux")]
use std::collections::VecDeque;
#[cfg(target_os = "linux")]
use std::fs::{File, OpenOptions};
#[cfg(target_os = "linux")]
use std::os::unix::fs::OpenOptionsExt;
#[cfg(target_os = "linux")]
use std::sync::{Arc, Condvar, Mutex};
#[cfg(target_os = "linux")]
use std::thread::{self, JoinHandle};
#[cfg(target_os = "linux")]
use std::time::Instant;

use crate::aligned::AlignedBuf;
use crate::backend::{IoBackend, IoCompletion, IoError, IoRequest};

/// Linux `O_DIRECT` flag values by architecture (verified against Linux UAPI `fcntl.h`).
#[cfg(target_arch = "x86_64")]
pub const LINUX_O_DIRECT: i32 = 0x4000;
#[cfg(target_arch = "aarch64")]
pub const LINUX_O_DIRECT: i32 = 0x10000;
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub const LINUX_O_DIRECT: i32 = 0x4000;

/// Portable constant getter used in cross-platform ABI tests.
pub const fn o_direct_flag_for_arch(arch: &str) -> i32 {
    match arch.as_bytes() {
        b"aarch64" => 0x10000,
        _ => 0x4000,
    }
}

#[cfg(target_os = "linux")]
struct DirectJob {
    req: IoRequest,
    dst: usize,
    cap: usize,
}

#[cfg(target_os = "linux")]
struct DirectQueue {
    staged: VecDeque<DirectJob>,
    jobs: VecDeque<DirectJob>,
    /// Total requests already submitted to `jobs` or actively executing on workers.
    /// Does NOT double-count `jobs.len()`.
    inflight: usize,
    shutdown: bool,
}

/// Linux `O_DIRECT` worker-pool reader that falls back to buffered `pread` if the filesystem
/// (for example `tmpfs`) rejects `O_DIRECT` with `EINVAL`.
#[cfg(target_os = "linux")]
pub struct LinuxDirectIoBackend {
    file: Arc<File>,
    direct_active: bool,
    fallback_reason: Option<String>,
    queue: Arc<(Mutex<DirectQueue>, Condvar)>,
    completions: Arc<(Mutex<VecDeque<IoCompletion>>, Condvar)>,
    workers: Vec<JoinHandle<()>>,
    max_queue: usize,
}

#[cfg(target_os = "linux")]
impl LinuxDirectIoBackend {
    pub fn open<P: AsRef<Path>>(
        path: P,
        worker_count: usize,
        queue_depth: usize,
    ) -> Result<Self, IoError> {
        let path_ref = path.as_ref();
        let (file, direct_active, fallback_reason) = match OpenOptions::new()
            .read(true)
            .custom_flags(LINUX_O_DIRECT)
            .open(path_ref)
        {
            Ok(f) => {
                // Probe a 4096-byte aligned read to detect FS-level EINVAL (e.g. tmpfs).
                let mut probe = AlignedBuf::new_page_aligned(4096, false)?;
                match crate::posix::pread_exact(&f, 0, probe.as_mut_slice()) {
                    Ok(_) => (f, true, None),
                    Err(IoError::Os(e)) if e.raw_os_error() == Some(22) => {
                        let bf = File::open(path_ref)?;
                        (
                            bf,
                            false,
                            Some("O_DIRECT probe returned EINVAL; using buffered pread".into()),
                        )
                    }
                    Err(_) => (f, true, None),
                }
            }
            Err(e) if e.raw_os_error() == Some(22) => {
                let bf = File::open(path_ref)?;
                (
                    bf,
                    false,
                    Some("open(O_DIRECT) returned EINVAL; using buffered pread".into()),
                )
            }
            Err(e) => return Err(IoError::Os(e)),
        };

        let file = Arc::new(file);
        let worker_count = worker_count.max(1);
        let max_queue = queue_depth.max(worker_count);
        let queue = Arc::new((
            Mutex::new(DirectQueue {
                staged: VecDeque::with_capacity(max_queue),
                jobs: VecDeque::with_capacity(max_queue),
                inflight: 0,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let completions = Arc::new((
            Mutex::new(VecDeque::with_capacity(max_queue)),
            Condvar::new(),
        ));
        let mut workers = Vec::with_capacity(worker_count);
        for idx in 0..worker_count {
            let f = Arc::clone(&file);
            let q = Arc::clone(&queue);
            let c = Arc::clone(&completions);
            workers.push(
                thread::Builder::new()
                    .name(format!("emoe-dio-{idx}"))
                    .spawn(move || loop {
                        let job = {
                            let (lock, cv) = &*q;
                            let mut st = lock.lock().unwrap_or_else(|p| p.into_inner());
                            while st.jobs.is_empty() && !st.shutdown {
                                st = cv.wait(st).unwrap_or_else(|p| p.into_inner());
                            }
                            match st.jobs.pop_front() {
                                Some(j) => j,
                                None if st.shutdown => return,
                                None => continue,
                            }
                        };
                        let start = Instant::now();
                        let slice = unsafe {
                            std::slice::from_raw_parts_mut(
                                job.dst as *mut u8,
                                job.req.read_len.min(job.cap),
                            )
                        };
                        let res = crate::posix::pread_exact(&f, job.req.slab_offset, slice)
                            .and_then(|n| {
                                if let Some((expected, plen)) = job.req.verify_crc32c {
                                    let actual = emoe_format::crc32c(&slice[..plen.min(n)]);
                                    if actual != expected {
                                        return Err(IoError::ChecksumMismatch { expected, actual });
                                    }
                                }
                                Ok(n)
                            });
                        let elapsed_ns = start.elapsed().as_nanos() as u64;
                        {
                            let (ql, _) = &*q;
                            let mut qst = ql.lock().unwrap_or_else(|p| p.into_inner());
                            qst.inflight = qst.inflight.saturating_sub(1);
                        }
                        let comp = match res {
                            Ok(bytes_read) => IoCompletion {
                                req_id: job.req.req_id,
                                slot_idx: job.req.slot_idx,
                                bytes_read,
                                elapsed_ns,
                                result: Ok(()),
                            },
                            Err(e) => IoCompletion {
                                req_id: job.req.req_id,
                                slot_idx: job.req.slot_idx,
                                bytes_read: 0,
                                elapsed_ns,
                                result: Err(e),
                            },
                        };
                        let (cl, ccv) = &*c;
                        cl.lock().unwrap_or_else(|p| p.into_inner()).push_back(comp);
                        ccv.notify_one();
                    })
                    .map_err(IoError::Os)?,
            );
        }

        Ok(Self {
            file,
            direct_active,
            fallback_reason,
            queue,
            completions,
            workers,
            max_queue,
        })
    }

    pub fn fallback_reason(&self) -> Option<&str> {
        self.fallback_reason.as_deref()
    }
}

#[cfg(target_os = "linux")]
impl Drop for LinuxDirectIoBackend {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.queue;
            let mut st = lock.lock().unwrap_or_else(|p| p.into_inner());
            st.shutdown = true;
            cv.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

#[cfg(target_os = "linux")]
impl IoBackend for LinuxDirectIoBackend {
    fn backend_name(&self) -> &'static str {
        if self.direct_active {
            "linux-o-direct"
        } else {
            "linux-o-direct-fallback"
        }
    }

    fn supports_direct_io(&self) -> bool {
        self.direct_active
    }

    fn queue_depth(&self) -> usize {
        self.max_queue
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
        let (lock, cv) = &*self.queue;
        let mut st = lock.lock().unwrap_or_else(|p| p.into_inner());
        if st.shutdown {
            return Err(IoError::Closed);
        }
        if st.staged.len() + st.inflight >= self.max_queue {
            return Err(IoError::QueueFull);
        }
        st.jobs.push_back(DirectJob {
            req,
            dst: dst as usize,
            cap,
        });
        st.inflight += 1;
        cv.notify_one();
        Ok(())
    }

    unsafe fn queue_read(&self, req: IoRequest, dst: *mut u8, cap: usize) -> Result<(), IoError> {
        if req.read_len > cap {
            return Err(IoError::InvalidArgument(
                "read_len exceeds buffer capacity".into(),
            ));
        }
        if self.direct_active {
            req.validate_direct_io(dst)?;
        }
        let (lock, _) = &*self.queue;
        let mut st = lock.lock().unwrap_or_else(|p| p.into_inner());
        if st.shutdown {
            return Err(IoError::Closed);
        }
        if st.staged.len() + st.inflight >= self.max_queue {
            return Err(IoError::QueueFull);
        }
        st.staged.push_back(DirectJob {
            req,
            dst: dst as usize,
            cap,
        });
        Ok(())
    }

    fn flush_submit(&self) -> Result<usize, IoError> {
        let (lock, cv) = &*self.queue;
        let mut st = lock.lock().unwrap_or_else(|p| p.into_inner());
        if st.shutdown {
            return Err(IoError::Closed);
        }
        let mut moved = 0usize;
        while let Some(job) = st.staged.pop_front() {
            st.jobs.push_back(job);
            st.inflight += 1;
            moved += 1;
        }
        if moved > 0 {
            cv.notify_all();
        }
        Ok(moved)
    }

    fn pending_count(&self) -> usize {
        let (lock, _) = &*self.queue;
        let st = lock.lock().unwrap_or_else(|p| p.into_inner());
        st.staged.len() + st.inflight
    }

    fn poll(&self, max: usize, out: &mut Vec<IoCompletion>) -> usize {
        let (lock, _) = &*self.completions;
        let mut st = lock.lock().unwrap_or_else(|p| p.into_inner());
        let mut n = 0;
        while n < max {
            match st.pop_front() {
                Some(c) => {
                    out.push(c);
                    n += 1;
                }
                None => break,
            }
        }
        n
    }

    fn wait_one(&self, timeout: Duration) -> Option<IoCompletion> {
        let (lock, cv) = &*self.completions;
        let mut st = lock.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(c) = st.pop_front() {
            return Some(c);
        }
        let (mut st, _) = cv
            .wait_timeout_while(st, timeout, |q| q.is_empty())
            .unwrap_or_else(|p| p.into_inner());
        st.pop_front()
    }

    fn read_sync_aligned(&self, offset: u64, dst: &mut AlignedBuf) -> Result<usize, IoError> {
        crate::posix::pread_exact(&self.file, offset, dst.as_mut_slice())
    }
}

/// Non-Linux stub so API callers get a clear runtime error without conditional breakage.
#[cfg(not(target_os = "linux"))]
pub struct LinuxDirectIoBackend;

#[cfg(not(target_os = "linux"))]
impl LinuxDirectIoBackend {
    pub fn open<P: AsRef<Path>>(
        _path: P,
        _worker_count: usize,
        _queue_depth: usize,
    ) -> Result<Self, IoError> {
        Err(IoError::Unsupported(
            "LinuxDirectIoBackend requires target_os = \"linux\"".into(),
        ))
    }
}

#[cfg(not(target_os = "linux"))]
impl IoBackend for LinuxDirectIoBackend {
    fn backend_name(&self) -> &'static str {
        "linux-o-direct-stub"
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
