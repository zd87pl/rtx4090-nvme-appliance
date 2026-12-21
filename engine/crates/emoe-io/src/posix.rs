//! Portable POSIX `pread` thread-pool async backend with optional macOS `F_NOCACHE`.

use std::collections::VecDeque;
use std::fs::File;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(target_os = "macos")]
use std::os::unix::io::AsRawFd;

use emoe_format::crc32c;

use crate::aligned::AlignedBuf;
use crate::backend::{IoBackend, IoCompletion, IoError, IoRequest};

#[cfg(target_os = "macos")]
const F_NOCACHE: core::ffi::c_int = 48;

#[cfg(target_os = "macos")]
extern "C" {
    fn fcntl(fd: core::ffi::c_int, cmd: core::ffi::c_int, ...) -> core::ffi::c_int;
}

struct PendingJob {
    req: IoRequest,
    dst: usize, // stored as usize to cross worker thread boundary cleanly
    cap: usize,
}

struct QueueState {
    staged: VecDeque<PendingJob>,
    jobs: VecDeque<PendingJob>,
    /// Total requests already submitted to `jobs` or actively executing on workers.
    /// Does NOT double-count `jobs.len()`.
    inflight: usize,
    shutdown: bool,
}

struct CompletionState {
    done: VecDeque<IoCompletion>,
}

/// Thread-pool backed POSIX `pread(2)` reader (default backend on macOS M5).
pub struct PosixPreadBackend {
    file: Arc<File>,
    queue: Arc<(Mutex<QueueState>, Condvar)>,
    completions: Arc<(Mutex<CompletionState>, Condvar)>,
    workers: Vec<JoinHandle<()>>,
    max_queue: usize,
    nocache_enabled: bool,
}

impl PosixPreadBackend {
    pub fn open<P: AsRef<Path>>(
        path: P,
        worker_count: usize,
        queue_depth: usize,
        nocache: bool,
    ) -> Result<Self, IoError> {
        let file = File::open(path)?;
        let nocache_enabled = apply_nocache(&file, nocache);
        let file = Arc::new(file);
        let worker_count = worker_count.max(1);
        let max_queue = queue_depth.max(worker_count);

        let queue = Arc::new((
            Mutex::new(QueueState {
                staged: VecDeque::with_capacity(max_queue),
                jobs: VecDeque::with_capacity(max_queue),
                inflight: 0,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let completions = Arc::new((
            Mutex::new(CompletionState {
                done: VecDeque::with_capacity(max_queue),
            }),
            Condvar::new(),
        ));

        let mut workers = Vec::with_capacity(worker_count);
        for idx in 0..worker_count {
            let f = Arc::clone(&file);
            let q = Arc::clone(&queue);
            let c = Arc::clone(&completions);
            let handle = thread::Builder::new()
                .name(format!("emoe-pread-{idx}"))
                .spawn(move || worker_loop(f, q, c))
                .map_err(IoError::Os)?;
            workers.push(handle);
        }

        Ok(Self {
            file,
            queue,
            completions,
            workers,
            max_queue,
            nocache_enabled,
        })
    }

    pub fn nocache_enabled(&self) -> bool {
        self.nocache_enabled
    }
}

impl Drop for PosixPreadBackend {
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

impl IoBackend for PosixPreadBackend {
    fn backend_name(&self) -> &'static str {
        if self.nocache_enabled {
            "posix-pread-nocache"
        } else {
            "posix-pread"
        }
    }

    fn supports_direct_io(&self) -> bool {
        self.nocache_enabled
    }

    fn queue_depth(&self) -> usize {
        self.max_queue
    }

    unsafe fn submit(&self, req: IoRequest, dst: *mut u8, cap: usize) -> Result<(), IoError> {
        if req.read_len > cap {
            return Err(IoError::InvalidArgument(format!(
                "read_len {} exceeds buffer capacity {cap}",
                req.read_len
            )));
        }
        if dst.is_null() && req.read_len > 0 {
            return Err(IoError::InvalidArgument("null destination pointer".into()));
        }

        let (lock, cv) = &*self.queue;
        let mut st = lock.lock().unwrap_or_else(|p| p.into_inner());
        if st.shutdown {
            return Err(IoError::Closed);
        }
        if st.staged.len() + st.inflight >= self.max_queue {
            return Err(IoError::QueueFull);
        }
        st.jobs.push_back(PendingJob {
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
            return Err(IoError::InvalidArgument(format!(
                "read_len {} exceeds buffer capacity {cap}",
                req.read_len
            )));
        }
        if dst.is_null() && req.read_len > 0 {
            return Err(IoError::InvalidArgument("null destination pointer".into()));
        }

        let (lock, _) = &*self.queue;
        let mut st = lock.lock().unwrap_or_else(|p| p.into_inner());
        if st.shutdown {
            return Err(IoError::Closed);
        }
        if st.staged.len() + st.inflight >= self.max_queue {
            return Err(IoError::QueueFull);
        }
        st.staged.push_back(PendingJob {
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
        let mut count = 0;
        while count < max {
            if let Some(c) = st.done.pop_front() {
                out.push(c);
                count += 1;
            } else {
                break;
            }
        }
        count
    }

    fn wait_one(&self, timeout: Duration) -> Option<IoCompletion> {
        let (lock, cv) = &*self.completions;
        let mut st = lock.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(c) = st.done.pop_front() {
            return Some(c);
        }
        let (mut st, _) = cv
            .wait_timeout_while(st, timeout, |s| s.done.is_empty())
            .unwrap_or_else(|p| p.into_inner());
        st.done.pop_front()
    }

    fn read_sync_aligned(&self, offset: u64, dst: &mut AlignedBuf) -> Result<usize, IoError> {
        pread_exact(&self.file, offset, dst.as_mut_slice())
    }
}

fn worker_loop(
    file: Arc<File>,
    queue: Arc<(Mutex<QueueState>, Condvar)>,
    completions: Arc<(Mutex<CompletionState>, Condvar)>,
) {
    loop {
        let job = {
            let (lock, cv) = &*queue;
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
        let req = job.req;
        let read_res = if req.read_len == 0 {
            Ok(0)
        } else {
            // SAFETY: submit contract guarantees [dst, dst + req.read_len) is uniquely writable
            // until the completion is drained by the caller.
            let slice = unsafe {
                std::slice::from_raw_parts_mut(job.dst as *mut u8, req.read_len.min(job.cap))
            };
            pread_exact(&file, req.slab_offset, slice).and_then(|n| {
                if let Some((expected, payload_len)) = req.verify_crc32c {
                    let check_len = payload_len.min(n);
                    let actual = crc32c(&slice[..check_len]);
                    if actual != expected {
                        return Err(IoError::ChecksumMismatch { expected, actual });
                    }
                }
                Ok(n)
            })
        };
        let elapsed_ns = start.elapsed().as_nanos() as u64;

        {
            let (qlock, _) = &*queue;
            let mut qst = qlock.lock().unwrap_or_else(|p| p.into_inner());
            qst.inflight = qst.inflight.saturating_sub(1);
        }

        let completion = match read_res {
            Ok(bytes_read) => IoCompletion {
                req_id: req.req_id,
                slot_idx: req.slot_idx,
                bytes_read,
                elapsed_ns,
                result: Ok(()),
            },
            Err(e) => IoCompletion {
                req_id: req.req_id,
                slot_idx: req.slot_idx,
                bytes_read: 0,
                elapsed_ns,
                result: Err(e),
            },
        };

        let (clock, ccv) = &*completions;
        let mut cst = clock.lock().unwrap_or_else(|p| p.into_inner());
        cst.done.push_back(completion);
        ccv.notify_one();
    }
}

#[cfg(unix)]
pub(crate) fn pread_exact(
    file: &File,
    mut offset: u64,
    mut buf: &mut [u8],
) -> Result<usize, IoError> {
    let mut total = 0usize;
    while !buf.is_empty() {
        let n = file.read_at(buf, offset)?;
        if n == 0 {
            return Err(IoError::Os(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "short pread",
            )));
        }
        total += n;
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(total)
}

#[cfg(not(unix))]
pub(crate) fn pread_exact(file: &File, offset: u64, buf: &mut [u8]) -> Result<usize, IoError> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = file.try_clone()?;
    f.seek(SeekFrom::Start(offset))?;
    f.read_exact(buf)?;
    Ok(buf.len())
}

#[cfg(target_os = "macos")]
fn apply_nocache(file: &File, enable: bool) -> bool {
    if !enable {
        return false;
    }
    // SAFETY: valid open file descriptor with integer arg for F_NOCACHE.
    let rc = unsafe { fcntl(file.as_raw_fd(), F_NOCACHE, 1) };
    rc == 0
}

#[cfg(not(target_os = "macos"))]
fn apply_nocache(_file: &File, _enable: bool) -> bool {
    false
}
