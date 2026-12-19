//! Double-/N-buffered pinned host staging ring (64 MiB default) with backpressure and stats.

use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::aligned::{AlignedBuf, PAGE_ALIGN};
use crate::backend::{IoBackend, IoError, IoRequest};

pub const DEFAULT_STAGING_TOTAL_BYTES: usize = 64 * 1024 * 1024;

/// Lifecycle state machine for one pinned staging buffer slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotState {
    Free,
    ReadingFromNvme,
    ReadyForH2D,
    UploadingH2D,
}

#[derive(Debug, Clone, Default)]
pub struct StagingStats {
    pub slot_count: usize,
    pub slot_bytes: usize,
    pub total_bytes: usize,
    pub pinned_slots: usize,
    pub current_in_use: usize,
    pub peak_in_use: usize,
    pub total_acquires: u64,
    pub total_releases: u64,
    pub backpressure_stalls: u64,
    pub total_wait_ns: u64,
}

struct Slot {
    buf: AlignedBuf,
    state: SlotState,
    bytes_valid: usize,
    req_id: Option<u64>,
}

struct RingInner {
    slots: Vec<Slot>,
    cursor: usize,
    in_use: usize,
    peak_in_use: usize,
    total_acquires: u64,
    total_releases: u64,
    backpressure_stalls: u64,
    total_wait_ns: u64,
    next_req_id: u64,
}

/// Thread-safe N-buffered aligned host staging ring preventing overwrites of in-flight buffers.
pub struct StagingRing {
    inner: Mutex<RingInner>,
    slot_free_cv: Condvar,
    slot_bytes: usize,
}

impl StagingRing {
    /// Create a ring with `slot_count` buffers each of `slot_bytes` (aligned to 4096 B).
    pub fn new(slot_count: usize, slot_bytes: usize, pin: bool) -> Result<Self, IoError> {
        if slot_count == 0 || slot_bytes == 0 {
            return Err(IoError::InvalidArgument(
                "staging ring requires slot_count >= 1 and slot_bytes >= 1".into(),
            ));
        }
        let aligned_slot_bytes = (slot_bytes + PAGE_ALIGN - 1) & !(PAGE_ALIGN - 1);
        let mut slots = Vec::with_capacity(slot_count);
        for _ in 0..slot_count {
            slots.push(Slot {
                buf: AlignedBuf::new_page_aligned(aligned_slot_bytes, pin)?,
                state: SlotState::Free,
                bytes_valid: 0,
                req_id: None,
            });
        }
        Ok(Self {
            inner: Mutex::new(RingInner {
                slots,
                cursor: 0,
                in_use: 0,
                peak_in_use: 0,
                total_acquires: 0,
                total_releases: 0,
                backpressure_stalls: 0,
                total_wait_ns: 0,
                next_req_id: 1,
            }),
            slot_free_cv: Condvar::new(),
            slot_bytes: aligned_slot_bytes,
        })
    }

    /// Create a default 64 MiB ring split across `slot_count` (minimum 2 for double-buffering).
    pub fn default_64mib(slot_count: usize, pin: bool) -> Result<Self, IoError> {
        let count = slot_count.max(2);
        let slot_bytes = DEFAULT_STAGING_TOTAL_BYTES / count;
        Self::new(count, slot_bytes, pin)
    }

    pub fn slot_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .slots
            .len()
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    /// Attempt to acquire a free slot without blocking; transitions `Free -> ReadingFromNvme`.
    pub fn try_acquire_for_read(&self) -> Option<(usize, u64)> {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        Self::find_and_take_free(&mut inner)
    }

    /// Acquire a free slot, waiting up to `timeout` under backpressure.
    pub fn acquire_for_read(&self, timeout: Duration) -> Result<(usize, u64), IoError> {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(pair) = Self::find_and_take_free(&mut inner) {
            return Ok(pair);
        }
        inner.backpressure_stalls += 1;
        let start = Instant::now();
        let deadline = start + timeout;
        loop {
            let now = Instant::now();
            if now >= deadline {
                inner.total_wait_ns += now.duration_since(start).as_nanos() as u64;
                return Err(IoError::BackpressureTimeout);
            }
            let (guard, _) = self
                .slot_free_cv
                .wait_timeout(inner, deadline - now)
                .unwrap_or_else(|p| p.into_inner());
            inner = guard;
            if let Some(pair) = Self::find_and_take_free(&mut inner) {
                inner.total_wait_ns += start.elapsed().as_nanos() as u64;
                return Ok(pair);
            }
        }
    }

    /// Safely submit an async NVMe read into an already-acquired `ReadingFromNvme` slot.
    pub fn submit_read(
        &self,
        backend: &dyn IoBackend,
        slot_idx: usize,
        req_id: u64,
        slab_offset: u64,
        read_len: usize,
        verify_crc32c: Option<(u32, usize)>,
    ) -> Result<(), IoError> {
        let (ptr, cap) = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            let slot = inner
                .slots
                .get_mut(slot_idx)
                .ok_or_else(|| IoError::InvalidSlotState(format!("bad slot {slot_idx}")))?;
            if slot.state != SlotState::ReadingFromNvme || slot.req_id != Some(req_id) {
                return Err(IoError::InvalidSlotState(format!(
                    "slot {slot_idx} not reserved for req {req_id}"
                )));
            }
            if read_len > slot.buf.len() {
                return Err(IoError::InvalidArgument(format!(
                    "read_len {read_len} exceeds slot_bytes {}",
                    slot.buf.len()
                )));
            }
            (slot.buf.as_mut_ptr(), slot.buf.len())
        };

        let req = IoRequest {
            req_id,
            slab_offset,
            read_len,
            slot_idx,
            verify_crc32c,
        };
        // SAFETY: slot remains locked in ReadingFromNvme until mark_read_complete/release,
        // so no other thread reads or frees `ptr` while backend owns the write.
        let res = unsafe { backend.submit(req, ptr, cap) };
        if res.is_err() {
            self.release_slot(slot_idx);
        }
        res
    }

    /// Transition `ReadingFromNvme -> ReadyForH2D`.
    pub fn mark_read_complete(&self, slot_idx: usize, bytes_valid: usize) -> Result<(), IoError> {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let slot = inner
            .slots
            .get_mut(slot_idx)
            .ok_or_else(|| IoError::InvalidSlotState(format!("bad slot {slot_idx}")))?;
        if slot.state != SlotState::ReadingFromNvme {
            return Err(IoError::InvalidSlotState(format!(
                "slot {slot_idx} expected ReadingFromNvme, got {:?}",
                slot.state
            )));
        }
        slot.state = SlotState::ReadyForH2D;
        slot.bytes_valid = bytes_valid.min(slot.buf.len());
        Ok(())
    }

    /// Transition `ReadyForH2D -> UploadingH2D` and copy out or inspect bytes safely via closure.
    pub fn begin_h2d_upload<R, F>(&self, slot_idx: usize, f: F) -> Result<R, IoError>
    where
        F: FnOnce(&[u8]) -> R,
    {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let slot = inner
            .slots
            .get_mut(slot_idx)
            .ok_or_else(|| IoError::InvalidSlotState(format!("bad slot {slot_idx}")))?;
        if slot.state != SlotState::ReadyForH2D {
            return Err(IoError::InvalidSlotState(format!(
                "slot {slot_idx} expected ReadyForH2D, got {:?}",
                slot.state
            )));
        }
        slot.state = SlotState::UploadingH2D;
        let out = f(&slot.buf.as_slice()[..slot.bytes_valid]);
        Ok(out)
    }

    /// Release a slot back to `Free` from any non-Free state (also handles failed reads).
    pub fn release_slot(&self, slot_idx: usize) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(slot) = inner.slots.get_mut(slot_idx) {
            if slot.state != SlotState::Free {
                slot.state = SlotState::Free;
                slot.bytes_valid = 0;
                slot.req_id = None;
                inner.in_use = inner.in_use.saturating_sub(1);
                inner.total_releases += 1;
                self.slot_free_cv.notify_one();
            }
        }
    }

    pub fn slot_state(&self, slot_idx: usize) -> Option<SlotState> {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.slots.get(slot_idx).map(|s| s.state)
    }

    pub fn stats(&self) -> StagingStats {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let pinned_slots = inner.slots.iter().filter(|s| s.buf.is_pinned()).count();
        StagingStats {
            slot_count: inner.slots.len(),
            slot_bytes: self.slot_bytes,
            total_bytes: inner.slots.len() * self.slot_bytes,
            pinned_slots,
            current_in_use: inner.in_use,
            peak_in_use: inner.peak_in_use,
            total_acquires: inner.total_acquires,
            total_releases: inner.total_releases,
            backpressure_stalls: inner.backpressure_stalls,
            total_wait_ns: inner.total_wait_ns,
        }
    }

    fn find_and_take_free(inner: &mut RingInner) -> Option<(usize, u64)> {
        let n = inner.slots.len();
        for offset in 0..n {
            let idx = (inner.cursor + offset) % n;
            if inner.slots[idx].state == SlotState::Free {
                let req_id = inner.next_req_id;
                inner.next_req_id += 1;
                inner.slots[idx].state = SlotState::ReadingFromNvme;
                inner.slots[idx].req_id = Some(req_id);
                inner.slots[idx].bytes_valid = 0;
                inner.cursor = (idx + 1) % n;
                inner.in_use += 1;
                if inner.in_use > inner.peak_in_use {
                    inner.peak_in_use = inner.in_use;
                }
                inner.total_acquires += 1;
                return Some((idx, req_id));
            }
        }
        None
    }
}
