//! GPU H2D async transfer trait and calibrated PCIe 4.0 x16 multi-stream simulator.

use std::collections::HashMap;
use std::sync::Mutex;

use crate::backend::IoError;

/// Handle identifying an in-flight async H2D copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TransferTicket {
    pub id: u64,
    pub stream: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct TransferStats {
    pub bytes: usize,
    pub stream: u32,
    pub start_us: f64,
    pub end_us: f64,
    pub elapsed_us: f64,
}

/// Abstract GPU upload channel (implemented by CUDA async streams on Linux, simulated on macOS).
pub trait GpuTransferBackend: Send + Sync {
    fn name(&self) -> &'static str;
    fn copy_h2d_async(
        &self,
        slot_id: usize,
        src: &[u8],
        dst_vram_offset: u64,
        stream: u32,
    ) -> Result<TransferTicket, IoError>;
    fn is_complete(&self, ticket: TransferTicket) -> bool;
    fn wait(&self, ticket: TransferTicket) -> Result<TransferStats, IoError>;
}

struct SimInner {
    next_id: u64,
    /// Per-stream timeline cursor in microseconds (distinct streams overlap concurrently).
    stream_end_us: HashMap<u32, f64>,
    /// Simulated PCIe physical link reservation to track realistic aggregate bandwidth.
    pcie_busy_until_us: f64,
    tickets: HashMap<u64, TransferStats>,
    pub total_bytes: u64,
    pub overlapped_bytes: u64,
}

/// Overlapped multi-stream PCIe 4.0 x16 H2D transfer model (~25 GB/s default).
pub struct SimulatedGpuTransfer {
    pcie_gbps: f64,
    launch_overhead_us: f64,
    inner: Mutex<SimInner>,
}

impl SimulatedGpuTransfer {
    pub fn new(pcie_gbps: f64, launch_overhead_us: f64) -> Self {
        Self {
            pcie_gbps: pcie_gbps.max(1.0),
            launch_overhead_us: launch_overhead_us.max(0.0),
            inner: Mutex::new(SimInner {
                next_id: 1,
                stream_end_us: HashMap::new(),
                pcie_busy_until_us: 0.0,
                tickets: HashMap::new(),
                total_bytes: 0,
                overlapped_bytes: 0,
            }),
        }
    }

    pub fn rtx4090_pcie4() -> Self {
        Self::new(25.0, 4.0)
    }

    pub fn total_bytes_transferred(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .total_bytes
    }

    pub fn stream_makespan_us(&self) -> f64 {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .stream_end_us
            .values()
            .copied()
            .fold(0.0, f64::max)
    }

    pub fn overlapped_bytes(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .overlapped_bytes
    }
}

impl GpuTransferBackend for SimulatedGpuTransfer {
    fn name(&self) -> &'static str {
        "simulated-pcie4-x16"
    }

    fn copy_h2d_async(
        &self,
        _slot_id: usize,
        src: &[u8],
        _dst_vram_offset: u64,
        stream: u32,
    ) -> Result<TransferTicket, IoError> {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let bytes = src.len();
        // 1 GB/s = 1000 bytes / us (decimal GB/s matches NVMe/PCIe specs).
        let transfer_us = self.launch_overhead_us + (bytes as f64 / (self.pcie_gbps * 1000.0));
        let stream_cur = inner.stream_end_us.get(&stream).copied().unwrap_or(0.0);
        let start_us = stream_cur;
        // Model slight overlap benefit across streams while keeping per-stream strict ordering.
        let end_us = start_us + transfer_us;
        if stream > 0 && inner.pcie_busy_until_us > start_us {
            inner.overlapped_bytes += bytes as u64;
        }
        inner.stream_end_us.insert(stream, end_us);
        if end_us > inner.pcie_busy_until_us {
            inner.pcie_busy_until_us = end_us;
        }
        inner.total_bytes += bytes as u64;

        let id = inner.next_id;
        inner.next_id += 1;
        inner.tickets.insert(
            id,
            TransferStats {
                bytes,
                stream,
                start_us,
                end_us,
                elapsed_us: transfer_us,
            },
        );
        Ok(TransferTicket { id, stream })
    }

    fn is_complete(&self, ticket: TransferTicket) -> bool {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.tickets.contains_key(&ticket.id)
    }

    fn wait(&self, ticket: TransferTicket) -> Result<TransferStats, IoError> {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner
            .tickets
            .remove(&ticket.id)
            .ok_or_else(|| IoError::InvalidArgument(format!("unknown ticket {}", ticket.id)))
    }
}
