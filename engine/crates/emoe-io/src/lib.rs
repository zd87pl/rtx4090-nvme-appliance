//! Async storage I/O, 4096-byte aligned pinned staging ring, and GPU H2D transfer layer.

pub mod aligned;
pub mod backend;
pub mod gpu;
pub mod linux_direct;
pub mod linux_uring;
pub mod posix;
pub mod staging;

pub use aligned::{AlignedBuf, PAGE_ALIGN};
pub use backend::{IoBackend, IoCompletion, IoError, IoRequest};
pub use gpu::{GpuTransferBackend, SimulatedGpuTransfer, TransferStats, TransferTicket};
pub use linux_direct::{o_direct_flag_for_arch, LinuxDirectIoBackend, LINUX_O_DIRECT};
pub use linux_uring::{uring_abi, LinuxIoUringBackend};
pub use posix::PosixPreadBackend;
pub use staging::{SlotState, StagingRing, StagingStats, DEFAULT_STAGING_TOTAL_BYTES};

#[cfg(test)]
mod tests {
    use super::*;
    use emoe_format::{generate_synthetic_emoe, EmoeReader, SyntheticModelConfig};
    use std::mem::{offset_of, size_of};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;
    use std::thread;
    use std::time::Duration;

    fn tmp_path(name: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("emoe-io-test-{}-{id}-{name}", std::process::id()))
    }

    #[test]
    fn aligned_buf_alignment_and_zero_len() {
        let zero = AlignedBuf::new_page_aligned(0, false).expect("zero buf");
        assert!(zero.is_empty());
        assert!(zero.is_aligned());

        let mut buf = AlignedBuf::new_page_aligned(16 * 1024, true).expect("aligned buf");
        assert_eq!(buf.len(), 16 * 1024);
        assert!(buf.is_aligned());
        assert_eq!((buf.as_ptr() as usize) % PAGE_ALIGN, 0);
        buf.as_mut_slice()[0] = 0xAB;
        assert_eq!(buf.as_slice()[0], 0xAB);
    }

    #[test]
    fn linux_uring_and_odirect_abi_layouts() {
        use uring_abi::*;
        assert_eq!(size_of::<IoSqringOffsets>(), 40);
        assert_eq!(size_of::<IoCqringOffsets>(), 40);
        assert_eq!(size_of::<IoUringParams>(), 120);
        assert_eq!(size_of::<IoUringSqe>(), 64);
        assert_eq!(size_of::<IoUringCqe>(), 16);

        assert_eq!(offset_of!(IoUringSqe, off), 8);
        assert_eq!(offset_of!(IoUringSqe, addr), 16);
        assert_eq!(offset_of!(IoUringSqe, len), 24);
        assert_eq!(offset_of!(IoUringSqe, user_data), 32);
        assert_eq!(offset_of!(IoUringCqe, user_data), 0);
        assert_eq!(offset_of!(IoUringCqe, res), 8);
        assert_eq!(offset_of!(IoUringCqe, flags), 12);
        assert_eq!(offset_of!(IoUringParams, sq_off), 40);
        assert_eq!(offset_of!(IoUringParams, cq_off), 80);

        assert_eq!(o_direct_flag_for_arch("x86_64"), 0x4000);
        assert_eq!(o_direct_flag_for_arch("aarch64"), 0x10000);
    }

    #[test]
    fn posix_pread_and_staging_ring_roundtrip_and_stress() {
        let p = tmp_path("io-roundtrip.emoe");
        let cfg = SyntheticModelConfig {
            num_layers: 4,
            num_experts_per_layer: 4,
            slab_bytes_override: Some(8192),
            ..SyntheticModelConfig::default()
        };
        generate_synthetic_emoe(&p, &cfg).expect("gen");
        let reader = Arc::new(EmoeReader::open(&p).expect("open"));
        let backend = Arc::new(PosixPreadBackend::open(&p, 4, 16, true).expect("backend"));
        let ring = Arc::new(StagingRing::new(4, 8192, false).expect("ring"));

        let mut handles = Vec::new();
        for t in 0..4u32 {
            let r = Arc::clone(&reader);
            let b = Arc::clone(&backend);
            let st = Arc::clone(&ring);
            handles.push(thread::spawn(move || {
                for e in 0..4u32 {
                    let slab = *r.slab(t, e).expect("slab");
                    let (slot_idx, req_id) =
                        st.acquire_for_read(Duration::from_secs(5)).expect("slot");
                    st.submit_read(
                        b.as_ref(),
                        slot_idx,
                        req_id,
                        slab.file_offset,
                        slab.padded_bytes as usize,
                        Some((slab.crc32c, slab.payload_bytes as usize)),
                    )
                    .expect("submit");
                    let mut waited = None;
                    for _ in 0..200 {
                        if let Some(c) = b.wait_one(Duration::from_millis(20)) {
                            waited = Some(c);
                            break;
                        }
                    }
                    // Note: completions may arrive for another thread's req_id; mark slot from c.slot_idx.
                    let comp = waited.expect("completion");
                    assert!(comp.result.is_ok(), "comp error: {:?}", comp.result);
                    st.mark_read_complete(comp.slot_idx, comp.bytes_read)
                        .expect("mark ready");
                    st.begin_h2d_upload(comp.slot_idx, |data| {
                        assert_eq!(data.len(), 8192);
                    })
                    .expect("upload");
                    st.release_slot(comp.slot_idx);
                }
            }));
        }
        for h in handles {
            h.join().expect("thread join");
        }
        let stats = ring.stats();
        assert_eq!(stats.current_in_use, 0);
        assert_eq!(stats.total_acquires, 16);
        assert_eq!(stats.total_releases, 16);
        assert!(stats.peak_in_use <= 4);

        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn simulated_gpu_transfer_models_pcie4_and_overlap() {
        let gpu = SimulatedGpuTransfer::rtx4090_pcie4();
        let payload = vec![0u8; 25_000_000]; // 25 MB = 1000 us at 25 GB/s + 4 us overhead
        let t0 = gpu.copy_h2d_async(0, &payload, 0, 0).expect("t0");
        let t1 = gpu.copy_h2d_async(1, &payload, 25_000_000, 1).expect("t1");
        assert!(gpu.is_complete(t0));
        let s0 = gpu.wait(t0).expect("s0");
        let s1 = gpu.wait(t1).expect("s1");
        assert!((s0.elapsed_us - 1004.0).abs() < 1.0);
        assert_eq!(s1.start_us, 0.0);
        assert_eq!(gpu.overlapped_bytes(), 25_000_000);
    }

    #[test]
    fn staging_ring_backpressure_and_zero_leaks() {
        let ring = StagingRing::new(2, 4096, false).expect("ring");
        let (s0, _) = ring.try_acquire_for_read().expect("s0");
        let (s1, _) = ring.try_acquire_for_read().expect("s1");
        assert!(ring.try_acquire_for_read().is_none());
        assert!(matches!(
            ring.acquire_for_read(Duration::from_millis(10)),
            Err(IoError::BackpressureTimeout)
        ));
        ring.release_slot(s0);
        let (s2, _) = ring.try_acquire_for_read().expect("s2");
        assert_eq!(s2, s0);
        ring.release_slot(s1);
        ring.release_slot(s2);
        let st = ring.stats();
        assert_eq!(st.current_in_use, 0);
        assert_eq!(st.backpressure_stalls, 1);
    }
}
