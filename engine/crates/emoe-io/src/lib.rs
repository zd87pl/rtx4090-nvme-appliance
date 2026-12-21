//! Async storage I/O, 4096-byte aligned pinned staging ring, and GPU H2D transfer layer.

pub mod aligned;
pub mod backend;
pub mod gpu;
pub mod linux_direct;
pub mod linux_uring;
pub mod posix;
pub mod staging;

pub use aligned::{AlignedBuf, PAGE_ALIGN};
pub use backend::{
    drain_wave_nonblocking, wait_wave_completions, IoBackend, IoCompletion, IoError, IoRequest,
};
pub use gpu::{GpuTransferBackend, SimulatedGpuTransfer, TransferStats, TransferTicket};
pub use linux_direct::{o_direct_flag_for_arch, LinuxDirectIoBackend, LINUX_O_DIRECT};
pub use linux_uring::{
    find_fixed_buffer, uring_abi, validate_buffer_registration_ranges, FixedSlotTable,
    LinuxIoUringBackend, RegisteredBuffer, UringOpenOptions,
};
pub use posix::PosixPreadBackend;
pub use staging::{
    SlotState, StagingRing, StagingStats, DEFAULT_MIN_SLOT_BYTES, DEFAULT_STAGING_TOTAL_BYTES,
};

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
        assert_eq!(size_of::<KernelTimespec>(), 16);
        assert_eq!(size_of::<IoUringGeteventsArg>(), 24);
        assert_eq!(offset_of!(IoUringGeteventsArg, ts), 16);
        assert_eq!(offset_of!(IoCqringOffsets, overflow), 16);

        assert_eq!(offset_of!(IoUringSqe, off), 8);
        assert_eq!(offset_of!(IoUringSqe, addr), 16);
        assert_eq!(offset_of!(IoUringSqe, len), 24);
        assert_eq!(offset_of!(IoUringSqe, user_data), 32);
        assert_eq!(offset_of!(IoUringCqe, user_data), 0);
        assert_eq!(offset_of!(IoUringCqe, res), 8);
        assert_eq!(offset_of!(IoUringCqe, flags), 12);
        assert_eq!(offset_of!(IoUringParams, sq_off), 40);
        assert_eq!(offset_of!(IoUringParams, cq_off), 80);

        assert_eq!(size_of::<IoVec>(), 2 * size_of::<usize>());
        assert_eq!(offset_of!(IoVec, iov_base), 0);
        assert_eq!(offset_of!(IoVec, iov_len), size_of::<usize>());

        assert_eq!(IORING_OP_READ_FIXED, 4);
        assert_eq!(IORING_OP_READ, 22);
        assert_eq!(IOSQE_FIXED_FILE, 1 << 0);
        assert_eq!(IORING_SETUP_SQPOLL, 1 << 1);
        assert_eq!(IORING_SETUP_CQSIZE, 1 << 3);
        assert_eq!(IORING_SQ_NEED_WAKEUP, 1 << 0);
        assert_eq!(IORING_ENTER_GETEVENTS, 1 << 0);
        assert_eq!(IORING_ENTER_SQ_WAKEUP, 1 << 1);
        assert_eq!(IORING_ENTER_EXT_ARG, 1 << 3);
        assert_eq!(IORING_REGISTER_BUFFERS, 0);
        assert_eq!(IORING_UNREGISTER_BUFFERS, 1);
        assert_eq!(IORING_REGISTER_FILES, 2);
        assert_eq!(IORING_UNREGISTER_FILES, 3);

        assert_eq!(o_direct_flag_for_arch("x86_64"), 0x4000);
        assert_eq!(o_direct_flag_for_arch("aarch64"), 0x10000);
    }

    #[test]
    fn fixed_slot_table_and_registered_buffer_matching() {
        let mut tbl: FixedSlotTable<u64> = FixedSlotTable::new(4);
        assert_eq!(tbl.capacity(), 4);
        assert!(tbl.is_empty());

        let u0 = tbl.insert(10).expect("u0");
        let u1 = tbl.insert(20).expect("u1");
        let u2 = tbl.insert(30).expect("u2");
        let u3 = tbl.insert(40).expect("u3");
        assert!(tbl.is_full());
        assert_eq!(tbl.insert(50), Err(50));
        assert_eq!(tbl.len(), 4);

        // Stale/invalid/zero-gen tokens rejected safely.
        assert_eq!(tbl.take(0), None);
        assert_eq!(tbl.take(FixedSlotTable::<u64>::pack_user_data(99, 1)), None);
        assert_eq!(tbl.take(FixedSlotTable::<u64>::pack_user_data(0, 999)), None);

        // Take and verify generation bump rejects old token.
        assert_eq!(tbl.take(u1), Some(20));
        assert_eq!(tbl.take(u1), None);
        let u1_reused = tbl.insert(200).expect("reuse slot");
        assert_eq!(
            FixedSlotTable::<u64>::unpack_user_data(u1_reused).0,
            FixedSlotTable::<u64>::unpack_user_data(u1).0
        );
        assert_ne!(u1_reused, u1);
        assert_eq!(tbl.take(u1), None);

        // Rollback frees the slot immediately.
        assert_eq!(tbl.rollback(u2), Some(30));
        assert_eq!(tbl.len(), 3);
        assert_eq!(tbl.take(u0), Some(10));
        assert_eq!(tbl.take(u3), Some(40));
        assert_eq!(tbl.take(u1_reused), Some(200));
        assert!(tbl.is_empty());

        // Registered buffer validation & lookup (fast path + scan + bounds/overflow).
        assert!(validate_buffer_registration_ranges(&[]).is_err());
        assert!(validate_buffer_registration_ranges(&[(0, 4096)]).is_err());
        assert!(validate_buffer_registration_ranges(&[(4096, 0)]).is_err());
        assert!(validate_buffer_registration_ranges(&[(usize::MAX - 16, 4096)]).is_err());

        let too_many: Vec<(usize, usize)> = (0..(u16::MAX as usize + 2))
            .map(|i| (0x10000 + i * 4096, 4096))
            .collect();
        assert!(validate_buffer_registration_ranges(&too_many).is_err());

        let ranges = validate_buffer_registration_ranges(&[
            (0x10_0000, 16384),
            (0x20_0000, 16384),
            (0x30_0000, 8192),
        ])
        .expect("valid ranges");
        assert_eq!(find_fixed_buffer(&ranges, 0, 0x10_0000, 16384), Some(0));
        assert_eq!(find_fixed_buffer(&ranges, 1, 0x20_1000, 4096), Some(1));
        // Wrong preferred slot still finds buffer via fallback scan.
        assert_eq!(find_fixed_buffer(&ranges, 0, 0x30_0000, 8192), Some(2));
        // Past-end, cross-buffer, and overflow rejected.
        assert_eq!(find_fixed_buffer(&ranges, 2, 0x30_1000, 8192), None);
        assert_eq!(find_fixed_buffer(&ranges, 0, 0x40_0000, 4096), None);
        assert_eq!(find_fixed_buffer(&ranges, 0, usize::MAX - 8, 4096), None);

        let opts = UringOpenOptions::default();
        assert!(opts.use_direct);
        assert!(opts.register_files);
        assert!(!opts.enable_sqpoll);
        assert_eq!(opts.sq_thread_idle_ms, 2000);

        // Verify StagingRing::slot_buffer_ranges produces valid, unique, page-aligned ranges
        // accepted by validate_buffer_registration_ranges and matched by find_fixed_buffer.
        let ring = StagingRing::new(4, 8192, false).expect("ring");
        let raw_ranges = ring.slot_buffer_ranges();
        assert_eq!(raw_ranges.len(), 4);
        let usize_ranges: Vec<(usize, usize)> = raw_ranges
            .iter()
            .map(|&(p, l)| {
                assert_eq!(p as usize % PAGE_ALIGN, 0);
                assert_eq!(l, 8192);
                (p as usize, l)
            })
            .collect();
        let reg = validate_buffer_registration_ranges(&usize_ranges).expect("validate ring ranges");
        for (i, &(base, len)) in usize_ranges.iter().enumerate() {
            assert_eq!(find_fixed_buffer(&reg, i, base, len), Some(i as u16));
        }
        #[cfg(not(target_os = "linux"))]
        {
            assert!(matches!(
                LinuxIoUringBackend::open_with_options("/nonexistent", 16, opts),
                Err(IoError::Unsupported(_))
            ));
            let stub = LinuxIoUringBackend;
            assert!(!stub.sqpoll_active());
            assert!(!stub.registered_files_active());
            assert_eq!(stub.registered_buffers_count(), 0);
            assert!(stub.sqpoll_fallback_reason().is_some());
        }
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

    #[test]
    fn split_issue_finish_and_full_queue_depth_no_double_counting() {
        let p = tmp_path("split-wave.emoe");
        let cfg = SyntheticModelConfig {
            num_layers: 2,
            num_experts_per_layer: 4,
            slab_bytes_override: Some(4096),
            ..SyntheticModelConfig::default()
        };
        generate_synthetic_emoe(&p, &cfg).expect("gen");
        let reader = EmoeReader::open(&p).expect("open");
        // Request queue_depth = 8 with 1 worker; old double-counting rejected at 4!
        let backend = PosixPreadBackend::open(&p, 1, 8, false).expect("backend");
        let mut bufs: Vec<AlignedBuf> = (0..8)
            .map(|_| AlignedBuf::new_page_aligned(4096, false).expect("buf"))
            .collect();

        for (i, buf) in bufs.iter_mut().enumerate() {
            let slab = &reader.slabs()[i % reader.slabs().len()];
            let req = IoRequest {
                req_id: i as u64 + 1,
                slab_offset: slab.file_offset,
                read_len: slab.padded_bytes as usize,
                slot_idx: i,
                verify_crc32c: Some((slab.crc32c, slab.payload_bytes as usize)),
            };
            assert!(req.is_page_aligned());
            unsafe {
                backend
                    .queue_read(req, buf.as_mut_ptr(), buf.len())
                    .expect("queue_read must accept full queue_depth=8");
            }
        }
        assert_eq!(backend.pending_count(), 8);
        let extra = IoRequest {
            req_id: 99,
            slab_offset: 0,
            read_len: 4096,
            slot_idx: 0,
            verify_crc32c: None,
        };
        assert!(matches!(
            unsafe { backend.queue_read(extra, bufs[0].as_mut_ptr(), bufs[0].len()) },
            Err(IoError::QueueFull)
        ));

        let submitted = backend.flush_submit().expect("flush_submit");
        assert_eq!(submitted, 8);
        let mut out = Vec::new();
        let got = wait_wave_completions(&backend, 8, Duration::from_secs(5), &mut out)
            .expect("wait wave");
        assert_eq!(got, 8);
        assert_eq!(out.len(), 8);
        for c in out {
            assert!(c.result.is_ok(), "unexpected error: {:?}", c.result);
            assert_eq!(c.bytes_read, 4096);
        }
        assert_eq!(backend.pending_count(), 0);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn staging_ring_releases_lock_before_upload_closure_and_guards_slot_size() {
        let ring = StagingRing::default_64mib(64, false).expect("ring");
        assert!(
            ring.slot_bytes() >= DEFAULT_MIN_SLOT_BYTES,
            "slot_bytes shrank to {}",
            ring.slot_bytes()
        );
        assert_eq!(ring.slot_count(), 16);

        let custom = StagingRing::with_min_slot_bytes(16 * 1024 * 1024, 32, 4 * 1024 * 1024, false)
            .expect("custom");
        assert_eq!(custom.slot_count(), 4);
        assert_eq!(custom.slot_bytes(), 4 * 1024 * 1024);

        let (slot_idx, _req_id) = ring.try_acquire_for_read().expect("acq");
        ring.mark_read_complete(slot_idx, 4096).expect("mark");
        // Calling ring.stats() and ring.slot_state() inside begin_h2d_upload would deadlock
        // if the mutex were still held across the DMA submission closure.
        let observed = ring
            .begin_h2d_upload(slot_idx, |data| {
                assert_eq!(data.len(), 4096);
                let st = ring.slot_state(slot_idx);
                let stats = ring.stats();
                (st, stats.current_in_use)
            })
            .expect("upload");
        assert_eq!(observed.0, Some(SlotState::UploadingH2D));
        assert_eq!(observed.1, 1);
        ring.release_slot(slot_idx);
    }

    #[test]
    fn page_alignment_assertions_reject_unaligned_direct_io() {
        let mut buf = AlignedBuf::new_page_aligned(4096, false).expect("buf");
        assert!(buf.validate_page_aligned().is_ok());

        let good = IoRequest {
            req_id: 1,
            slab_offset: 8192,
            read_len: 4096,
            slot_idx: 0,
            verify_crc32c: None,
        };
        assert!(good.is_page_aligned());
        assert!(good.validate_direct_io(buf.as_ptr()).is_ok());

        let bad_off = IoRequest {
            slab_offset: 4097,
            ..good
        };
        assert!(!bad_off.is_page_aligned());
        assert!(bad_off.validate_direct_io(buf.as_ptr()).is_err());

        let bad_len = IoRequest {
            read_len: 4095,
            ..good
        };
        assert!(!bad_len.is_page_aligned());
        assert!(bad_len.validate_direct_io(buf.as_ptr()).is_err());

        let unaligned_ptr = unsafe { buf.as_mut_ptr().add(16) };
        assert!(good.validate_direct_io(unaligned_ptr).is_err());
    }
}
