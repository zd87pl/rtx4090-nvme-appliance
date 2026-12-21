//! MFlashKV-inspired 4 KiB page-aligned (`.ekv`), prefill-warmed exact-LRU KV cache tiering
//! designed to share 24 GB VRAM + 128 GB host RAM alongside MoE expert offloading.

pub mod budget;
pub mod layout;
pub mod lru;
pub mod tier;

pub use budget::{PoolBudgetSnapshot, SharedPoolBudget};
pub use layout::{
    align_up_ekv, is_ekv_aligned, KvDtype, KvError, KvPageDescriptor, KvPageId, KvPageLayout,
    KvTier, EKV_DEFAULT_TOKENS_PER_PAGE, EKV_DESCRIPTOR_BYTES, EKV_HEADER_BYTES, EKV_MAGIC,
    EKV_PAGE_SIZE, EKV_VERSION,
};
pub use lru::ExactLru;
pub use tier::{KvAccessOutcome, KvCacheStats, KvTierCache, PrefillWarmReport};

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_exact_4k_layout(num_layers: u32) -> KvPageLayout {
        // 2 * 16 tokens * 2 kv_heads * 64 head_dim * 1 byte (Q8_0/FP8) = 4096 bytes exact!
        KvPageLayout::new_exact_4k(num_layers, 2, 64, EKV_DEFAULT_TOKENS_PER_PAGE, KvDtype::Fp8E4M3)
            .expect("exact 4 KiB layout")
    }

    #[test]
    fn ekv_4kib_alignment_and_header_descriptor_roundtrip() {
        let layout = sample_exact_4k_layout(4);
        assert_eq!(layout.page_bytes, 4096);
        assert_eq!(layout.payload_bytes, 4096);
        assert_eq!(layout.read_amplification_bytes(), 0);

        // Non-4KiB payload must be rejected by new_exact_4k.
        assert!(matches!(
            KvPageLayout::new_exact_4k(4, 3, 64, 16, KvDtype::Fp8E4M3),
            Err(KvError::AlignmentError(_))
        ));
        // While standard new() rounds up to 4 KiB safely.
        let rounded = KvPageLayout::new(4, 3, 64, 16, KvDtype::Fp8E4M3).expect("rounded");
        assert!(is_ekv_aligned(rounded.page_bytes));
        assert_eq!(rounded.page_bytes, 8192);
        assert_eq!(rounded.payload_bytes, 6144);
        assert_eq!(rounded.read_amplification_bytes(), 2048);

        // Header encode/decode roundtrip + corruption check.
        let hdr = layout.encode_header(32 * 4096).expect("encode header");
        let (decoded, tbl_bytes) = KvPageLayout::decode_header(&hdr).expect("decode header");
        assert_eq!(decoded, layout);
        assert_eq!(tbl_bytes, 32 * 4096);

        let mut bad_hdr = hdr;
        bad_hdr[40] = 1; // break page_bytes 4 KiB alignment
        assert!(matches!(
            KvPageLayout::decode_header(&bad_hdr),
            Err(KvError::AlignmentError(_))
        ));

        // Descriptor encode/decode + unaligned rejection.
        let id = KvPageId::new(42, 3, 8191);
        let desc = KvPageDescriptor::new(id, 4096 * 10, 4096).expect("desc");
        let enc = desc.encode();
        assert_eq!(KvPageDescriptor::decode(&enc).expect("decode"), desc);
        assert!(matches!(
            KvPageDescriptor::new(id, 4097, 4096),
            Err(KvError::AlignmentError(_))
        ));
        assert!(matches!(
            KvPageDescriptor::new(id, 4096, 2048),
            Err(KvError::AlignmentError(_))
        ));
        assert!(matches!(
            KvPageDescriptor::new(id, 4096, 0),
            Err(KvError::AlignmentError(_))
        ));
    }

    #[test]
    fn long_context_128k_virtual_page_addressing() {
        let layout = sample_exact_4k_layout(2);
        let total_tokens = 131_072u64; // 128K tokens
        assert_eq!(layout.pages_for_tokens(total_tokens), 8192);
        assert_eq!(layout.total_bytes_for_tokens(total_tokens), 8192 * 2 * 4096);

        let cache = KvTierCache::new(layout, 4 * 4096, 16 * 4096);
        let registered = cache
            .register_session_tokens(7, total_tokens, EKV_HEADER_BYTES as u64)
            .expect("register 128K session");
        assert_eq!(registered, 16_384);

        let tail_page = KvPageId::from_token_offset(7, 1, 131_071, EKV_DEFAULT_TOKENS_PER_PAGE);
        assert_eq!(tail_page.page_idx, 8191);
        assert_eq!(tail_page.first_token(EKV_DEFAULT_TOKENS_PER_PAGE), 131_056);

        let out = cache.touch_page(tail_page).expect("touch tail page");
        assert_eq!(out.source_tier, KvTier::Nvme);
        assert_eq!(cache.tier_of(tail_page), Some(KvTier::Vram));
        assert_eq!(cache.stats().sub_page_amplification_bytes, 0);
        assert_eq!(cache.evict_session(7), 16_384);
        assert_eq!(cache.stats().sessions_evicted, 1);
    }

    #[test]
    fn exact_lru_eviction_order_and_spill_to_ram() {
        let layout = sample_exact_4k_layout(1);
        let cache = KvTierCache::new(layout, 3 * 4096, 2 * 4096);
        cache.register_session_tokens(1, 16 * 8, 4096).expect("reg");

        let p = |i| KvPageId::new(1, 0, i);
        cache.touch_page(p(0)).unwrap();
        cache.touch_page(p(1)).unwrap();
        cache.touch_page(p(2)).unwrap();
        // Touch p(0) -> exact order LRU->MRU is [p(1), p(2), p(0)].
        cache.touch_page(p(0)).unwrap();
        assert_eq!(cache.vram_order_lru_to_mru(), vec![p(1), p(2), p(0)]);

        // Insert p(3) -> evicts p(1) to RAM.
        let o3 = cache.touch_page(p(3)).unwrap();
        assert_eq!(o3.evicted_from_vram, Some(p(1)));
        assert_eq!(o3.evicted_from_ram, None);
        assert_eq!(cache.tier_of(p(1)), Some(KvTier::Ram));

        // Insert p(4) -> evicts p(2) to RAM.
        let o4 = cache.touch_page(p(4)).unwrap();
        assert_eq!(o4.evicted_from_vram, Some(p(2)));
        assert_eq!(cache.tier_of(p(2)), Some(KvTier::Ram));

        // Insert p(5) -> evicts p(0) to RAM, spilling oldest RAM page p(1) back to NVMe!
        let o5 = cache.touch_page(p(5)).unwrap();
        assert_eq!(o5.evicted_from_vram, Some(p(0)));
        assert_eq!(o5.evicted_from_ram, Some(p(1)));
        assert_eq!(cache.tier_of(p(1)), Some(KvTier::Nvme));
        assert_eq!(cache.tier_of(p(2)), Some(KvTier::Ram));
        assert_eq!(cache.tier_of(p(0)), Some(KvTier::Ram));
        assert_eq!(cache.vram_order_lru_to_mru(), vec![p(3), p(4), p(5)]);
    }

    #[test]
    fn prefill_warm_enables_zero_miss_multiturn_reuse_and_tracks_worst_layer() {
        let layout = sample_exact_4k_layout(3);
        let cache = KvTierCache::new(layout, 8 * 4096, 16 * 4096);
        cache.register_session_tokens(9, 16 * 8, 4096).expect("reg");

        let prefix = vec![
            KvPageId::new(9, 0, 0),
            KvPageId::new(9, 0, 1),
            KvPageId::new(9, 1, 0),
            KvPageId::new(9, 1, 1),
        ];
        let warm = cache.prefill_warm(&prefix, true);
        assert_eq!(warm.warmed_nvme_to_vram, 4);
        assert_eq!(warm.bytes_read_nvme, 4 * 4096);

        // Turn 2 reuses the warmed prefix with zero NVMe misses!
        for &pg in &prefix {
            let out = cache.touch_page(pg).expect("hit");
            assert_eq!(out.source_tier, KvTier::Vram);
            assert!(out.was_prefill_warmed);
        }
        // Layer 2 suffers 3 cold misses -> must be reported as worst layer.
        for i in 0..3u32 {
            let out = cache.touch_page(KvPageId::new(9, 2, i)).expect("miss");
            assert_eq!(out.source_tier, KvTier::Nvme);
        }

        let st = cache.stats();
        assert_eq!(st.prefill_warm_hits, 4);
        assert_eq!(st.vram_hits, 4);
        assert_eq!(st.nvme_misses, 3);
        assert_eq!(st.bytes_read_nvme_prefill, 4 * 4096);
        assert_eq!(st.bytes_read_nvme_demand, 3 * 4096);
        assert_eq!(
            st.bytes_read_nvme_prefill + st.bytes_read_nvme_demand,
            st.bytes_read_nvme
        );
        assert!((st.nvme_prefill_byte_fraction() - (4.0 / 7.0)).abs() < 1e-6);
        assert!((st.ram_hit_rate() - 0.0).abs() < 1e-6);
        assert_eq!(st.evictions_total(), st.evictions_vram + st.evictions_ram);
        assert_eq!(st.max_layer_misses, 3);
        assert_eq!(st.worst_layer_id, Some(2));
        assert!((st.worst_layer_miss_rate - 1.0).abs() < 1e-6);
        assert_eq!(st.sub_page_amplification_bytes, 0);
    }

    #[test]
    fn shared_pool_budget_coordinates_moe_floor_and_kv_resize() {
        let pool = SharedPoolBudget::new(
            10 * 4096,
            20 * 4096,
            6 * 4096,
            4096,
            10 * 4096,
            2 * 4096,
            2 * 4096,
            4 * 4096,
        )
        .expect("pool");
        let layout = sample_exact_4k_layout(1);
        let cache = KvTierCache::new(layout, 2 * 4096, 4 * 4096);
        cache.register_session_tokens(1, 16 * 8, 4096).unwrap();

        // Try to claim all VRAM for KV -> capped at total - min_moe = 4 pages.
        let expanded = pool.request_kv_budget(10 * 4096, 20 * 4096);
        assert_eq!(expanded.kv_vram_bytes, 4 * 4096);
        assert_eq!(expanded.moe_vram_bytes, 6 * 4096);
        assert_eq!(expanded.kv_ram_bytes, 10 * 4096);
        assert_eq!(expanded.moe_ram_bytes, 10 * 4096);
        cache.sync_with_shared_budget(&pool);

        for i in 0..4u32 {
            cache.touch_page(KvPageId::new(1, 0, i)).unwrap();
        }
        assert_eq!(cache.stats().resident_vram_pages, 4);

        // Shrink KV back down to its floor (1 page VRAM) -> spills 3 pages to RAM cleanly.
        let shrunk = pool.release_kv_bytes(4 * 4096, 0);
        assert_eq!(shrunk.kv_vram_bytes, 4096);
        assert_eq!(shrunk.moe_vram_bytes, 9 * 4096);
        cache.sync_with_shared_budget(&pool);
        assert_eq!(cache.stats().resident_vram_pages, 1);
        assert_eq!(cache.stats().resident_ram_pages, 3);
    }
}
