//! Adaptive 3-tier VRAM/RAM/NVMe expert cache.

pub mod policy;
pub mod stats;
pub mod tiered;
pub mod types;

pub use stats::CacheStats;
pub use tiered::{CacheError, PrefetchOutcome, SlotGuard, TieredCache};
pub use types::{CacheConfig, ExpertId, ExpertMeta, Tier};

#[cfg(test)]
mod tests {
    use super::*;

    fn make_cache(vram_slots: u64, ram_slots: u64) -> TieredCache {
        let cfg = CacheConfig {
            vram_budget_bytes: vram_slots * 100,
            ram_budget_bytes: ram_slots * 100,
            pin_ratio: 0.5,
            pin_min_hits: 3,
            decay_interval: 100,
            decay_factor: 0.5,
            ram_protected_ratio: 0.5,
            enable_zero_copy_ram_slots: true,
        };
        let cache = TieredCache::new(cfg);
        for e in 0..20u32 {
            cache.register_expert(
                ExpertId::new(0, e),
                ExpertMeta {
                    size_bytes: 100,
                    file_offset: u64::from(e) * 4096,
                    quant_type: 4,
                },
            );
        }
        cache
    }

    #[test]
    fn hybrid_pinning_protects_hot_experts_and_decays() {
        let cache = make_cache(4, 4);
        let hot = ExpertId::new(0, 0);
        // Hit hot expert 4 times to cross pin_min_hits=3.
        for _ in 0..4 {
            let _g = cache.acquire(hot).expect("acq hot");
        }
        assert!(cache.is_pinned(hot));

        // Stream 10 cold experts through VRAM; hot expert must remain pinned in VRAM.
        for e in 1..11u32 {
            let _g = cache.acquire(ExpertId::new(0, e)).expect("acq cold");
        }
        assert_eq!(cache.tier_of(hot), Some(Tier::Vram));
        assert!(cache.is_pinned(hot));

        // Decay enough epochs that hot expert drops below pin_min_hits and unpins.
        cache.force_decay();
        cache.force_decay();
        assert!(!cache.is_pinned(hot));
        let st = cache.stats();
        assert!(st.pin_promotions >= 1);
        assert!(st.pin_evictions >= 1);
    }

    #[test]
    fn slot_guard_prevents_evicting_in_flight_experts() {
        let cache = make_cache(2, 2);
        let g0 = cache.acquire(ExpertId::new(0, 0)).expect("g0");
        let g1 = cache.acquire(ExpertId::new(0, 1)).expect("g1");
        // Both VRAM slots are refcounted; acquiring a 3rd must fail safely rather than evict.
        assert!(matches!(
            cache.acquire(ExpertId::new(0, 2)),
            Err(CacheError::InsufficientVram { .. })
        ));
        drop(g0);
        // Now slot 0 is free to evict.
        let g2 = cache.acquire(ExpertId::new(0, 2)).expect("g2");
        assert_eq!(cache.tier_of(ExpertId::new(0, 0)), Some(Tier::Ram));
        drop(g1);
        drop(g2);
    }

    #[test]
    fn ram_hit_promotion_and_accounting() {
        let cache = make_cache(2, 4);
        assert_eq!(
            cache.prefetch_nvme_to_ram(ExpertId::new(0, 5)),
            PrefetchOutcome::Promoted {
                from: Tier::Nvme,
                to: Tier::Ram
            }
        );
        let g = cache
            .acquire_with_latency(ExpertId::new(0, 5), 42.0)
            .expect("acq");
        assert_eq!(g.source_tier(), Tier::Ram);
        assert!(g.was_zero_copy());
        let st = cache.stats();
        assert_eq!(st.ram_hits, 1);
        assert_eq!(st.promotions_nvme_to_ram, 1);
        assert_eq!(st.promotions_ram_to_vram, 1);
        assert_eq!(st.zero_copy_hits, 1);
        assert!((st.avg_fetch_latency_us() - 42.0).abs() < 1e-6);
    }
}
