//! Adaptive 3-tier VRAM/RAM/NVMe expert cache.

pub mod policy;
pub mod stats;
pub mod tiered;
pub mod types;

pub use stats::CacheStats;
pub use tiered::{CacheError, PrefetchOutcome, SlotGuard, TieredCache};
pub use types::{CacheConfig, CachePolicyTuning, ExpertId, ExpertMeta, Tier};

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

    #[test]
    fn ram_preserves_warm_experts_against_cold_oneshot_burst() {
        let cache = make_cache(2, 2);
        let warm0 = ExpertId::new(0, 0);
        let warm1 = ExpertId::new(0, 1);
        // Hit both warm experts twice so they have freq == 2.0 (below pin_min_hits=3).
        for _ in 0..2 {
            let _g = cache.acquire(warm0).expect("warm0");
            let _g = cache.acquire(warm1).expect("warm1");
        }
        // Stream 1-hit cold experts through VRAM; they must spill into and replace cold slots,
        // never evicting multi-hit warm experts from RAM.
        for e in 2..10u32 {
            let _g = cache.acquire(ExpertId::new(0, e)).expect("cold");
        }
        assert_eq!(cache.tier_of(warm0), Some(Tier::Ram));
        assert_eq!(cache.tier_of(warm1), Some(Tier::Ram));

        // After enough decay epochs, stale warm experts become evictable so phase shifts adapt.
        for _ in 0..4 {
            cache.force_decay();
        }
        for e in 10..16u32 {
            let _g = cache.acquire(ExpertId::new(0, e)).expect("new phase");
        }
        assert_eq!(cache.tier_of(warm0), Some(Tier::Nvme));
        assert_eq!(cache.tier_of(warm1), Some(Tier::Nvme));
    }

    #[test]
    fn ram_victim_selects_lowest_freq_among_lru_tail() {
        use policy::{select_ram_victim, RamEntry, SlruSegment};
        let entries = [
            (
                ExpertId::new(0, 0),
                RamEntry {
                    size_bytes: 100,
                    last_access_tick: 1,
                    freq: 3.0,
                    segment: SlruSegment::Probationary,
                    ref_count: 0,
                    zero_copy_slot: true,
                },
            ),
            (
                ExpertId::new(0, 1),
                RamEntry {
                    size_bytes: 100,
                    last_access_tick: 2,
                    freq: 0.5,
                    segment: SlruSegment::Probationary,
                    ref_count: 0,
                    zero_copy_slot: true,
                },
            ),
            (
                ExpertId::new(0, 2),
                RamEntry {
                    size_bytes: 100,
                    last_access_tick: 3,
                    freq: 2.0,
                    segment: SlruSegment::Probationary,
                    ref_count: 0,
                    zero_copy_slot: true,
                },
            ),
            (
                ExpertId::new(0, 3),
                RamEntry {
                    size_bytes: 100,
                    last_access_tick: 4,
                    freq: 1.5,
                    segment: SlruSegment::Probationary,
                    ref_count: 0,
                    zero_copy_slot: true,
                },
            ),
            (
                ExpertId::new(0, 4),
                RamEntry {
                    size_bytes: 100,
                    last_access_tick: 5,
                    freq: 0.1,
                    segment: SlruSegment::Probationary,
                    ref_count: 0,
                    zero_copy_slot: true,
                },
            ),
        ];
        // Among the 4 LRU-tail entries (ticks 1..=4), expert 1 has the lowest frequency (0.5).
        let victim = select_ram_victim(entries.iter().map(|(id, e)| (id, e)));
        assert_eq!(victim, Some(ExpertId::new(0, 1)));
    }

    #[test]
    fn per_layer_telemetry_and_demand_vs_prefetch_accounting() {
        let cache = TieredCache::new(CacheConfig {
            vram_budget_bytes: 200,
            ram_budget_bytes: 400,
            pin_ratio: 0.0,
            pin_min_hits: 3,
            decay_interval: 1000,
            decay_factor: 0.5,
            ram_protected_ratio: 0.5,
            enable_zero_copy_ram_slots: true,
        });
        for l in 0..3u32 {
            for e in 0..6u32 {
                cache.register_expert(
                    ExpertId::new(l, e),
                    ExpertMeta {
                        size_bytes: 100,
                        file_offset: (u64::from(l) * 6 + u64::from(e)) * 4096,
                        quant_type: 4,
                    },
                );
            }
        }

        // Layer 0: 1 miss + 3 VRAM hits -> 25% miss rate.
        let _ = cache.acquire(ExpertId::new(0, 0)).unwrap();
        let _ = cache.acquire(ExpertId::new(0, 0)).unwrap();
        let _ = cache.acquire(ExpertId::new(0, 0)).unwrap();
        let _ = cache.acquire(ExpertId::new(0, 0)).unwrap();
        // Layer 1: 4 distinct misses -> 100% miss rate (worst layer).
        for e in 0..4u32 {
            let _ = cache.acquire(ExpertId::new(1, e)).unwrap();
        }
        // Prefetch one expert from Layer 2 -> counted separately as prefetch NVMe read.
        assert_eq!(
            cache.prefetch_nvme_to_ram(ExpertId::new(2, 0)),
            PrefetchOutcome::Promoted {
                from: Tier::Nvme,
                to: Tier::Ram
            }
        );
        // Acquiring that prefetched expert is a RAM hit (not a demand NVMe miss).
        let g = cache.acquire(ExpertId::new(2, 0)).unwrap();
        assert_eq!(g.source_tier(), Tier::Ram);

        let st = cache.stats();
        assert_eq!(st.bytes_read_nvme_demand, 500);
        assert_eq!(st.bytes_read_nvme_prefetch, 100);
        assert_eq!(st.bytes_read_nvme, 600);
        assert_eq!(st.nvme_prefetch_reads, 1);
        assert!((st.nvme_prefetch_byte_fraction() - (1.0 / 6.0)).abs() < 1e-6);

        assert_eq!(st.layer_hits[0], 3);
        assert_eq!(st.layer_misses[0], 1);
        assert_eq!(st.layer_hits[1], 0);
        assert_eq!(st.layer_misses[1], 4);
        assert_eq!(st.layer_hits[2], 1);
        assert_eq!(st.layer_ram_hits[2], 1);
        assert_eq!(st.layer_misses[2], 0);
        assert_eq!(st.max_layer_misses, 4);
        assert_eq!(st.worst_layer_id, Some(1));
        assert!((st.worst_layer_miss_rate - 1.0).abs() < 1e-6);
        assert_eq!(st.total_layer_count, 3);
    }

    #[test]
    fn speculative_prefetch_does_not_promote_probationary_ram_to_protected() {
        let cfg = CacheConfig {
            vram_budget_bytes: 100,
            ram_budget_bytes: 400,
            pin_ratio: 0.0,
            pin_min_hits: 10,
            decay_interval: 1000,
            decay_factor: 0.5,
            ram_protected_ratio: 0.5,
            enable_zero_copy_ram_slots: true,
        };
        let cache = TieredCache::new(cfg);
        let e0 = ExpertId::new(0, 0);
        cache.register_expert(
            e0,
            ExpertMeta {
                size_bytes: 100,
                file_offset: 0,
                quant_type: 4,
            },
        );
        assert_eq!(
            cache.prefetch_nvme_to_ram(e0),
            PrefetchOutcome::Promoted {
                from: Tier::Nvme,
                to: Tier::Ram
            }
        );
        // Repeated speculative prefetches must NOT promote probationary entry to Protected.
        assert_eq!(
            cache.prefetch_nvme_to_ram(e0),
            PrefetchOutcome::AlreadyResident(Tier::Ram)
        );
        assert_eq!(cache.stats().ram_protected_bytes, 0);
        assert_eq!(cache.stats().ram_used_bytes, 100);
        assert_eq!(cache.stats().bytes_read_nvme_prefetch, 100);
    }

    #[test]
    fn tail_stall_bias_protects_spiking_layer_from_eviction() {
        let cfg = CacheConfig {
            vram_budget_bytes: 200, // holds 2 experts
            ram_budget_bytes: 400,
            pin_ratio: 0.0,
            pin_min_hits: 10,
            decay_interval: 1000,
            decay_factor: 0.5,
            ram_protected_ratio: 0.5,
            enable_zero_copy_ram_slots: true,
        };
        let tuning = CachePolicyTuning {
            tail_stall_bias: 2.0,
            tail_stall_min_layer_requests: 2.0,
            tail_stall_sample_k: 4,
            ..CachePolicyTuning::default()
        };
        let cache = TieredCache::new_with_tuning(cfg, tuning);
        for l in 0..3u32 {
            for e in 0..8u32 {
                cache.register_expert(
                    ExpertId::new(l, e),
                    ExpertMeta {
                        size_bytes: 100,
                        file_offset: (u64::from(l) * 8 + u64::from(e)) * 4096,
                        quant_type: 4,
                    },
                );
            }
        }

        // Layer 0 (healthy): hit L0E0 repeatedly so miss rate is low (0.25).
        let _ = cache.acquire(ExpertId::new(0, 0)).unwrap();
        let _ = cache.acquire(ExpertId::new(0, 0)).unwrap();
        let _ = cache.acquire(ExpertId::new(0, 0)).unwrap();
        let _ = cache.acquire(ExpertId::new(0, 0)).unwrap();

        // Layer 1 (spiking): 4 distinct misses (100% miss rate). L1E3 ends up in VRAM older than L0E0?
        // Arrange exact order: L1E0 (miss, spiking) then L0E0 (hit, healthy) in VRAM.
        let _ = cache.acquire(ExpertId::new(1, 0)).unwrap();
        let _ = cache.acquire(ExpertId::new(1, 1)).unwrap();
        let _ = cache.acquire(ExpertId::new(1, 2)).unwrap();
        let _ = cache.acquire(ExpertId::new(1, 3)).unwrap(); // older in VRAM
        let _ = cache.acquire(ExpertId::new(0, 0)).unwrap(); // newer in VRAM (healthy layer 0)

        // Now Layer 2 requests an expert: strict LRU would evict L1E3 (spiking layer 1),
        // but soft tail-stall bias must steer eviction to healthy L0E0 instead!
        let _ = cache.acquire(ExpertId::new(2, 0)).unwrap();
        assert_eq!(cache.tier_of(ExpertId::new(1, 3)), Some(Tier::Vram));
        assert_ne!(cache.tier_of(ExpertId::new(0, 0)), Some(Tier::Vram));
        assert!(cache.stats().tail_stall_evictions_avoided >= 1);
    }

    #[test]
    fn pin_hysteresis_prevents_immediate_unpin_on_single_decay() {
        let cfg = CacheConfig {
            vram_budget_bytes: 200,
            ram_budget_bytes: 200,
            pin_ratio: 0.5,
            pin_min_hits: 3,
            decay_interval: 1000,
            decay_factor: 0.5,
            ram_protected_ratio: 0.5,
            enable_zero_copy_ram_slots: true,
        };
        let tuning = CachePolicyTuning {
            unpin_threshold: Some(1.2),
            ..CachePolicyTuning::default()
        };
        let cache = TieredCache::new_with_tuning(cfg, tuning);
        let hot = ExpertId::new(0, 0);
        cache.register_expert(
            hot,
            ExpertMeta {
                size_bytes: 100,
                file_offset: 0,
                quant_type: 4,
            },
        );
        for _ in 0..3 {
            let _ = cache.acquire(hot).unwrap();
        }
        assert!(cache.is_pinned(hot));
        // One decay: freq 3.0 -> 1.5 (below pin_min_hits=3, above unpin_threshold=1.2) -> stays pinned!
        cache.force_decay();
        assert!(cache.is_pinned(hot));
        // Second decay: freq 1.5 -> 0.75 (below unpin_threshold=1.2) -> unpins cleanly!
        cache.force_decay();
        assert!(!cache.is_pinned(hot));
    }

    #[test]
    fn protected_ram_demotion_preserves_budget_with_o1_lru() {
        let cfg = CacheConfig {
            vram_budget_bytes: 100,
            ram_budget_bytes: 400, // protected cap = 200 (2 experts)
            pin_ratio: 0.0,
            pin_min_hits: 10,
            decay_interval: 1000,
            decay_factor: 0.5,
            ram_protected_ratio: 0.5,
            enable_zero_copy_ram_slots: true,
        };
        let cache = TieredCache::new(cfg);
        for e in 0..6u32 {
            cache.register_expert(
                ExpertId::new(0, e),
                ExpertMeta {
                    size_bytes: 100,
                    file_offset: u64::from(e) * 4096,
                    quant_type: 4,
                },
            );
        }
        // Make 4 experts warm (freq == 2.0) and force them to spill through VRAM into RAM.
        for e in 0..4u32 {
            let id = ExpertId::new(0, e);
            let _ = cache.acquire(id).unwrap();
            let _ = cache.acquire(id).unwrap();
        }
        // Push one more cold expert so the 4th warm expert spills into RAM.
        let _ = cache.acquire(ExpertId::new(0, 4)).unwrap();
        let st = cache.stats();
        assert!(
            st.ram_protected_bytes <= 200,
            "protected overflowed: {}",
            st.ram_protected_bytes
        );
        assert!(st.ram_used_bytes <= 400);
    }
}
