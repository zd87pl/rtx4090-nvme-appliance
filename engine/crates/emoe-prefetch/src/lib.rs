//! Next-layer MoE routing lookahead predictor and bounded async prefetcher.

pub mod predictor;
pub mod prefetcher;
pub mod stats;

pub use predictor::{RouterPredictor, TransitionMatrixPredictor, DEFAULT_PRUNE_EPS};
pub use prefetcher::{
    LookaheadPrefetcher, PrefetchBatch, PrefetchConfig, MAX_LOOKAHEAD_WINDOW,
};
pub use stats::PrefetchStats;

#[cfg(test)]
mod tests {
    use super::*;
    use emoe_cache::{CacheConfig, ExpertId, ExpertMeta, TieredCache};
    use emoe_format::TransitionPrior;

    #[test]
    fn predictor_achieves_high_accuracy_on_skewed_markov_trace() {
        let mut pred = TransitionMatrixPredictor::new(0.995);
        // Train deterministic-ish L0->L1 pattern (~75% dominant transition).
        for step in 0..200u32 {
            let src = step % 4;
            let dst = if step % 4 == 3 {
                (src + 2) % 4
            } else {
                (src + 1) % 4
            };
            pred.observe(0, &[src], 1, &[dst]);
        }
        let mut correct = 0u32;
        let total = 40u32;
        for step in 0..total {
            let src = step % 4;
            let dst = if step % 4 == 3 {
                (src + 2) % 4
            } else {
                (src + 1) % 4
            };
            let top = pred.predict_next(0, &[src], 1);
            if let Some((e, _)) = top.first() {
                if *e == dst {
                    correct += 1;
                }
            }
        }
        let acc = correct as f64 / total as f64;
        assert!(acc >= 0.72, "expected >= 72% accuracy, got {acc:.2}");
    }

    #[test]
    fn prefetcher_respects_bounds_and_counts_useful_and_wasted() {
        let cache = TieredCache::new(CacheConfig {
            vram_budget_bytes: 1024,
            ram_budget_bytes: 4096,
            ..CacheConfig::default()
        });
        for l in 0..2u32 {
            for e in 0..8u32 {
                cache.register_expert(
                    ExpertId::new(l, e),
                    ExpertMeta {
                        size_bytes: 128,
                        file_offset: 0,
                        quant_type: 4,
                    },
                );
            }
        }
        let mut pred = TransitionMatrixPredictor::new(0.995);
        for _ in 0..10 {
            pred.observe(0, &[0], 1, &[1]);
        }
        let mut pf = LookaheadPrefetcher::new(
            pred,
            PrefetchConfig {
                min_confidence: 0.2,
                top_n_candidates: 2,
                max_nvme_inflight: 2,
                max_h2d_inflight: 1,
                enable_h2d_prefetch: true,
                lookahead_window: 1,
                inflight_max_age_steps: 0,
            },
        );
        pf.schedule_after_layer(&cache, 0, 1, &[0]);
        pf.mark_inflight_ready(true);
        pf.observe_actual(0, &[0], 1, &[1]);
        assert_eq!(pf.stats().useful_hits, 1);
        assert!((pf.stats().accuracy() - 1.0).abs() < 1e-6);

        pf.schedule_after_layer(&cache, 0, 1, &[0]);
        pf.observe_actual(0, &[0], 1, &[6]);
        assert_eq!(pf.stats().wasted_prefetches, 1);
        assert_eq!(pf.stats().late_hits, 0);
    }

    #[test]
    fn multi_layer_lookahead_works_for_w1_w2_w3() {
        for window in [1usize, 2, 3] {
            let cache = TieredCache::new(CacheConfig {
                vram_budget_bytes: 1024,
                ram_budget_bytes: 4096,
                ..CacheConfig::default()
            });
            for l in 0..5u32 {
                for e in 0..8u32 {
                    cache.register_expert(
                        ExpertId::new(l, e),
                        ExpertMeta {
                            size_bytes: 128,
                            file_offset: 0,
                            quant_type: 4,
                        },
                    );
                }
            }
            let mut pred = TransitionMatrixPredictor::new(0.995);
            // Chain: L0E0 -> L1E1 -> L2E2 -> L3E3.
            for _ in 0..10 {
                pred.observe(0, &[0], 1, &[1]);
                pred.observe(1, &[1], 2, &[2]);
                pred.observe(2, &[2], 3, &[3]);
            }
            let mut pf = LookaheadPrefetcher::new(
                pred,
                PrefetchConfig {
                    min_confidence: 0.2,
                    top_n_candidates: 2,
                    max_nvme_inflight: 8,
                    max_h2d_inflight: 4,
                    enable_h2d_prefetch: true,
                    lookahead_window: window,
                    inflight_max_age_steps: 0,
                },
            );
            assert_eq!(pf.lookahead_window(), window);
            let batch = pf.schedule_window_after_layer(&cache, 0, &[1, 2, 3], &[0]);
            assert_eq!(batch.issued_nvme.len(), window);
            assert_eq!(batch.issued_nvme[0], ExpertId::new(1, 1));
            if window >= 2 {
                assert_eq!(batch.issued_nvme[1], ExpertId::new(2, 2));
            }
            if window == 3 {
                assert_eq!(batch.issued_nvme[2], ExpertId::new(3, 3));
            }

            // Advance through layers 1..=window and verify all prefetched experts hit usefully.
            for l in 1..=(window as u32) {
                pf.mark_expert_ready(ExpertId::new(l, l));
                pf.observe_actual(l - 1, &[l - 1], l, &[l]);
            }
            assert_eq!(pf.stats().useful_hits, window as u64);
            assert_eq!(pf.stats().wasted_prefetches, 0);
            assert_eq!(pf.inflight_count(), 0);
        }
    }

    #[test]
    fn predictor_prunes_tiny_decayed_entries_and_fixes_seed_priors_scaling() {
        // 1. Pruning prevents O(L * E^2) growth.
        let mut pred = TransitionMatrixPredictor::new(0.5);
        pred.observe(0, &[0], 1, &[1, 2, 3]);
        assert_eq!(pred.transition_entry_count(), 3);
        assert_eq!(pred.marginal_entry_count(), 3);
        for _ in 0..15 {
            pred.decay_pair(0, 1);
        }
        assert_eq!(pred.transition_entry_count(), 0);
        assert_eq!(pred.marginal_entry_count(), 0);
        assert_eq!(pred.source_total(0, 0), 0.0);

        // 2. seed_priors on fresh predictor preserves exact probability (not 1.0).
        let mut fresh = TransitionMatrixPredictor::new(0.995);
        fresh.seed_priors(&[TransitionPrior::from_prob(0, 0, 2, 0.74)]);
        let p_fresh = fresh.predict_next(0, &[0], 1);
        assert_eq!(p_fresh[0].0, 2);
        assert!(
            (p_fresh[0].1 - 0.74).abs() < 0.01,
            "expected ~0.74, got {}",
            p_fresh[0].1
        );

        // 3. seed_priors on live predictor with small count (<10.0) must NOT clobber total up to 10.0.
        let mut live = TransitionMatrixPredictor::new(0.995);
        live.observe(0, &[0], 1, &[1]);
        live.observe(0, &[0], 1, &[1]);
        let before_tot = live.source_total(0, 0);
        assert!(before_tot > 1.5 && before_tot < 2.1);
        live.seed_priors(&[TransitionPrior::from_prob(0, 0, 3, 0.10)]);
        let after_tot = live.source_total(0, 0);
        assert!(
            (after_tot - (before_tot + 1.0)).abs() < 0.02,
            "expected additive total ~{}, got {}",
            before_tot + 1.0,
            after_tot
        );
        let preds = live.predict_next(0, &[0], 2);
        assert_eq!(preds[0].0, 1, "live hot expert must remain top prediction");
        assert!(preds[0].1 > 0.60, "live probability was clobbered: {}", preds[0].1);

        // 4. L_last -> L_0 wrap decay updates dst_layer=0 marginals cleanly.
        let mut wrap = TransitionMatrixPredictor::new(0.5);
        wrap.observe(31, &[0], 0, &[4]);
        assert_eq!(wrap.marginal_entry_count(), 1);
        for _ in 0..15 {
            wrap.decay_pair(31, 0);
        }
        assert_eq!(wrap.marginal_entry_count(), 0);
    }

    #[test]
    fn expires_stale_inflight_on_skipped_and_rolled_back_layers() {
        let cache = TieredCache::new(CacheConfig {
            vram_budget_bytes: 1024,
            ram_budget_bytes: 4096,
            ..CacheConfig::default()
        });
        for l in 0..6u32 {
            for e in 0..6u32 {
                cache.register_expert(
                    ExpertId::new(l, e),
                    ExpertMeta {
                        size_bytes: 128,
                        file_offset: 0,
                        quant_type: 4,
                    },
                );
            }
        }
        let mut pred = TransitionMatrixPredictor::new(0.995);
        for _ in 0..10 {
            pred.observe(0, &[0], 1, &[1]);
            pred.observe(1, &[1], 2, &[2]);
            pred.observe(2, &[2], 3, &[3]);
        }
        let mut pf = LookaheadPrefetcher::new(
            pred,
            PrefetchConfig {
                min_confidence: 0.2,
                top_n_candidates: 2,
                max_nvme_inflight: 8,
                max_h2d_inflight: 4,
                enable_h2d_prefetch: true,
                lookahead_window: 3,
                inflight_max_age_steps: 0,
            },
        );

        // Establish baseline observation at layer 0, then prefetch layers 1, 2, 3.
        pf.observe_actual(0, &[0], 0, &[0]);
        pf.schedule_window_after_layer(&cache, 0, &[1, 2, 3], &[0]);
        assert_eq!(pf.inflight_count(), 3);

        // Skip layers 1 and 2, jumping straight to layer 3 -> layers 1 & 2 must expire.
        pf.mark_expert_ready(ExpertId::new(3, 3));
        pf.observe_actual(2, &[2], 3, &[3]);
        assert_eq!(pf.stats().expired_inflight, 2);
        assert_eq!(pf.stats().useful_hits, 1);
        assert_eq!(pf.inflight_count(), 0);

        // Rollback test: prefetch ahead for layers 4 and 5, then jump back to layer 2.
        let mut pred2 = TransitionMatrixPredictor::new(0.995);
        for _ in 0..10 {
            pred2.observe(3, &[3], 4, &[4]);
            pred2.observe(4, &[4], 5, &[5]);
        }
        let mut pf2 = LookaheadPrefetcher::new(
            pred2,
            PrefetchConfig {
                min_confidence: 0.2,
                top_n_candidates: 2,
                max_nvme_inflight: 8,
                max_h2d_inflight: 4,
                enable_h2d_prefetch: true,
                lookahead_window: 2,
                inflight_max_age_steps: 0,
            },
        );
        pf2.observe_actual(2, &[2], 3, &[3]);
        pf2.schedule_window_after_layer(&cache, 3, &[4, 5], &[3]);
        assert_eq!(pf2.inflight_count(), 2);
        pf2.observe_actual(1, &[1], 2, &[2]); // rollback 3 -> 2
        assert_eq!(pf2.stats().expired_inflight, 2);
        assert_eq!(pf2.inflight_count(), 0);
    }
}
