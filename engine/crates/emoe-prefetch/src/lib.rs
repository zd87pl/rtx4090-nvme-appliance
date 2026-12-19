//! Next-layer MoE routing lookahead predictor and bounded async prefetcher.

pub mod predictor;
pub mod prefetcher;
pub mod stats;

pub use predictor::{RouterPredictor, TransitionMatrixPredictor};
pub use prefetcher::{LookaheadPrefetcher, PrefetchConfig};
pub use stats::PrefetchStats;

#[cfg(test)]
mod tests {
    use super::*;
    use emoe_cache::{CacheConfig, ExpertId, ExpertMeta, TieredCache};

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
}
