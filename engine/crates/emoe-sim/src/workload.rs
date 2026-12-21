//! Deterministic MoE routing trace generators: zipf-markov, phase-shift, uniform-adversarial.

use emoe_format::{SplitMix64, TransitionPrior};

use crate::config::WorkloadKind;

/// Generated routing trace: `tokens[t][layer]` holds `top_k` distinct expert IDs.
pub struct RoutingTrace {
    pub tokens: Vec<Vec<Vec<u32>>>,
    pub markov_priors: Vec<TransitionPrior>,
}

pub fn generate_trace(
    kind: WorkloadKind,
    num_tokens: usize,
    num_layers: u32,
    num_experts: u32,
    top_k: u32,
    seed: u64,
    seed_priors: &[TransitionPrior],
) -> RoutingTrace {
    let mut rng = SplitMix64::new(seed);
    let k = top_k.min(num_experts).max(1) as usize;

    // Build preferred L -> L+1 transitions (reusing .emoe priors if supplied).
    let mut next_primary: Vec<Vec<u32>> = vec![vec![0; num_experts as usize]; num_layers as usize];
    for (l, row) in next_primary.iter_mut().enumerate() {
        for (e, slot) in row.iter_mut().enumerate() {
            *slot = ((e + (l % 3) + 1) % num_experts as usize) as u32;
        }
    }
    let mut priors = Vec::new();
    if !seed_priors.is_empty() {
        for p in seed_priors {
            if (p.src_layer as usize) < num_layers as usize
                && (p.src_expert as usize) < num_experts as usize
                && p.prob() >= 0.5
            {
                next_primary[p.src_layer as usize][p.src_expert as usize] =
                    p.dst_expert % num_experts;
            }
        }
        priors.extend_from_slice(seed_priors);
    } else if matches!(kind, WorkloadKind::ZipfMarkov | WorkloadKind::PhaseShift) {
        for l in 0..num_layers.saturating_sub(1) {
            for e in 0..num_experts {
                let dst = next_primary[l as usize][e as usize];
                priors.push(TransitionPrior::from_prob(l, e, dst, 0.74));
            }
        }
    }

    let zipf_cdf = build_zipf_cdf(num_experts as usize, 1.25);
    let mut tokens = Vec::with_capacity(num_tokens);

    for t in 0..num_tokens {
        let mut layers = Vec::with_capacity(num_layers as usize);
        let phase_offset = match kind {
            WorkloadKind::PhaseShift => {
                if t >= num_tokens / 2 {
                    (num_experts / 2) as usize
                } else {
                    0
                }
            }
            _ => 0,
        };

        let mut prev_active: Vec<u32> = Vec::new();
        for l in 0..num_layers {
            let mut active = Vec::with_capacity(k);
            match kind {
                WorkloadKind::ZipfMarkov | WorkloadKind::PhaseShift => {
                    // Follow dominant L-1 -> L Markov transition with ~74% probability.
                    if l > 0 && !prev_active.is_empty() {
                        for &src in &prev_active {
                            if active.len() >= k {
                                break;
                            }
                            if rng.next_f64() < 0.74 {
                                let cand = (next_primary[(l - 1) as usize][src as usize]
                                    + phase_offset as u32)
                                    % num_experts;
                                if !active.contains(&cand) {
                                    active.push(cand);
                                }
                            }
                        }
                    }
                    // Fill remaining slots using Zipf skew (hot experts).
                    while active.len() < k {
                        let base = sample_cdf(&zipf_cdf, rng.next_f64());
                        let cand = ((base + phase_offset) % num_experts as usize) as u32;
                        if !active.contains(&cand) {
                            active.push(cand);
                        }
                    }
                }
                WorkloadKind::UniformAdversarial | WorkloadKind::Trace => {
                    while active.len() < k {
                        let cand = (rng.next_u64() % u64::from(num_experts)) as u32;
                        if !active.contains(&cand) {
                            active.push(cand);
                        }
                    }
                }
            }
            prev_active = active.clone();
            layers.push(active);
        }
        tokens.push(layers);
    }

    RoutingTrace {
        tokens,
        markov_priors: priors,
    }
}

fn build_zipf_cdf(n: usize, alpha: f64) -> Vec<f64> {
    let mut cdf = Vec::with_capacity(n);
    let mut sum = 0.0;
    for i in 1..=n {
        sum += 1.0 / (i as f64).powf(alpha);
        cdf.push(sum);
    }
    if sum > 0.0 {
        for v in &mut cdf {
            *v /= sum;
        }
    }
    cdf
}

fn sample_cdf(cdf: &[f64], u: f64) -> usize {
    for (i, &p) in cdf.iter().enumerate() {
        if u <= p {
            return i;
        }
    }
    cdf.len().saturating_sub(1)
}
