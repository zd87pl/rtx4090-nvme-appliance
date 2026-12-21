//! Adaptive 3-tier VRAM / RAM / NVMe expert cache with refcounted [`SlotGuard`].

use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::sync::{Arc, Mutex};

use crate::policy::{
    select_vram_victim, IntrusiveLru, RamEntry, SlruSegment, VramEntry, RAM_EVICT_SAMPLE_K,
    WARM_FREQ_THRESHOLD,
};
use crate::stats::CacheStats;
use crate::types::{CacheConfig, CachePolicyTuning, ExpertId, ExpertMeta, Tier};

#[derive(Debug)]
pub enum CacheError {
    UnknownExpert(ExpertId),
    InsufficientVram { required: u64, budget: u64 },
    InsufficientRam { required: u64, budget: u64 },
}

impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownExpert(id) => write!(f, "unknown expert {id}"),
            Self::InsufficientVram { required, budget } => {
                write!(
                    f,
                    "insufficient VRAM ({required}B required, {budget}B budget)"
                )
            }
            Self::InsufficientRam { required, budget } => {
                write!(
                    f,
                    "insufficient RAM ({required}B required, {budget}B budget)"
                )
            }
        }
    }
}

impl std::error::Error for CacheError {}

/// Result of a non-blocking prefetch promotion request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefetchOutcome {
    AlreadyResident(Tier),
    Promoted { from: Tier, to: Tier },
    SkippedNoSpace,
    UnknownExpert,
}

struct CacheInner {
    cfg: CacheConfig,
    tuning: CachePolicyTuning,
    registry: HashMap<ExpertId, ExpertMeta>,
    vram: HashMap<ExpertId, VramEntry>,
    /// Unpinned VRAM entries ordered by `(last_access_tick, id)` for O(log N) LRU victim pick.
    vram_unpinned_order: BTreeSet<(u64, ExpertId)>,
    ram: HashMap<ExpertId, RamEntry>,
    /// Probationary RAM entries ordered by `(last_access_tick, id)` for bounded-tail SLRU pick.
    ram_prob_order: BTreeSet<(u64, ExpertId)>,
    /// Protected RAM entries in exact O(1) intrusive LRU order (head = oldest, tail = MRU).
    ram_protected_lru: IntrusiveLru<ExpertId>,
    /// Historical decayed access frequency tracked across evictions so hot experts re-pin cleanly.
    freq_table: HashMap<ExpertId, f64>,
    /// Decayed recent per-layer request & miss counts used for soft cross-layer tail-stall bias.
    layer_recent_reqs: Vec<f64>,
    layer_recent_misses: Vec<f64>,
    vram_used: u64,
    vram_pinned_used: u64,
    ram_used: u64,
    ram_protected_used: u64,
    tick: u64,
    stats: CacheStats,
}

impl CacheInner {
    fn next_tick(&mut self) -> u64 {
        self.tick += 1;
        if self.cfg.decay_interval > 0 && self.tick % self.cfg.decay_interval == 0 {
            self.apply_decay();
        }
        self.tick
    }

    fn effective_unpin_threshold(&self) -> f64 {
        let pin_min = self.cfg.pin_min_hits as f64;
        self.tuning
            .unpin_threshold
            .map(|t| t.clamp(0.0, pin_min))
            .unwrap_or(pin_min)
    }

    fn ensure_layer_capacity(&mut self, layer: u32) {
        let idx = layer as usize;
        if idx >= 65_536 {
            return;
        }
        let needed = idx + 1;
        if self.stats.layer_hits.len() < needed {
            self.stats.layer_hits.resize(needed, 0);
            self.stats.layer_vram_hits.resize(needed, 0);
            self.stats.layer_ram_hits.resize(needed, 0);
            self.stats.layer_misses.resize(needed, 0);
        }
        if self.layer_recent_reqs.len() < needed {
            self.layer_recent_reqs.resize(needed, 0.0);
            self.layer_recent_misses.resize(needed, 0.0);
        }
    }

    fn record_layer_access(&mut self, layer: u32, source_tier: Tier) {
        self.ensure_layer_capacity(layer);
        let idx = layer as usize;
        if idx >= self.stats.layer_hits.len() {
            return;
        }
        self.layer_recent_reqs[idx] += 1.0;
        match source_tier {
            Tier::Vram => {
                self.stats.layer_hits[idx] += 1;
                self.stats.layer_vram_hits[idx] += 1;
            }
            Tier::Ram => {
                self.stats.layer_hits[idx] += 1;
                self.stats.layer_ram_hits[idx] += 1;
            }
            Tier::Nvme => {
                self.stats.layer_misses[idx] += 1;
                self.layer_recent_misses[idx] += 1.0;
            }
        }
    }

    fn apply_decay(&mut self) {
        let factor = self.cfg.decay_factor.clamp(0.01, 0.9999);
        let unpin_thresh = self.effective_unpin_threshold();
        self.freq_table.retain(|_, v| {
            *v *= factor;
            *v >= 0.05
        });
        let mut pinned_used = 0u64;
        for (&id, entry) in self.vram.iter_mut() {
            entry.freq *= factor;
            if entry.pinned && entry.freq < unpin_thresh {
                entry.pinned = false;
                self.vram_unpinned_order
                    .insert((entry.last_access_tick, id));
                self.stats.pin_evictions += 1;
            }
            if entry.pinned {
                pinned_used += entry.size_bytes;
            }
        }
        self.vram_pinned_used = pinned_used;
        // Gently decay Tier 1 RAM frequencies so multi-hit warm experts survive cold bursts
        // while phase shifts still demote stale experts.
        let ram_factor = factor.powf(0.65).clamp(factor, 0.95);
        let mut protected_used = 0u64;
        for (&id, entry) in self.ram.iter_mut() {
            entry.freq *= ram_factor;
            if entry.segment == SlruSegment::Protected && entry.freq <= WARM_FREQ_THRESHOLD {
                entry.segment = SlruSegment::Probationary;
                self.ram_protected_lru.remove(&id);
                self.ram_prob_order.insert((entry.last_access_tick, id));
            }
            if entry.segment == SlruSegment::Protected {
                protected_used += entry.size_bytes;
            }
        }
        self.ram_protected_used = protected_used;
        let win_decay = self.tuning.tail_stall_window_decay.clamp(0.05, 0.99);
        for req in &mut self.layer_recent_reqs {
            *req *= win_decay;
        }
        for miss in &mut self.layer_recent_misses {
            *miss *= win_decay;
        }
        self.stats.decay_epochs += 1;
    }

    fn bump_freq(&mut self, id: ExpertId) -> f64 {
        let f = self.freq_table.entry(id).or_insert(0.0);
        *f += 1.0;
        *f
    }

    fn pin_budget(&self) -> u64 {
        (self.cfg.vram_budget_bytes as f64 * self.cfg.pin_ratio.clamp(0.0, 0.9)) as u64
    }

    fn ram_protected_budget(&self) -> u64 {
        (self.cfg.ram_budget_bytes as f64 * self.cfg.ram_protected_ratio.clamp(0.1, 0.9)) as u64
    }

    fn maybe_pin_vram(&mut self, id: ExpertId) {
        let budget = self.pin_budget();
        let min_hits = self.cfg.pin_min_hits as f64;
        if let Some(entry) = self.vram.get_mut(&id) {
            if !entry.pinned
                && entry.freq >= min_hits
                && self.vram_pinned_used + entry.size_bytes <= budget
            {
                entry.pinned = true;
                self.vram_unpinned_order
                    .remove(&(entry.last_access_tick, id));
                self.vram_pinned_used += entry.size_bytes;
                self.stats.pin_promotions += 1;
            }
        }
    }

    /// O(K) demotion from Protected -> Probationary using the intrusive exact-LRU list.
    fn demote_ram_protected_if_over(&mut self) {
        let cap = self.ram_protected_budget();
        while self.ram_protected_used > cap {
            let Some(id) = self.ram_protected_lru.pop_lru() else {
                break;
            };
            if let Some(entry) = self.ram.get_mut(&id) {
                if entry.segment == SlruSegment::Protected {
                    entry.segment = SlruSegment::Probationary;
                    self.ram_prob_order.insert((entry.last_access_tick, id));
                    self.ram_protected_used =
                        self.ram_protected_used.saturating_sub(entry.size_bytes);
                }
            }
        }
    }

    fn remove_ram_index(&mut self, id: ExpertId, entry: &RamEntry) {
        match entry.segment {
            SlruSegment::Probationary => {
                self.ram_prob_order.remove(&(entry.last_access_tick, id));
            }
            SlruSegment::Protected => {
                self.ram_protected_lru.remove(&id);
            }
        }
    }

    fn insert_ram_index(&mut self, id: ExpertId, entry: &RamEntry) {
        match entry.segment {
            SlruSegment::Probationary => {
                self.ram_prob_order.insert((entry.last_access_tick, id));
            }
            SlruSegment::Protected => {
                self.ram_protected_lru.push_mru(id);
            }
        }
    }

    fn choose_ram_victim(&self) -> Option<ExpertId> {
        let mut best: Option<(ExpertId, u64, f64)> = None;
        let mut checked = 0usize;
        for &(tick, id) in &self.ram_prob_order {
            let Some(e) = self.ram.get(&id) else {
                continue;
            };
            if e.ref_count > 0 {
                continue;
            }
            let cand = (id, tick, e.freq);
            best = match best {
                None => Some(cand),
                Some(cur)
                    if (cand.2.total_cmp(&cur.2))
                        .then_with(|| cand.1.cmp(&cur.1))
                        .then_with(|| cand.0.cmp(&cur.0))
                        .is_lt() =>
                {
                    Some(cand)
                }
                Some(cur) => Some(cur),
            };
            checked += 1;
            if checked >= RAM_EVICT_SAMPLE_K {
                return best.map(|(id, _, _)| id);
            }
        }
        if let Some((id, _, _)) = best {
            return Some(id);
        }

        // Fall back to the oldest protected entries in O(K) order.
        let mut best_prot: Option<(ExpertId, u64, f64)> = None;
        let mut checked_prot = 0usize;
        for id in self.ram_protected_lru.iter_lru_to_mru() {
            let Some(e) = self.ram.get(&id) else {
                continue;
            };
            if e.ref_count > 0 {
                continue;
            }
            let cand = (id, e.last_access_tick, e.freq);
            best_prot = match best_prot {
                None => Some(cand),
                Some(cur)
                    if (cand.2.total_cmp(&cur.2))
                        .then_with(|| cand.1.cmp(&cur.1))
                        .then_with(|| cand.0.cmp(&cur.0))
                        .is_lt() =>
                {
                    Some(cand)
                }
                Some(cur) => Some(cur),
            };
            checked_prot += 1;
            if checked_prot >= RAM_EVICT_SAMPLE_K {
                break;
            }
        }
        best_prot.map(|(id, _, _)| id)
    }

    fn recent_layer_miss_pressure(&self) -> (f64, bool) {
        let min_reqs = self.tuning.tail_stall_min_layer_requests.max(1.0);
        let mut sum_rate = 0.0;
        let mut count = 0usize;
        for (&reqs, &misses) in self
            .layer_recent_reqs
            .iter()
            .zip(self.layer_recent_misses.iter())
        {
            if reqs >= min_reqs {
                sum_rate += (misses / reqs).clamp(0.0, 1.0);
                count += 1;
            }
        }
        if count == 0 {
            (0.0, false)
        } else {
            (sum_rate / count as f64, true)
        }
    }

    fn recent_miss_rate_of(&self, layer: u32) -> Option<f64> {
        let idx = layer as usize;
        let reqs = *self.layer_recent_reqs.get(idx)?;
        if reqs < self.tuning.tail_stall_min_layer_requests.max(1.0) {
            return None;
        }
        let misses = *self.layer_recent_misses.get(idx)?;
        Some((misses / reqs).clamp(0.0, 1.0))
    }

    /// Select a VRAM victim: O(1) amortized strict LRU when tail-stall bias is disabled,
    /// or bounded-sample soft bias protecting spiking layers when enabled.
    fn choose_vram_victim(&mut self, allow_pinned_evict: bool) -> Option<(ExpertId, bool)> {
        let bias = self.tuning.tail_stall_bias;
        if bias <= 0.0 {
            let mut min_tick: Option<u64> = None;
            let mut best: Option<(f64, ExpertId)> = None;
            for &(tick, id) in &self.vram_unpinned_order {
                if let Some(mt) = min_tick {
                    if tick > mt {
                        break;
                    }
                }
                if let Some(e) = self.vram.get(&id) {
                    if !e.pinned && e.ref_count == 0 {
                        min_tick = Some(tick);
                        let key = (e.freq, id);
                        if best.map_or(true, |b| key.0.total_cmp(&b.0).then_with(|| key.1.cmp(&b.1)).is_lt()) {
                            best = Some(key);
                        }
                    }
                }
            }
            if let Some((_, id)) = best {
                return Some((id, false));
            }
            return if allow_pinned_evict {
                select_vram_victim(self.vram.iter(), true)
            } else {
                None
            };
        }

        let sample_k = self.tuning.tail_stall_sample_k.max(1);
        let mut cands: Vec<(ExpertId, u64)> = Vec::with_capacity(sample_k);
        for &(tick, id) in &self.vram_unpinned_order {
            if let Some(e) = self.vram.get(&id) {
                if !e.pinned && e.ref_count == 0 {
                    cands.push((id, tick));
                    if cands.len() >= sample_k {
                        break;
                    }
                }
            }
        }
        if cands.is_empty() {
            return if allow_pinned_evict {
                select_vram_victim(self.vram.iter(), true)
            } else {
                None
            };
        }
        let strict_lru_id = cands[0].0;
        if cands.len() == 1 {
            return Some((strict_lru_id, false));
        }

        let (avg_miss_rate, has_active) = self.recent_layer_miss_pressure();
        if !has_active {
            return Some((strict_lru_id, false));
        }
        let min_tick = cands[0].1;
        let max_tick = cands[cands.len() - 1].1;
        let span = max_tick.saturating_sub(min_tick).max(1) as f64 * 2.0;

        let mut best: Option<(u64, u64, ExpertId)> = None;
        for &(id, tick) in &cands {
            let excess = self
                .recent_miss_rate_of(id.layer)
                .map(|r| (r - avg_miss_rate).max(0.0))
                .unwrap_or(0.0);
            let bonus = (bias * excess * span).round().max(0.0) as u64;
            let score = tick.saturating_add(bonus);
            let key = (score, tick, id);
            if best.map_or(true, |b| key < b) {
                best = Some(key);
            }
        }
        let chosen = best.map(|(_, _, id)| id).unwrap_or(strict_lru_id);
        if chosen != strict_lru_id {
            self.stats.tail_stall_evictions_avoided += 1;
        }
        Some((chosen, false))
    }

    fn make_ram_room(&mut self, needed: u64, incoming_freq: f64, reject_if_colder: bool) -> bool {
        if needed > self.cfg.ram_budget_bytes {
            return false;
        }
        let incoming_is_cold = incoming_freq <= WARM_FREQ_THRESHOLD;
        while self.ram_used + needed > self.cfg.ram_budget_bytes {
            let Some(victim_id) = self.choose_ram_victim() else {
                return false;
            };
            if reject_if_colder && incoming_is_cold {
                if let Some(victim) = self.ram.get(&victim_id) {
                    if victim.freq > WARM_FREQ_THRESHOLD {
                        return false;
                    }
                }
            }
            if let Some(victim) = self.ram.remove(&victim_id) {
                self.remove_ram_index(victim_id, &victim);
                self.ram_used = self.ram_used.saturating_sub(victim.size_bytes);
                if victim.segment == SlruSegment::Protected {
                    self.ram_protected_used =
                        self.ram_protected_used.saturating_sub(victim.size_bytes);
                }
                self.stats.evictions_ram += 1;
            }
        }
        true
    }

    fn make_vram_room(&mut self, needed: u64, allow_pinned_evict: bool) -> bool {
        if needed > self.cfg.vram_budget_bytes {
            return false;
        }
        while self.vram_used + needed > self.cfg.vram_budget_bytes {
            let Some((victim_id, was_pinned)) = self.choose_vram_victim(allow_pinned_evict) else {
                return false;
            };
            let victim = match self.vram.remove(&victim_id) {
                Some(v) => v,
                None => break,
            };
            if !was_pinned {
                self.vram_unpinned_order
                    .remove(&(victim.last_access_tick, victim_id));
            }
            self.vram_used = self.vram_used.saturating_sub(victim.size_bytes);
            if was_pinned {
                self.vram_pinned_used = self.vram_pinned_used.saturating_sub(victim.size_bytes);
                self.stats.pin_evictions += 1;
            }
            self.stats.evictions_vram += 1;

            // Spill evicted VRAM expert down into Tier 1 RAM, preserving multi-hit warm
            // experts in the protected segment and refusing to let a 1-hit cold miss evict one.
            if !self.ram.contains_key(&victim_id)
                && self.make_ram_room(victim.size_bytes, victim.freq, true)
            {
                let is_warm = victim.freq > WARM_FREQ_THRESHOLD;
                let entry_tick = if is_warm {
                    self.tick
                } else {
                    victim.last_access_tick
                };
                let segment = if is_warm && victim.size_bytes <= self.ram_protected_budget() {
                    SlruSegment::Protected
                } else {
                    SlruSegment::Probationary
                };
                let ram_entry = RamEntry {
                    size_bytes: victim.size_bytes,
                    last_access_tick: entry_tick,
                    freq: victim.freq,
                    segment,
                    ref_count: 0,
                    zero_copy_slot: self.cfg.enable_zero_copy_ram_slots,
                };
                self.insert_ram_index(victim_id, &ram_entry);
                self.ram.insert(victim_id, ram_entry);
                self.ram_used += victim.size_bytes;
                if segment == SlruSegment::Protected {
                    self.ram_protected_used += victim.size_bytes;
                    self.demote_ram_protected_if_over();
                }
            }
        }
        true
    }

    fn snapshot_stats(&self) -> CacheStats {
        let mut s = self.stats.clone();
        s.vram_used_bytes = self.vram_used;
        s.vram_pinned_bytes = self.vram_pinned_used;
        s.ram_used_bytes = self.ram_used;
        s.ram_protected_bytes = self.ram_protected_used;
        s.pinned_experts_count = self.vram.values().filter(|e| e.pinned).count();

        let mut max_misses = 0u64;
        let mut worst_layer: Option<u32> = None;
        let mut worst_rate = -1.0f64;
        let mut worst_ties_misses = 0u64;
        let mut active_layers = 0usize;
        for layer in 0..s.layer_hits.len() {
            let hits = s.layer_hits[layer];
            let misses = s.layer_misses[layer];
            let total = hits + misses;
            if total == 0 {
                continue;
            }
            active_layers += 1;
            if misses > max_misses {
                max_misses = misses;
            }
            let rate = misses as f64 / total as f64;
            if rate > worst_rate + 1e-12
                || ((rate - worst_rate).abs() <= 1e-12 && misses > worst_ties_misses)
            {
                worst_rate = rate;
                worst_ties_misses = misses;
                worst_layer = Some(layer as u32);
            }
        }
        s.max_layer_misses = max_misses;
        s.worst_layer_id = worst_layer;
        s.worst_layer_miss_rate = if worst_layer.is_some() {
            worst_rate.max(0.0)
        } else {
            0.0
        };
        s.total_layer_count = active_layers;
        s
    }
}

/// Refcounted guard keeping an acquired expert pinned against eviction until dropped.
pub struct SlotGuard {
    expert: ExpertId,
    source_tier: Tier,
    zero_copy: bool,
    inner: Arc<Mutex<CacheInner>>,
}

impl SlotGuard {
    pub fn expert(&self) -> ExpertId {
        self.expert
    }

    pub fn source_tier(&self) -> Tier {
        self.source_tier
    }

    pub fn was_zero_copy(&self) -> bool {
        self.zero_copy
    }
}

impl Drop for SlotGuard {
    fn drop(&mut self) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(entry) = inner.vram.get_mut(&self.expert) {
            entry.ref_count = entry.ref_count.saturating_sub(1);
        }
    }
}

/// Thread-safe 3-tier MoE expert cache (Tier 0 VRAM, Tier 1 RAM, Tier 2 NVMe backing).
#[derive(Clone)]
pub struct TieredCache {
    inner: Arc<Mutex<CacheInner>>,
}

impl TieredCache {
    pub fn new(cfg: CacheConfig) -> Self {
        Self::new_with_tuning(cfg, CachePolicyTuning::default())
    }

    pub fn new_with_tuning(cfg: CacheConfig, tuning: CachePolicyTuning) -> Self {
        Self {
            inner: Arc::new(Mutex::new(CacheInner {
                cfg,
                tuning,
                registry: HashMap::new(),
                vram: HashMap::new(),
                vram_unpinned_order: BTreeSet::new(),
                ram: HashMap::new(),
                ram_prob_order: BTreeSet::new(),
                ram_protected_lru: IntrusiveLru::new(),
                freq_table: HashMap::new(),
                layer_recent_reqs: Vec::new(),
                layer_recent_misses: Vec::new(),
                vram_used: 0,
                vram_pinned_used: 0,
                ram_used: 0,
                ram_protected_used: 0,
                tick: 0,
                stats: CacheStats::default(),
            })),
        }
    }

    pub fn set_tuning(&self, tuning: CachePolicyTuning) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.tuning = tuning;
    }

    pub fn tuning(&self) -> CachePolicyTuning {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .tuning
            .clone()
    }

    pub fn vram_budget_bytes(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .cfg
            .vram_budget_bytes
    }

    pub fn set_vram_budget_bytes(&self, bytes: u64) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.cfg.vram_budget_bytes = bytes;
    }

    pub fn ram_budget_bytes(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .cfg
            .ram_budget_bytes
    }

    pub fn set_ram_budget_bytes(&self, bytes: u64) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.cfg.ram_budget_bytes = bytes;
    }

    /// Register an expert slab present on Tier 2 NVMe.
    pub fn register_expert(&self, id: ExpertId, meta: ExpertMeta) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.registry.insert(id, meta);
    }

    /// Acquire an expert into Tier 0 VRAM, recording the observed fetch latency in microseconds.
    /// Returns a refcounted [`SlotGuard`] preventing eviction until dropped.
    pub fn acquire_with_latency(
        &self,
        id: ExpertId,
        fetch_latency_us: f64,
    ) -> Result<SlotGuard, CacheError> {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let meta = *inner
            .registry
            .get(&id)
            .ok_or(CacheError::UnknownExpert(id))?;
        let tick = inner.next_tick();
        let freq = inner.bump_freq(id);
        inner.stats.total_requests += 1;
        inner.stats.total_fetch_latency_us += fetch_latency_us;

        // Tier 0: VRAM hit.
        let vram_hit = if let Some(entry) = inner.vram.get_mut(&id) {
            let old_tick = entry.last_access_tick;
            let was_pinned = entry.pinned;
            entry.last_access_tick = tick;
            entry.freq = freq;
            entry.ref_count += 1;
            Some((old_tick, was_pinned))
        } else {
            None
        };
        if let Some((old_tick, was_pinned)) = vram_hit {
            if !was_pinned {
                inner.vram_unpinned_order.remove(&(old_tick, id));
                inner.vram_unpinned_order.insert((tick, id));
            }
            inner.stats.vram_hits += 1;
            inner.record_layer_access(id.layer, Tier::Vram);
            inner.maybe_pin_vram(id);
            return Ok(SlotGuard {
                expert: id,
                source_tier: Tier::Vram,
                zero_copy: false,
                inner: Arc::clone(&self.inner),
            });
        }

        // Tier 1: RAM hit -> promote to VRAM.
        if let Some(ram_entry) = inner.ram.remove(&id) {
            inner.remove_ram_index(id, &ram_entry);
            inner.ram_used = inner.ram_used.saturating_sub(ram_entry.size_bytes);
            if ram_entry.segment == SlruSegment::Protected {
                inner.ram_protected_used = inner
                    .ram_protected_used
                    .saturating_sub(ram_entry.size_bytes);
            }
            if !inner.make_vram_room(meta.size_bytes, true) {
                // Restore into RAM before returning error.
                inner.ram_used += ram_entry.size_bytes;
                if ram_entry.segment == SlruSegment::Protected {
                    inner.ram_protected_used += ram_entry.size_bytes;
                }
                inner.insert_ram_index(id, &ram_entry);
                inner.ram.insert(id, ram_entry);
                return Err(CacheError::InsufficientVram {
                    required: meta.size_bytes,
                    budget: inner.cfg.vram_budget_bytes,
                });
            }
            let zc = inner.cfg.enable_zero_copy_ram_slots && ram_entry.zero_copy_slot;
            if zc {
                inner.stats.zero_copy_hits += 1;
            }
            inner.stats.ram_hits += 1;
            inner.stats.promotions_ram_to_vram += 1;
            inner.stats.bytes_uploaded_h2d += meta.size_bytes;
            inner.record_layer_access(id.layer, Tier::Ram);
            inner.vram.insert(
                id,
                VramEntry {
                    size_bytes: meta.size_bytes,
                    last_access_tick: tick,
                    freq,
                    pinned: false,
                    ref_count: 1,
                },
            );
            inner.vram_unpinned_order.insert((tick, id));
            inner.vram_used += meta.size_bytes;
            inner.maybe_pin_vram(id);
            return Ok(SlotGuard {
                expert: id,
                source_tier: Tier::Ram,
                zero_copy: zc,
                inner: Arc::clone(&self.inner),
            });
        }

        // Tier 2: NVMe miss -> read via staging ring and promote to VRAM.
        if !inner.make_vram_room(meta.size_bytes, true) {
            return Err(CacheError::InsufficientVram {
                required: meta.size_bytes,
                budget: inner.cfg.vram_budget_bytes,
            });
        }
        inner.stats.nvme_misses += 1;
        inner.stats.promotions_nvme_to_vram += 1;
        inner.stats.bytes_read_nvme_demand += meta.size_bytes;
        inner.stats.bytes_read_nvme += meta.size_bytes;
        inner.stats.bytes_uploaded_h2d += meta.size_bytes;
        if inner.cfg.enable_zero_copy_ram_slots {
            inner.stats.zero_copy_hits += 1;
        }
        inner.record_layer_access(id.layer, Tier::Nvme);
        inner.vram.insert(
            id,
            VramEntry {
                size_bytes: meta.size_bytes,
                last_access_tick: tick,
                freq,
                pinned: false,
                ref_count: 1,
            },
        );
        inner.vram_unpinned_order.insert((tick, id));
        inner.vram_used += meta.size_bytes;
        inner.maybe_pin_vram(id);
        Ok(SlotGuard {
            expert: id,
            source_tier: Tier::Nvme,
            zero_copy: inner.cfg.enable_zero_copy_ram_slots,
            inner: Arc::clone(&self.inner),
        })
    }

    pub fn acquire(&self, id: ExpertId) -> Result<SlotGuard, CacheError> {
        self.acquire_with_latency(id, 0.0)
    }

    /// Prefetch an expert from Tier 2 NVMe into Tier 1 RAM (SLRU probationary segment).
    /// Speculative hits on already-buffered probationary RAM entries refresh recency without
    /// promoting into `Protected` unless explicitly opted in via [`CachePolicyTuning`].
    pub fn prefetch_nvme_to_ram(&self, id: ExpertId) -> PrefetchOutcome {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let Some(&meta) = inner.registry.get(&id) else {
            return PrefetchOutcome::UnknownExpert;
        };
        if inner.vram.contains_key(&id) {
            return PrefetchOutcome::AlreadyResident(Tier::Vram);
        }
        let tick = inner.tick;
        let incoming_freq = inner.freq_table.get(&id).copied().unwrap_or(0.0);
        let promote_speculative = inner.tuning.speculative_prefetch_promotes_protected;
        let ram_hit = if let Some(entry) = inner.ram.get_mut(&id) {
            let old_tick = entry.last_access_tick;
            let seg = entry.segment;
            entry.last_access_tick = tick;
            if incoming_freq > entry.freq {
                entry.freq = incoming_freq;
            }
            let promoted_size = if promote_speculative && seg == SlruSegment::Probationary {
                entry.segment = SlruSegment::Protected;
                Some(entry.size_bytes)
            } else {
                None
            };
            Some((old_tick, seg, promoted_size))
        } else {
            None
        };
        if let Some((old_tick, old_seg, promoted_size)) = ram_hit {
            if let Some(sz) = promoted_size {
                inner.ram_prob_order.remove(&(old_tick, id));
                inner.ram_protected_lru.push_mru(id);
                inner.ram_protected_used += sz;
                inner.demote_ram_protected_if_over();
            } else {
                match old_seg {
                    SlruSegment::Probationary => {
                        inner.ram_prob_order.remove(&(old_tick, id));
                        inner.ram_prob_order.insert((tick, id));
                    }
                    SlruSegment::Protected => {
                        inner.ram_protected_lru.push_mru(id);
                    }
                }
            }
            return PrefetchOutcome::AlreadyResident(Tier::Ram);
        }
        if !inner.make_ram_room(meta.size_bytes, incoming_freq, true) {
            return PrefetchOutcome::SkippedNoSpace;
        }
        let zero_copy_slot = inner.cfg.enable_zero_copy_ram_slots;
        let ram_entry = RamEntry {
            size_bytes: meta.size_bytes,
            last_access_tick: tick,
            freq: incoming_freq,
            segment: SlruSegment::Probationary,
            ref_count: 0,
            zero_copy_slot,
        };
        inner.ram_prob_order.insert((tick, id));
        inner.ram.insert(id, ram_entry);
        inner.ram_used += meta.size_bytes;
        inner.stats.promotions_nvme_to_ram += 1;
        inner.stats.nvme_prefetch_reads += 1;
        inner.stats.bytes_read_nvme_prefetch += meta.size_bytes;
        inner.stats.bytes_read_nvme += meta.size_bytes;
        PrefetchOutcome::Promoted {
            from: Tier::Nvme,
            to: Tier::Ram,
        }
    }

    /// Prefetch an expert from Tier 1 RAM into Tier 0 VRAM without disturbing pinned experts.
    pub fn prefetch_ram_to_vram(&self, id: ExpertId) -> PrefetchOutcome {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let Some(&meta) = inner.registry.get(&id) else {
            return PrefetchOutcome::UnknownExpert;
        };
        if inner.vram.contains_key(&id) {
            return PrefetchOutcome::AlreadyResident(Tier::Vram);
        }
        if !inner.ram.contains_key(&id) {
            return PrefetchOutcome::SkippedNoSpace;
        }
        if !inner.make_vram_room(meta.size_bytes, false) {
            return PrefetchOutcome::SkippedNoSpace;
        }
        if let Some(ram_entry) = inner.ram.remove(&id) {
            inner.remove_ram_index(id, &ram_entry);
            inner.ram_used = inner.ram_used.saturating_sub(ram_entry.size_bytes);
            if ram_entry.segment == SlruSegment::Protected {
                inner.ram_protected_used = inner
                    .ram_protected_used
                    .saturating_sub(ram_entry.size_bytes);
            }
        }
        let tick = inner.tick;
        let freq = inner.freq_table.get(&id).copied().unwrap_or(0.0);
        inner.vram.insert(
            id,
            VramEntry {
                size_bytes: meta.size_bytes,
                last_access_tick: tick,
                freq,
                pinned: false,
                ref_count: 0,
            },
        );
        inner.vram_unpinned_order.insert((tick, id));
        inner.vram_used += meta.size_bytes;
        inner.stats.promotions_ram_to_vram += 1;
        inner.stats.bytes_uploaded_h2d += meta.size_bytes;
        PrefetchOutcome::Promoted {
            from: Tier::Ram,
            to: Tier::Vram,
        }
    }

    /// Query the current resident tier of an expert (if registered).
    pub fn tier_of(&self, id: ExpertId) -> Option<Tier> {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if inner.vram.contains_key(&id) {
            Some(Tier::Vram)
        } else if inner.ram.contains_key(&id) {
            Some(Tier::Ram)
        } else if inner.registry.contains_key(&id) {
            Some(Tier::Nvme)
        } else {
            None
        }
    }

    pub fn is_pinned(&self, id: ExpertId) -> bool {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.vram.get(&id).is_some_and(|e| e.pinned)
    }

    /// Trigger an explicit frequency decay pass (useful in tests and phase-shift hooks).
    pub fn force_decay(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.apply_decay();
    }

    pub fn stats(&self) -> CacheStats {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .snapshot_stats()
    }

    pub fn reset_stats(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.stats = CacheStats::default();
        inner.layer_recent_reqs.fill(0.0);
        inner.layer_recent_misses.fill(0.0);
    }
}
