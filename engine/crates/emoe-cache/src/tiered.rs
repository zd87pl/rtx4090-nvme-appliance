//! Adaptive 3-tier VRAM / RAM / NVMe expert cache with refcounted [`SlotGuard`].

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex};

use crate::policy::{
    select_ram_victim, select_vram_victim, RamEntry, SlruSegment, VramEntry, WARM_FREQ_THRESHOLD,
};
use crate::stats::CacheStats;
use crate::types::{CacheConfig, ExpertId, ExpertMeta, Tier};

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
    registry: HashMap<ExpertId, ExpertMeta>,
    vram: HashMap<ExpertId, VramEntry>,
    ram: HashMap<ExpertId, RamEntry>,
    /// Historical decayed access frequency tracked across evictions so hot experts re-pin cleanly.
    freq_table: HashMap<ExpertId, f64>,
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

    fn apply_decay(&mut self) {
        let factor = self.cfg.decay_factor.clamp(0.01, 0.9999);
        let min_hits = self.cfg.pin_min_hits as f64;
        self.freq_table.retain(|_, v| {
            *v *= factor;
            *v >= 0.05
        });
        let mut pinned_used = 0u64;
        for entry in self.vram.values_mut() {
            entry.freq *= factor;
            if entry.pinned && entry.freq < min_hits {
                entry.pinned = false;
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
        for entry in self.ram.values_mut() {
            entry.freq *= ram_factor;
            if entry.segment == SlruSegment::Protected && entry.freq <= WARM_FREQ_THRESHOLD {
                entry.segment = SlruSegment::Probationary;
            }
            if entry.segment == SlruSegment::Protected {
                protected_used += entry.size_bytes;
            }
        }
        self.ram_protected_used = protected_used;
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
                self.vram_pinned_used += entry.size_bytes;
                self.stats.pin_promotions += 1;
            }
        }
    }

    fn demote_ram_protected_if_over(&mut self) {
        let cap = self.ram_protected_budget();
        while self.ram_protected_used > cap {
            let candidate = self
                .ram
                .iter()
                .filter(|(_, e)| e.segment == SlruSegment::Protected)
                .min_by_key(|(_, e)| e.last_access_tick)
                .map(|(&id, _)| id);
            let Some(id) = candidate else { break };
            if let Some(entry) = self.ram.get_mut(&id) {
                entry.segment = SlruSegment::Probationary;
                self.ram_protected_used = self.ram_protected_used.saturating_sub(entry.size_bytes);
            }
        }
    }

    fn make_ram_room(&mut self, needed: u64, incoming_freq: f64, reject_if_colder: bool) -> bool {
        if needed > self.cfg.ram_budget_bytes {
            return false;
        }
        let incoming_is_cold = incoming_freq <= WARM_FREQ_THRESHOLD;
        while self.ram_used + needed > self.cfg.ram_budget_bytes {
            let Some(victim_id) = select_ram_victim(self.ram.iter()) else {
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
            let Some((victim_id, was_pinned)) =
                select_vram_victim(self.vram.iter(), allow_pinned_evict)
            else {
                return false;
            };
            let victim = match self.vram.remove(&victim_id) {
                Some(v) => v,
                None => break,
            };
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
                self.ram.insert(
                    victim_id,
                    RamEntry {
                        size_bytes: victim.size_bytes,
                        last_access_tick: entry_tick,
                        freq: victim.freq,
                        segment,
                        ref_count: 0,
                        zero_copy_slot: self.cfg.enable_zero_copy_ram_slots,
                    },
                );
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
        Self {
            inner: Arc::new(Mutex::new(CacheInner {
                cfg,
                registry: HashMap::new(),
                vram: HashMap::new(),
                ram: HashMap::new(),
                freq_table: HashMap::new(),
                vram_used: 0,
                vram_pinned_used: 0,
                ram_used: 0,
                ram_protected_used: 0,
                tick: 0,
                stats: CacheStats::default(),
            })),
        }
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
        if let Some(entry) = inner.vram.get_mut(&id) {
            entry.last_access_tick = tick;
            entry.freq = freq;
            entry.ref_count += 1;
            inner.stats.vram_hits += 1;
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
        inner.stats.bytes_read_nvme += meta.size_bytes;
        inner.stats.bytes_uploaded_h2d += meta.size_bytes;
        if inner.cfg.enable_zero_copy_ram_slots {
            inner.stats.zero_copy_hits += 1;
        }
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
        if let Some(entry) = inner.ram.get_mut(&id) {
            entry.last_access_tick = tick;
            if incoming_freq > entry.freq {
                entry.freq = incoming_freq;
            }
            let promoted = if entry.segment == SlruSegment::Probationary {
                entry.segment = SlruSegment::Protected;
                let sz = entry.size_bytes;
                Some(sz)
            } else {
                None
            };
            if let Some(sz) = promoted {
                inner.ram_protected_used += sz;
                inner.demote_ram_protected_if_over();
            }
            return PrefetchOutcome::AlreadyResident(Tier::Ram);
        }
        if !inner.make_ram_room(meta.size_bytes, incoming_freq, true) {
            return PrefetchOutcome::SkippedNoSpace;
        }
        let zero_copy_slot = inner.cfg.enable_zero_copy_ram_slots;
        inner.ram.insert(
            id,
            RamEntry {
                size_bytes: meta.size_bytes,
                last_access_tick: tick,
                freq: incoming_freq,
                segment: SlruSegment::Probationary,
                ref_count: 0,
                zero_copy_slot,
            },
        );
        inner.ram_used += meta.size_bytes;
        inner.stats.promotions_nvme_to_ram += 1;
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
    }
}
