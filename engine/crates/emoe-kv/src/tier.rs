//! Prefill-warmed dynamic VRAM + host-RAM exact-LRU KV cache tiering (MFlashKV #3).

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use crate::budget::{PoolBudgetSnapshot, SharedPoolBudget};
use crate::layout::{KvError, KvPageDescriptor, KvPageId, KvPageLayout, KvTier};
use crate::lru::ExactLru;

/// Outcome of accessing one KV page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvAccessOutcome {
    pub page: KvPageId,
    pub source_tier: KvTier,
    pub was_prefill_warmed: bool,
    pub evicted_from_vram: Option<KvPageId>,
    pub evicted_from_ram: Option<KvPageId>,
}

/// Summary returned by [`KvTierCache::prefill_warm`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PrefillWarmReport {
    pub already_vram: u64,
    pub promoted_ram_to_vram: u64,
    pub warmed_nvme_to_vram: u64,
    pub warmed_nvme_to_ram: u64,
    pub skipped_unregistered: u64,
    pub bytes_read_nvme: u64,
}

/// Telemetry snapshot including per-layer worst-layer miss metrics.
#[derive(Debug, Clone, Default)]
pub struct KvCacheStats {
    pub vram_hits: u64,
    pub ram_hits: u64,
    pub nvme_misses: u64,
    pub prefill_warmed_pages: u64,
    pub prefill_warm_hits: u64,
    pub evictions_vram: u64,
    pub evictions_ram: u64,
    pub sessions_evicted: u64,
    pub bytes_read_nvme: u64,
    /// Demand-path NVMe bytes read on cache misses during `touch_page`.
    pub bytes_read_nvme_demand: u64,
    /// Prefill-warm NVMe bytes read during `prefill_warm`.
    pub bytes_read_nvme_prefill: u64,
    pub bytes_uploaded_h2d: u64,
    pub sub_page_amplification_bytes: u64,
    pub vram_used_bytes: u64,
    pub ram_used_bytes: u64,
    pub vram_budget_bytes: u64,
    pub ram_budget_bytes: u64,
    pub resident_vram_pages: usize,
    pub resident_ram_pages: usize,
    pub registered_pages: usize,
    pub layer_hits: Vec<u64>,
    pub layer_misses: Vec<u64>,
    pub max_layer_misses: u64,
    pub worst_layer_id: Option<u32>,
    pub worst_layer_miss_rate: f64,
}

impl KvCacheStats {
    pub fn total_requests(&self) -> u64 {
        self.vram_hits + self.ram_hits + self.nvme_misses
    }

    pub fn vram_hit_rate(&self) -> f64 {
        let t = self.total_requests();
        if t == 0 {
            0.0
        } else {
            self.vram_hits as f64 / t as f64
        }
    }

    pub fn ram_hit_rate(&self) -> f64 {
        let t = self.total_requests();
        if t == 0 {
            0.0
        } else {
            self.ram_hits as f64 / t as f64
        }
    }

    pub fn nvme_miss_rate(&self) -> f64 {
        let t = self.total_requests();
        if t == 0 {
            0.0
        } else {
            self.nvme_misses as f64 / t as f64
        }
    }

    pub fn evictions_total(&self) -> u64 {
        self.evictions_vram.saturating_add(self.evictions_ram)
    }

    pub fn nvme_prefill_byte_fraction(&self) -> f64 {
        if self.bytes_read_nvme == 0 {
            0.0
        } else {
            self.bytes_read_nvme_prefill as f64 / self.bytes_read_nvme as f64
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ResidentMeta {
    byte_len: u64,
    prefill_warmed: bool,
}

struct KvInner {
    layout: KvPageLayout,
    vram_budget_bytes: u64,
    ram_budget_bytes: u64,
    registry: HashMap<KvPageId, KvPageDescriptor>,
    session_pages: HashMap<u64, HashSet<KvPageId>>,
    vram: ExactLru<KvPageId, ResidentMeta>,
    ram: ExactLru<KvPageId, ResidentMeta>,
    vram_used: u64,
    ram_used: u64,
    stats: KvCacheStats,
}

impl KvInner {
    fn ensure_layer(&mut self, layer: u32) {
        let idx = layer as usize;
        if idx >= 65_536 {
            return;
        }
        let need = idx + 1;
        if self.stats.layer_hits.len() < need {
            self.stats.layer_hits.resize(need, 0);
            self.stats.layer_misses.resize(need, 0);
        }
    }

    fn record_layer(&mut self, layer: u32, hit: bool) {
        self.ensure_layer(layer);
        let idx = layer as usize;
        if idx < self.stats.layer_hits.len() {
            if hit {
                self.stats.layer_hits[idx] += 1;
            } else {
                self.stats.layer_misses[idx] += 1;
            }
        }
    }

    fn make_ram_room(&mut self, needed: u64) -> Option<KvPageId> {
        let mut last_evicted = None;
        while self.ram_used + needed > self.ram_budget_bytes {
            let (victim_id, meta) = self.ram.pop_lru()?;
            self.ram_used = self.ram_used.saturating_sub(meta.byte_len);
            self.stats.evictions_ram += 1;
            last_evicted = Some(victim_id);
        }
        last_evicted
    }

    fn make_vram_room(
        &mut self,
        needed: u64,
    ) -> Result<(Option<KvPageId>, Option<KvPageId>), KvError> {
        if needed > self.vram_budget_bytes {
            return Err(KvError::InsufficientVram {
                required: needed,
                budget: self.vram_budget_bytes,
            });
        }
        let mut last_vram_evicted = None;
        let mut last_ram_evicted = None;
        while self.vram_used + needed > self.vram_budget_bytes {
            let Some((victim_id, meta)) = self.vram.pop_lru() else {
                break;
            };
            self.vram_used = self.vram_used.saturating_sub(meta.byte_len);
            self.stats.evictions_vram += 1;
            last_vram_evicted = Some(victim_id);
            // Spill evicted VRAM page into Tier 1 host RAM if it fits.
            if meta.byte_len <= self.ram_budget_bytes && !self.ram.contains_key(&victim_id) {
                if let Some(ev) = self.make_ram_room(meta.byte_len) {
                    last_ram_evicted = Some(ev);
                }
                self.ram.insert_mru(victim_id, meta);
                self.ram_used += meta.byte_len;
            }
        }
        Ok((last_vram_evicted, last_ram_evicted))
    }

    fn snapshot(&self) -> KvCacheStats {
        let mut s = self.stats.clone();
        s.vram_used_bytes = self.vram_used;
        s.ram_used_bytes = self.ram_used;
        s.vram_budget_bytes = self.vram_budget_bytes;
        s.ram_budget_bytes = self.ram_budget_bytes;
        s.resident_vram_pages = self.vram.len();
        s.resident_ram_pages = self.ram.len();
        s.registered_pages = self.registry.len();
        let mut max_misses = 0u64;
        let mut worst_id: Option<u32> = None;
        let mut worst_rate = -1.0f64;
        let mut worst_tie_misses = 0u64;
        for l in 0..s.layer_hits.len() {
            let hits = s.layer_hits[l];
            let misses = s.layer_misses[l];
            let tot = hits + misses;
            if tot == 0 {
                continue;
            }
            if misses > max_misses {
                max_misses = misses;
            }
            let rate = misses as f64 / tot as f64;
            if rate > worst_rate + 1e-12
                || ((rate - worst_rate).abs() <= 1e-12 && misses > worst_tie_misses)
            {
                worst_rate = rate;
                worst_tie_misses = misses;
                worst_id = Some(l as u32);
            }
        }
        s.max_layer_misses = max_misses;
        s.worst_layer_id = worst_id;
        s.worst_layer_miss_rate = if worst_id.is_some() {
            worst_rate.max(0.0)
        } else {
            0.0
        };
        s
    }
}

/// Thread-safe exact-LRU 3-tier KV cache (`VRAM -> host RAM -> 4 KiB-aligned NVMe .ekv`).
#[derive(Clone)]
pub struct KvTierCache {
    inner: Arc<Mutex<KvInner>>,
}

impl KvTierCache {
    pub fn new(layout: KvPageLayout, vram_budget_bytes: u64, ram_budget_bytes: u64) -> Self {
        Self {
            inner: Arc::new(Mutex::new(KvInner {
                layout,
                vram_budget_bytes,
                ram_budget_bytes,
                registry: HashMap::new(),
                session_pages: HashMap::new(),
                vram: ExactLru::new(),
                ram: ExactLru::new(),
                vram_used: 0,
                ram_used: 0,
                stats: KvCacheStats::default(),
            })),
        }
    }

    pub fn layout(&self) -> KvPageLayout {
        self.inner.lock().unwrap_or_else(|p| p.into_inner()).layout
    }

    /// Register a 4 KiB-aligned `.ekv` page descriptor for NVMe-backed paging.
    pub fn register_page(&self, desc: KvPageDescriptor) -> Result<(), KvError> {
        desc.validate()?;
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let expected = inner.layout.page_bytes;
        if desc.byte_len != expected {
            return Err(KvError::InvalidLayout(format!(
                "descriptor byte_len {} != layout page_bytes {expected}",
                desc.byte_len
            )));
        }
        inner
            .session_pages
            .entry(desc.page_id.session_id)
            .or_default()
            .insert(desc.page_id);
        inner.registry.insert(desc.page_id, desc);
        Ok(())
    }

    /// Allocate and register all virtual `.ekv` pages for `[0, total_tokens)` across all layers
    /// of a long-context session (e.g., 100K+ tokens), starting at `base_offset`.
    pub fn register_session_tokens(
        &self,
        session_id: u64,
        total_tokens: u64,
        base_offset: u64,
    ) -> Result<u64, KvError> {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let layout = inner.layout;
        if base_offset % crate::layout::EKV_PAGE_SIZE != 0 {
            return Err(KvError::AlignmentError(format!(
                "base_offset {base_offset} not 4 KiB aligned"
            )));
        }
        let inner = &mut *inner;
        let num_pages = layout.pages_for_tokens(total_tokens);
        let mut offset = base_offset;
        let set = inner.session_pages.entry(session_id).or_default();
        let mut registered = 0u64;
        for layer in 0..layout.num_layers {
            for page_idx in 0..num_pages {
                let id = KvPageId::new(session_id, layer, page_idx);
                let desc = KvPageDescriptor::new(id, offset, layout.page_bytes)?;
                inner.registry.insert(id, desc);
                set.insert(id);
                offset = offset.saturating_add(layout.page_bytes);
                registered += 1;
            }
        }
        Ok(registered)
    }

    /// Access one KV page under exact-LRU tiering (promoting RAM/NVMe hits into VRAM).
    pub fn touch_page(&self, page: KvPageId) -> Result<KvAccessOutcome, KvError> {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let desc = *inner
            .registry
            .get(&page)
            .ok_or(KvError::UnknownPage(page))?;

        if let Some(meta) = inner.vram.touch_mut(&page) {
            let warmed = meta.prefill_warmed;
            meta.prefill_warmed = false;
            inner.stats.vram_hits += 1;
            if warmed {
                inner.stats.prefill_warm_hits += 1;
            }
            inner.record_layer(page.layer, true);
            return Ok(KvAccessOutcome {
                page,
                source_tier: KvTier::Vram,
                was_prefill_warmed: warmed,
                evicted_from_vram: None,
                evicted_from_ram: None,
            });
        }

        if let Some(ram_meta) = inner.ram.remove(&page) {
            inner.ram_used = inner.ram_used.saturating_sub(ram_meta.byte_len);
            let (ev_vram, ev_ram) = match inner.make_vram_room(desc.byte_len) {
                Ok(pair) => pair,
                Err(e) => {
                    inner.ram.insert_mru(page, ram_meta);
                    inner.ram_used += ram_meta.byte_len;
                    return Err(e);
                }
            };
            let warmed = ram_meta.prefill_warmed;
            inner.vram.insert_mru(
                page,
                ResidentMeta {
                    byte_len: desc.byte_len,
                    prefill_warmed: false,
                },
            );
            inner.vram_used += desc.byte_len;
            inner.stats.ram_hits += 1;
            if warmed {
                inner.stats.prefill_warm_hits += 1;
            }
            inner.stats.bytes_uploaded_h2d += desc.byte_len;
            inner.record_layer(page.layer, true);
            return Ok(KvAccessOutcome {
                page,
                source_tier: KvTier::Ram,
                was_prefill_warmed: warmed,
                evicted_from_vram: ev_vram,
                evicted_from_ram: ev_ram,
            });
        }

        // Tier 2 NVMe miss.
        let (ev_vram, ev_ram) = inner.make_vram_room(desc.byte_len)?;
        inner.vram.insert_mru(
            page,
            ResidentMeta {
                byte_len: desc.byte_len,
                prefill_warmed: false,
            },
        );
        inner.vram_used += desc.byte_len;
        inner.stats.nvme_misses += 1;
        inner.stats.bytes_read_nvme += desc.byte_len;
        inner.stats.bytes_read_nvme_demand += desc.byte_len;
        inner.stats.bytes_uploaded_h2d += desc.byte_len;
        inner.stats.sub_page_amplification_bytes += inner.layout.read_amplification_bytes();
        inner.record_layer(page.layer, false);
        Ok(KvAccessOutcome {
            page,
            source_tier: KvTier::Nvme,
            was_prefill_warmed: false,
            evicted_from_vram: ev_vram,
            evicted_from_ram: ev_ram,
        })
    }

    /// Prefill-warm selected pages (e.g., reused multi-turn agent prefix or sparse-attention
    /// prefill selections). When `prefer_vram` is true, pages are warmed directly into VRAM
    /// (spilling colder pages into host RAM); otherwise they warm into Tier 1 host RAM.
    pub fn prefill_warm(&self, pages: &[KvPageId], prefer_vram: bool) -> PrefillWarmReport {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let mut rep = PrefillWarmReport::default();
        for &page in pages {
            let Some(&desc) = inner.registry.get(&page) else {
                rep.skipped_unregistered += 1;
                continue;
            };
            if inner.vram.touch_mut(&page).is_some() {
                rep.already_vram += 1;
                continue;
            }
            if inner.ram.contains_key(&page) {
                if prefer_vram && desc.byte_len <= inner.vram_budget_bytes {
                    if let Some(rm) = inner.ram.remove(&page) {
                        inner.ram_used = inner.ram_used.saturating_sub(rm.byte_len);
                        if inner.make_vram_room(desc.byte_len).is_ok() {
                            inner.vram.insert_mru(
                                page,
                                ResidentMeta {
                                    byte_len: desc.byte_len,
                                    prefill_warmed: true,
                                },
                            );
                            inner.vram_used += desc.byte_len;
                            inner.stats.bytes_uploaded_h2d += desc.byte_len;
                            inner.stats.prefill_warmed_pages += 1;
                            rep.promoted_ram_to_vram += 1;
                        } else {
                            inner.ram.insert_mru(page, rm);
                            inner.ram_used += rm.byte_len;
                        }
                    }
                } else {
                    let _ = inner.ram.touch_mut(&page);
                }
                continue;
            }

            if prefer_vram && desc.byte_len <= inner.vram_budget_bytes {
                if inner.make_vram_room(desc.byte_len).is_ok() {
                    inner.vram.insert_mru(
                        page,
                        ResidentMeta {
                            byte_len: desc.byte_len,
                            prefill_warmed: true,
                        },
                    );
                    inner.vram_used += desc.byte_len;
                    inner.stats.bytes_read_nvme += desc.byte_len;
                    inner.stats.bytes_read_nvme_prefill += desc.byte_len;
                    inner.stats.bytes_uploaded_h2d += desc.byte_len;
                    inner.stats.sub_page_amplification_bytes +=
                        inner.layout.read_amplification_bytes();
                    inner.stats.prefill_warmed_pages += 1;
                    rep.warmed_nvme_to_vram += 1;
                    rep.bytes_read_nvme += desc.byte_len;
                }
            } else if desc.byte_len <= inner.ram_budget_bytes {
                let _ = inner.make_ram_room(desc.byte_len);
                inner.ram.insert_mru(
                    page,
                    ResidentMeta {
                        byte_len: desc.byte_len,
                        prefill_warmed: true,
                    },
                );
                inner.ram_used += desc.byte_len;
                inner.stats.bytes_read_nvme += desc.byte_len;
                inner.stats.bytes_read_nvme_prefill += desc.byte_len;
                inner.stats.sub_page_amplification_bytes += inner.layout.read_amplification_bytes();
                inner.stats.prefill_warmed_pages += 1;
                rep.warmed_nvme_to_ram += 1;
                rep.bytes_read_nvme += desc.byte_len;
            }
        }
        rep
    }

    /// Coordinate KV budgets with the shared MoE/KV pool budget coordinator, evicting excess
    /// exact-LRU pages cleanly if budgets shrink.
    pub fn sync_with_shared_budget(&self, pool: &SharedPoolBudget) -> PoolBudgetSnapshot {
        let snap = pool.snapshot();
        self.resize_budgets(snap.kv_vram_bytes, snap.kv_ram_bytes);
        snap
    }

    /// Dynamically adjust VRAM and RAM budgets, spilling/evicting exact-LRU tail pages immediately.
    pub fn resize_budgets(&self, new_vram_budget: u64, new_ram_budget: u64) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.vram_budget_bytes = new_vram_budget;
        inner.ram_budget_bytes = new_ram_budget;
        while inner.vram_used > inner.vram_budget_bytes {
            let Some((vid, meta)) = inner.vram.pop_lru() else {
                break;
            };
            inner.vram_used = inner.vram_used.saturating_sub(meta.byte_len);
            inner.stats.evictions_vram += 1;
            if meta.byte_len <= inner.ram_budget_bytes && !inner.ram.contains_key(&vid) {
                let _ = inner.make_ram_room(meta.byte_len);
                inner.ram.insert_mru(vid, meta);
                inner.ram_used += meta.byte_len;
            }
        }
        while inner.ram_used > inner.ram_budget_bytes {
            let Some((_, meta)) = inner.ram.pop_lru() else {
                break;
            };
            inner.ram_used = inner.ram_used.saturating_sub(meta.byte_len);
            inner.stats.evictions_ram += 1;
        }
    }

    /// Evict and unregister every page owned by `session_id` (clean multi-turn teardown).
    pub fn evict_session(&self, session_id: u64) -> u64 {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let Some(pages) = inner.session_pages.remove(&session_id) else {
            return 0;
        };
        let mut removed = 0u64;
        for id in pages {
            if let Some(m) = inner.vram.remove(&id) {
                inner.vram_used = inner.vram_used.saturating_sub(m.byte_len);
                inner.stats.evictions_vram += 1;
            }
            if let Some(m) = inner.ram.remove(&id) {
                inner.ram_used = inner.ram_used.saturating_sub(m.byte_len);
                inner.stats.evictions_ram += 1;
            }
            if inner.registry.remove(&id).is_some() {
                removed += 1;
            }
        }
        if removed > 0 {
            inner.stats.sessions_evicted += 1;
        }
        removed
    }

    pub fn tier_of(&self, page: KvPageId) -> Option<KvTier> {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if inner.vram.contains_key(&page) {
            Some(KvTier::Vram)
        } else if inner.ram.contains_key(&page) {
            Some(KvTier::Ram)
        } else if inner.registry.contains_key(&page) {
            Some(KvTier::Nvme)
        } else {
            None
        }
    }

    /// Return VRAM pages ordered from LRU (oldest) to MRU (newest).
    pub fn vram_order_lru_to_mru(&self) -> Vec<KvPageId> {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.vram.iter_lru_to_mru().map(|(k, _)| k).collect()
    }

    pub fn stats(&self) -> KvCacheStats {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .snapshot()
    }
}
