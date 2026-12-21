//! Tier eviction metadata: hybrid LRU + decayed-frequency pinning (VRAM), SLRU (RAM),
//! and an O(1) index-backed intrusive doubly-linked LRU list.

use std::collections::HashMap;
use std::hash::Hash;

use crate::types::ExpertId;

#[derive(Debug, Clone)]
struct LruNode<K> {
    key: K,
    prev: Option<usize>,
    next: Option<usize>,
}

/// Safe O(1) intrusive doubly-linked exact-LRU list (head = LRU, tail = MRU).
#[derive(Debug, Clone)]
pub(crate) struct IntrusiveLru<K: Eq + Hash + Copy> {
    nodes: Vec<LruNode<K>>,
    free: Vec<usize>,
    map: HashMap<K, usize>,
    head: Option<usize>,
    tail: Option<usize>,
}

impl<K: Eq + Hash + Copy> Default for IntrusiveLru<K> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Eq + Hash + Copy> IntrusiveLru<K> {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            free: Vec::new(),
            map: HashMap::new(),
            head: None,
            tail: None,
        }
    }

    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Insert `key` at the MRU tail, or move it to MRU if already present. O(1).
    pub fn push_mru(&mut self, key: K) {
        if let Some(&idx) = self.map.get(&key) {
            self.move_to_tail(idx);
            return;
        }
        let idx = if let Some(slot) = self.free.pop() {
            self.nodes[slot] = LruNode {
                key,
                prev: self.tail,
                next: None,
            };
            slot
        } else {
            let slot = self.nodes.len();
            self.nodes.push(LruNode {
                key,
                prev: self.tail,
                next: None,
            });
            slot
        };
        if let Some(t) = self.tail {
            self.nodes[t].next = Some(idx);
        } else {
            self.head = Some(idx);
        }
        self.tail = Some(idx);
        self.map.insert(key, idx);
    }

    /// Remove `key` if present. O(1).
    pub fn remove(&mut self, key: &K) -> bool {
        let Some(idx) = self.map.remove(key) else {
            return false;
        };
        self.unlink(idx);
        self.free.push(idx);
        true
    }

    /// Pop and return the least-recently-used key. O(1).
    pub fn pop_lru(&mut self) -> Option<K> {
        let idx = self.head?;
        let key = self.nodes[idx].key;
        self.map.remove(&key);
        self.unlink(idx);
        self.free.push(idx);
        Some(key)
    }

    /// Iterate keys from least-recently-used (head) to most-recently-used (tail).
    pub fn iter_lru_to_mru(&self) -> impl Iterator<Item = K> + '_ {
        let mut cur = self.head;
        std::iter::from_fn(move || {
            let idx = cur?;
            cur = self.nodes[idx].next;
            Some(self.nodes[idx].key)
        })
    }

    fn unlink(&mut self, idx: usize) {
        let prev = self.nodes[idx].prev;
        let next = self.nodes[idx].next;
        match prev {
            Some(p) => self.nodes[p].next = next,
            None => self.head = next,
        }
        match next {
            Some(n) => self.nodes[n].prev = prev,
            None => self.tail = prev,
        }
        self.nodes[idx].prev = None;
        self.nodes[idx].next = None;
    }

    fn move_to_tail(&mut self, idx: usize) {
        if self.tail == Some(idx) {
            return;
        }
        self.unlink(idx);
        self.nodes[idx].prev = self.tail;
        self.nodes[idx].next = None;
        if let Some(t) = self.tail {
            self.nodes[t].next = Some(idx);
        } else {
            self.head = Some(idx);
        }
        self.tail = Some(idx);
    }
}

#[derive(Debug, Clone)]
pub(crate) struct VramEntry {
    pub size_bytes: u64,
    pub last_access_tick: u64,
    pub freq: f64,
    pub pinned: bool,
    pub ref_count: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlruSegment {
    Probationary,
    Protected,
}

/// Number of LRU-tail candidates compared when selecting a Tier 1 RAM victim.
pub(crate) const RAM_EVICT_SAMPLE_K: usize = 4;

/// Decayed access frequency above this threshold marks an expert as multi-hit warm.
pub(crate) const WARM_FREQ_THRESHOLD: f64 = 1.0 + 1e-9;

#[derive(Debug, Clone)]
pub(crate) struct RamEntry {
    pub size_bytes: u64,
    pub last_access_tick: u64,
    pub freq: f64,
    pub segment: SlruSegment,
    pub ref_count: u32,
    pub zero_copy_slot: bool,
}

/// Select the eviction victim in Tier 0 (VRAM):
/// prefers the least-recently-used unpinned entry with `ref_count == 0`.
/// Only falls back to unpinning the lowest-frequency pinned entry if needed.
pub(crate) fn select_vram_victim<'a>(
    entries: impl Iterator<Item = (&'a ExpertId, &'a VramEntry)>,
    allow_pinned: bool,
) -> Option<(ExpertId, bool)> {
    let mut best_unpinned: Option<(ExpertId, u64)> = None;
    let mut best_pinned: Option<(ExpertId, f64, u64)> = None;

    for (&id, e) in entries {
        if e.ref_count > 0 {
            continue;
        }
        if !e.pinned {
            match best_unpinned {
                None => best_unpinned = Some((id, e.last_access_tick)),
                Some((_, best_tick)) if e.last_access_tick < best_tick => {
                    best_unpinned = Some((id, e.last_access_tick));
                }
                _ => {}
            }
        } else if allow_pinned {
            match best_pinned {
                None => best_pinned = Some((id, e.freq, e.last_access_tick)),
                Some((_, bf, bt))
                    if e.freq < bf
                        || ((e.freq - bf).abs() < f64::EPSILON && e.last_access_tick < bt) =>
                {
                    best_pinned = Some((id, e.freq, e.last_access_tick));
                }
                _ => {}
            }
        }
    }

    if let Some((id, _)) = best_unpinned {
        Some((id, false))
    } else {
        best_pinned.map(|(id, _, _)| (id, true))
    }
}

#[cfg(test)]
fn insert_lru_tail(
    tail: &mut [(ExpertId, u64, f64); RAM_EVICT_SAMPLE_K],
    len: &mut usize,
    item: (ExpertId, u64, f64),
) {
    if *len < RAM_EVICT_SAMPLE_K {
        tail[*len] = item;
        *len += 1;
        return;
    }
    let mut max_idx = 0;
    for i in 1..RAM_EVICT_SAMPLE_K {
        if (tail[i].1, tail[i].0) > (tail[max_idx].1, tail[max_idx].0) {
            max_idx = i;
        }
    }
    if (item.1, item.0) < (tail[max_idx].1, tail[max_idx].0) {
        tail[max_idx] = item;
    }
}

#[cfg(test)]
fn pick_tail_victim(
    tail: &[(ExpertId, u64, f64); RAM_EVICT_SAMPLE_K],
    len: usize,
) -> Option<ExpertId> {
    tail[..len]
        .iter()
        .min_by(|a, b| {
            a.2.total_cmp(&b.2)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.0.cmp(&b.0))
        })
        .map(|(id, _, _)| *id)
}

/// Select the eviction victim in Tier 1 (RAM SLRU):
/// compares up to `RAM_EVICT_SAMPLE_K` oldest (LRU-tail) candidates in the probationary segment
/// and evicts the one with the lowest decayed access frequency (ties broken by oldest tick).
/// Falls back to the protected segment only if no probationary candidate is eligible.
#[cfg(test)]
pub(crate) fn select_ram_victim<'a>(
    entries: impl Iterator<Item = (&'a ExpertId, &'a RamEntry)>,
) -> Option<ExpertId> {
    let sentinel = (ExpertId::new(u32::MAX, u32::MAX), u64::MAX, f64::INFINITY);
    let mut prob_tail = [sentinel; RAM_EVICT_SAMPLE_K];
    let mut prob_len = 0usize;
    let mut prot_tail = [sentinel; RAM_EVICT_SAMPLE_K];
    let mut prot_len = 0usize;

    for (&id, e) in entries {
        if e.ref_count > 0 {
            continue;
        }
        let item = (id, e.last_access_tick, e.freq);
        match e.segment {
            SlruSegment::Probationary => insert_lru_tail(&mut prob_tail, &mut prob_len, item),
            SlruSegment::Protected => insert_lru_tail(&mut prot_tail, &mut prot_len, item),
        }
    }

    if prob_len > 0 {
        pick_tail_victim(&prob_tail, prob_len)
    } else if prot_len > 0 {
        pick_tail_victim(&prot_tail, prot_len)
    } else {
        None
    }
}
