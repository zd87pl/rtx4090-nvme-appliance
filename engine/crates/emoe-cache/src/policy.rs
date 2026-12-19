//! Tier eviction metadata: hybrid LRU + decayed-frequency pinning (VRAM) and SLRU (RAM).

use crate::types::ExpertId;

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

#[derive(Debug, Clone)]
pub(crate) struct RamEntry {
    pub size_bytes: u64,
    pub last_access_tick: u64,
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

/// Select the eviction victim in Tier 1 (RAM SLRU):
/// evicts LRU from probationary segment first; falls back to protected LRU if needed.
pub(crate) fn select_ram_victim<'a>(
    entries: impl Iterator<Item = (&'a ExpertId, &'a RamEntry)>,
) -> Option<ExpertId> {
    let mut best_prob: Option<(ExpertId, u64)> = None;
    let mut best_prot: Option<(ExpertId, u64)> = None;

    for (&id, e) in entries {
        if e.ref_count > 0 {
            continue;
        }
        match e.segment {
            SlruSegment::Probationary => match best_prob {
                None => best_prob = Some((id, e.last_access_tick)),
                Some((_, bt)) if e.last_access_tick < bt => {
                    best_prob = Some((id, e.last_access_tick))
                }
                _ => {}
            },
            SlruSegment::Protected => match best_prot {
                None => best_prot = Some((id, e.last_access_tick)),
                Some((_, bt)) if e.last_access_tick < bt => {
                    best_prot = Some((id, e.last_access_tick))
                }
                _ => {}
            },
        }
    }

    best_prob.or(best_prot).map(|(id, _)| id)
}
