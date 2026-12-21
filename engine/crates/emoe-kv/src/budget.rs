//! Shared VRAM + host-RAM budget coordination between MoE weight cache and KV page cache.

use std::sync::{Arc, Mutex};

use crate::layout::KvError;

/// Snapshot of partitioned VRAM/RAM budgets shared between `emoe-cache` and `emoe-kv`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolBudgetSnapshot {
    pub total_vram_bytes: u64,
    pub total_ram_bytes: u64,
    pub moe_vram_bytes: u64,
    pub kv_vram_bytes: u64,
    pub moe_ram_bytes: u64,
    pub kv_ram_bytes: u64,
}

#[derive(Debug, Clone, Copy)]
struct PoolBudgetInner {
    total_vram_bytes: u64,
    total_ram_bytes: u64,
    min_moe_vram_bytes: u64,
    min_kv_vram_bytes: u64,
    min_moe_ram_bytes: u64,
    min_kv_ram_bytes: u64,
    kv_vram_bytes: u64,
    kv_ram_bytes: u64,
}

/// Thread-safe dynamic budget coordinator ensuring long-context (100K+) KV expansion
/// never starves MoE expert slots below their configured floor (and vice versa).
#[derive(Clone)]
pub struct SharedPoolBudget {
    inner: Arc<Mutex<PoolBudgetInner>>,
}

impl SharedPoolBudget {
    /// Typical RTX 4090 (24 GB VRAM, 128 GB RAM) starting split leaving headroom for
    /// dense weights, activations, and OS.
    pub fn rtx4090_default() -> Self {
        let gib = 1024u64 * 1024 * 1024;
        Self::new(
            18 * gib,
            112 * gib,
            10 * gib,
            2 * gib,
            64 * gib,
            8 * gib,
            4 * gib,
            24 * gib,
        )
        .expect("valid default RTX 4090 budget")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        total_vram_bytes: u64,
        total_ram_bytes: u64,
        min_moe_vram_bytes: u64,
        min_kv_vram_bytes: u64,
        min_moe_ram_bytes: u64,
        min_kv_ram_bytes: u64,
        initial_kv_vram_bytes: u64,
        initial_kv_ram_bytes: u64,
    ) -> Result<Self, KvError> {
        if min_moe_vram_bytes.saturating_add(min_kv_vram_bytes) > total_vram_bytes {
            return Err(KvError::BudgetViolation(
                "VRAM floors exceed total_vram_bytes".into(),
            ));
        }
        if min_moe_ram_bytes.saturating_add(min_kv_ram_bytes) > total_ram_bytes {
            return Err(KvError::BudgetViolation(
                "RAM floors exceed total_ram_bytes".into(),
            ));
        }
        let max_kv_vram = total_vram_bytes - min_moe_vram_bytes;
        let max_kv_ram = total_ram_bytes - min_moe_ram_bytes;
        let kv_vram_bytes = initial_kv_vram_bytes.clamp(min_kv_vram_bytes, max_kv_vram);
        let kv_ram_bytes = initial_kv_ram_bytes.clamp(min_kv_ram_bytes, max_kv_ram);
        Ok(Self {
            inner: Arc::new(Mutex::new(PoolBudgetInner {
                total_vram_bytes,
                total_ram_bytes,
                min_moe_vram_bytes,
                min_kv_vram_bytes,
                min_moe_ram_bytes,
                min_kv_ram_bytes,
                kv_vram_bytes,
                kv_ram_bytes,
            })),
        })
    }

    pub fn snapshot(&self) -> PoolBudgetSnapshot {
        let i = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        PoolBudgetSnapshot {
            total_vram_bytes: i.total_vram_bytes,
            total_ram_bytes: i.total_ram_bytes,
            moe_vram_bytes: i.total_vram_bytes.saturating_sub(i.kv_vram_bytes),
            kv_vram_bytes: i.kv_vram_bytes,
            moe_ram_bytes: i.total_ram_bytes.saturating_sub(i.kv_ram_bytes),
            kv_ram_bytes: i.kv_ram_bytes,
        }
    }

    /// Expand KV VRAM/RAM allowances up to the requested amounts while strictly preserving
    /// MoE cache minimum floors. Returns the updated budget snapshot.
    pub fn request_kv_budget(
        &self,
        desired_kv_vram_bytes: u64,
        desired_kv_ram_bytes: u64,
    ) -> PoolBudgetSnapshot {
        let mut i = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let max_kv_vram = i.total_vram_bytes - i.min_moe_vram_bytes;
        let max_kv_ram = i.total_ram_bytes - i.min_moe_ram_bytes;
        i.kv_vram_bytes = desired_kv_vram_bytes.clamp(i.min_kv_vram_bytes, max_kv_vram);
        i.kv_ram_bytes = desired_kv_ram_bytes.clamp(i.min_kv_ram_bytes, max_kv_ram);
        PoolBudgetSnapshot {
            total_vram_bytes: i.total_vram_bytes,
            total_ram_bytes: i.total_ram_bytes,
            moe_vram_bytes: i.total_vram_bytes.saturating_sub(i.kv_vram_bytes),
            kv_vram_bytes: i.kv_vram_bytes,
            moe_ram_bytes: i.total_ram_bytes.saturating_sub(i.kv_ram_bytes),
            kv_ram_bytes: i.kv_ram_bytes,
        }
    }

    /// Return unused KV budget back to the MoE weight cache down to the KV floor.
    pub fn release_kv_bytes(&self, reclaim_vram_bytes: u64, reclaim_ram_bytes: u64) -> PoolBudgetSnapshot {
        let mut i = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        i.kv_vram_bytes = i
            .kv_vram_bytes
            .saturating_sub(reclaim_vram_bytes)
            .max(i.min_kv_vram_bytes);
        i.kv_ram_bytes = i
            .kv_ram_bytes
            .saturating_sub(reclaim_ram_bytes)
            .max(i.min_kv_ram_bytes);
        PoolBudgetSnapshot {
            total_vram_bytes: i.total_vram_bytes,
            total_ram_bytes: i.total_ram_bytes,
            moe_vram_bytes: i.total_vram_bytes.saturating_sub(i.kv_vram_bytes),
            kv_vram_bytes: i.kv_vram_bytes,
            moe_ram_bytes: i.total_ram_bytes.saturating_sub(i.kv_ram_bytes),
            kv_ram_bytes: i.kv_ram_bytes,
        }
    }
}
