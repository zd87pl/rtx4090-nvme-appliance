#pragma once

#include "ggml.h"

#include <cstdint>
#include <memory>
#include <vector>

// Isolated Engram / PLE reader for DeepSeek-V4.1:
//   - Opens per_layer_token_embd / engram_embd shard files with O_DIRECT so random
//     4 KiB Engram lookups bypass the Linux page cache and never evict MoE experts.
//   - Batches all missing lookups across all Engram layers (L1 & L14) at token start
//     into io_uring submissions (READ_FIXED + FIXED_FILE when available, pread fallback).
//   - Deduplicates identical rows and coalesces overlapping 4 KiB/8 KiB aligned pages.
//   - Caches hot quantized rows in a bounded, lazy-mapped exact-LRU table (zero per-entry malloc).
//   - Dequantizes directly into F32 [key_len, n_cols*nt] graph inputs using ggml type traits
//     for bit-for-bit parity with ggml_get_rows.
struct llama_engram_io {
    struct layer_request {
        int             eg;       // engram layer index (0, 1, ...)
        const int32_t * ids;      // [n_rows_req] row indices into that layer's table
        int             n_rows;   // number of row indices (n_cols * n_tokens)
        float         * dst;      // [key_len * n_rows] F32 output buffer
    };

    llama_engram_io();
    ~llama_engram_io();

    llama_engram_io(const llama_engram_io &) = delete;
    llama_engram_io & operator=(const llama_engram_io &) = delete;

    // Register an engram layer's backing tensor and GGUF file byte offset.
    // Returns false if the tensor layout is unsupported for O_DIRECT bypass.
    bool register_layer(int eg, const struct ggml_tensor * tensor, const char * path, uint64_t file_off);

    // Open O_DIRECT fds, initialize io_uring + scratch pool + bounded exact-LRU.
    // Returns false if disabled (ENGRAM_DIRECT=0) or unavailable (caller keeps mmap path).
    bool init();

    bool is_enabled() const;
    bool has_layer(int eg) const;

    // Resolve all requested rows across all given engram layers in one batched pass.
    // Returns false only if an unrecoverable error occurred (zero-filled on bad row id).
    bool fetch_layers(const std::vector<layer_request> & reqs);

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
