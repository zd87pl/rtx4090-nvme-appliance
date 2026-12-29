#include "llama-engram-io.h"
#include "llama-impl.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#if defined(LLAMA_HAS_LIBURING)
#include <liburing.h>
#endif
#endif

namespace {

constexpr uint64_t kPageSize   = 4096ULL;
constexpr uint64_t kPageMask   = kPageSize - 1ULL;
constexpr uint32_t kDefaultQd  = 128u;
constexpr uint32_t kMaxScratchBytes = 4u * 1024u * 1024u;

inline uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint64_t round_up_pow2(uint64_t v) {
    if (v <= 1) return 1;
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    v |= v >> 32;
    return v + 1;
}

// Flat, lazy-mapped exact-LRU cache with 1-based intrusive links (0 == NULL),
// so mmap(MAP_ANONYMOUS) requires zero memset and allocates physical pages on demand.
struct ExactLruCache {
    struct SlotMeta {
        uint64_t key;
        uint32_t hash_next; // 1-based slot id
        uint32_t lru_prev;  // 1-based slot id
        uint32_t lru_next;  // 1-based slot id
    };

    SlotMeta * meta       = nullptr;
    uint32_t * buckets    = nullptr;
    uint8_t  * data       = nullptr;
    size_t     meta_bytes = 0;
    size_t     bkt_bytes  = 0;
    size_t     data_bytes = 0;

    uint32_t cap          = 0;
    uint32_t n_used       = 0;
    uint32_t head         = 0; // MRU (1-based)
    uint32_t tail         = 0; // LRU (1-based)
    uint32_t bucket_mask  = 0;
    size_t   row_stride   = 0;

    ~ExactLruCache() {
        destroy();
    }

    void destroy() {
#if defined(__linux__)
        if (meta && meta_bytes) munmap(meta, meta_bytes);
        if (buckets && bkt_bytes) munmap(buckets, bkt_bytes);
        if (data && data_bytes) munmap(data, data_bytes);
#else
        std::free(meta);
        std::free(buckets);
        std::free(data);
#endif
        meta = nullptr;
        buckets = nullptr;
        data = nullptr;
        meta_bytes = bkt_bytes = data_bytes = 0;
        cap = n_used = head = tail = bucket_mask = 0;
        row_stride = 0;
    }

    bool init(size_t target_bytes, size_t stride) {
        destroy();
        if (target_bytes == 0 || stride == 0) {
            return true; // disabled cleanly
        }
        row_stride = stride;
        // Budget ~20 B meta + ~8 B hash buckets (load factor <= 0.5) + stride per slot.
        const size_t approx_per_slot = sizeof(SlotMeta) + 8 + stride;
        uint64_t n_slots = target_bytes / approx_per_slot;
        if (n_slots < 4096) {
            return true;
        }
        // Keep 1-based uint32_t indices strictly below UINT32_MAX.
        if (n_slots > 0x0ffffff0ULL) {
            n_slots = 0x0ffffff0ULL;
        }
        uint64_t n_bkts = round_up_pow2(n_slots * 2ULL);
        if (n_bkts > (1ULL << 28)) {
            n_bkts = 1ULL << 28;
        }

        cap         = (uint32_t) n_slots;
        bucket_mask = (uint32_t) (n_bkts - 1ULL);
        meta_bytes  = (size_t) cap * sizeof(SlotMeta);
        bkt_bytes   = (size_t) n_bkts * sizeof(uint32_t);
        data_bytes  = (size_t) cap * row_stride;

#if defined(__linux__)
        auto map_anon = [](size_t len) -> void * {
            void * p = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            return p == MAP_FAILED ? nullptr : p;
        };
        meta    = (SlotMeta *) map_anon(meta_bytes);
        buckets = (uint32_t *) map_anon(bkt_bytes);
        data    = (uint8_t  *) map_anon(data_bytes);
#else
        meta    = (SlotMeta *) std::calloc(cap, sizeof(SlotMeta));
        buckets = (uint32_t *) std::calloc((size_t) n_bkts, sizeof(uint32_t));
        data    = (uint8_t  *) std::calloc(cap, row_stride);
#endif
        if (!meta || !buckets || !data) {
            destroy();
            return false;
        }
        return true;
    }

    bool enabled() const {
        return cap > 0 && meta && buckets && data;
    }

    size_t total_bytes() const {
        return meta_bytes + bkt_bytes + data_bytes;
    }

    inline void move_to_front(uint32_t id) {
        if (id == head) {
            return;
        }
        SlotMeta & s = meta[id - 1];
        const uint32_t p = s.lru_prev;
        const uint32_t n = s.lru_next;
        if (p) meta[p - 1].lru_next = n;
        if (n) meta[n - 1].lru_prev = p;
        if (tail == id) tail = p;

        s.lru_prev = 0;
        s.lru_next = head;
        if (head) meta[head - 1].lru_prev = id;
        head = id;
        if (!tail) tail = id;
    }

    inline const uint8_t * lookup(uint64_t key) {
        if (!enabled()) return nullptr;
        const uint32_t b = (uint32_t) mix64(key) & bucket_mask;
        uint32_t id = buckets[b];
        while (id) {
            SlotMeta & s = meta[id - 1];
            if (s.key == key) {
                move_to_front(id);
                return data + (size_t) (id - 1) * row_stride;
            }
            id = s.hash_next;
        }
        return nullptr;
    }

    inline void insert(uint64_t key, const uint8_t * src, size_t nbytes) {
        if (!enabled()) return;
        const uint32_t b = (uint32_t) mix64(key) & bucket_mask;
        // Fast check in case the same key was already inserted earlier in this batch.
        for (uint32_t cur = buckets[b]; cur; cur = meta[cur - 1].hash_next) {
            if (meta[cur - 1].key == key) {
                move_to_front(cur);
                return;
            }
        }

        uint32_t id = 0;
        if (n_used < cap) {
            id = ++n_used;
            SlotMeta & s = meta[id - 1];
            s.hash_next = buckets[b];
            buckets[b]  = id;
            s.lru_prev  = 0;
            s.lru_next  = head;
            if (head) meta[head - 1].lru_prev = id;
            head = id;
            if (!tail) tail = id;
        } else {
            id = tail;
            SlotMeta & s = meta[id - 1];
            const uint32_t old_b = (uint32_t) mix64(s.key) & bucket_mask;
            uint32_t * pp = &buckets[old_b];
            while (*pp && *pp != id) {
                pp = &meta[*pp - 1].hash_next;
            }
            if (*pp == id) {
                *pp = s.hash_next;
            }
            s.hash_next = buckets[b];
            buckets[b]  = id;
            move_to_front(id);
        }

        meta[id - 1].key = key;
        uint8_t * dst = data + (size_t) (id - 1) * row_stride;
        std::memcpy(dst, src, nbytes);
    }
};

struct TableDesc {
    std::string     path;
    int             fd_idx    = -1;
    uint64_t        file_off  = 0;
    ggml_type       type      = GGML_TYPE_COUNT;
    int64_t         key_len   = 0;
    int64_t         n_rows    = 0;
    size_t          row_bytes = 0;
    ggml_to_float_t to_float  = nullptr;
};

struct FileEntry {
    std::string path;
    int         fd = -1;
};

struct MissRef {
    uint32_t table_idx;
    int32_t  row_id;
    uint32_t req_idx;
    uint32_t pos_in_req;
    uint64_t byte_off;
    uint64_t aligned_off;
    uint64_t aligned_end;
};

struct IoOp {
    uint32_t fd_idx;
    uint64_t aligned_off;
    uint32_t rd_len;
    uint32_t first_miss;
    uint32_t miss_count;
};

inline void dequantize_row(const TableDesc & t, const void * src, float * dst) {
    if (t.type == GGML_TYPE_F32) {
        std::memcpy(dst, src, (size_t) t.key_len * sizeof(float));
    } else if (t.type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) src, dst, t.key_len);
    } else if (t.type == GGML_TYPE_BF16) {
        ggml_bf16_to_fp32_row((const ggml_bf16_t *) src, dst, t.key_len);
    } else {
        t.to_float(src, dst, t.key_len);
    }
}

} // namespace

struct llama_engram_io::impl {
    std::mutex mutex;
    bool initialized = false;
    bool enabled     = false;

    std::vector<TableDesc> tables;
    std::vector<int>       eg_to_table;
    std::vector<FileEntry> files;

    size_t max_row_bytes = 0;
    size_t slot_bytes    = 8192;
    uint32_t qd          = kDefaultQd;

    uint8_t * scratch      = nullptr;
    size_t    scratch_size = 0;

    bool has_uring         = false;
    bool has_fixed_files   = false;
    bool has_fixed_buffers = false;

#if defined(__linux__) && defined(LLAMA_HAS_LIBURING)
    struct io_uring ring = {};
#endif

    ExactLruCache lru;

    // Reusable per-call scratch vectors to avoid per-token heap churn.
    std::vector<MissRef> miss_refs;
    std::vector<IoOp>    io_ops;

    // Telemetry counters.
    uint64_t stat_hits            = 0;
    uint64_t stat_misses          = 0;
    uint64_t stat_unique_misses   = 0;
    uint64_t stat_logical_bytes   = 0;
    uint64_t stat_io_reads        = 0;
    uint64_t stat_io_bytes        = 0;
    uint64_t stat_io_batches      = 0;
    uint64_t stat_pread_fallbacks = 0;

    ~impl() {
        if (enabled && (stat_hits + stat_misses) > 0) {
            const uint64_t total = stat_hits + stat_misses;
            const double hit_pct = 100.0 * (double) stat_hits / (double) total;
            const double logical_mib = (double) stat_logical_bytes / (1024.0 * 1024.0);
            const double read_mib = (double) stat_io_bytes / (1024.0 * 1024.0);
            const double read_amp = stat_logical_bytes > 0
                ? (double) stat_io_bytes / (double) stat_logical_bytes
                : 0.0;
            LLAMA_LOG_INFO("[engram-io] stats: lookups=%llu hits=%llu (%.2f%%) misses=%llu unique=%llu "
                    "io_reads=%llu batches=%llu logical=%.1f MiB direct_read=%.1f MiB amp=%.2fx pread_fb=%llu\n",
                    (unsigned long long) total,
                    (unsigned long long) stat_hits,
                    hit_pct,
                    (unsigned long long) stat_misses,
                    (unsigned long long) stat_unique_misses,
                    (unsigned long long) stat_io_reads,
                    (unsigned long long) stat_io_batches,
                    logical_mib,
                    read_mib,
                    read_amp,
                    (unsigned long long) stat_pread_fallbacks);
        }
        cleanup();
    }

    void cleanup() {
#if defined(__linux__) && defined(LLAMA_HAS_LIBURING)
        if (has_uring) {
            if (has_fixed_buffers) {
                io_uring_unregister_buffers(&ring);
                has_fixed_buffers = false;
            }
            if (has_fixed_files) {
                io_uring_unregister_files(&ring);
                has_fixed_files = false;
            }
            io_uring_queue_exit(&ring);
            has_uring = false;
        }
#endif
#if defined(__linux__)
        for (auto & f : files) {
            if (f.fd >= 0) {
                close(f.fd);
                f.fd = -1;
            }
        }
#endif
        if (scratch) {
            std::free(scratch);
            scratch = nullptr;
            scratch_size = 0;
        }
        lru.destroy();
        enabled = false;
    }

    bool register_layer(int eg, const ggml_tensor * w, const char * path, uint64_t file_off) {
        if (eg < 0 || !w || !path || path[0] == '\0') {
            return false;
        }
        if (w->ne[2] != 1 || w->ne[3] != 1 || w->ne[0] <= 0 || w->ne[1] <= 0) {
            return false;
        }
        const size_t row_bytes = ggml_row_size(w->type, w->ne[0]);
        if (row_bytes == 0 || w->nb[0] != ggml_type_size(w->type) || w->nb[1] != row_bytes) {
            return false;
        }
        ggml_to_float_t to_float = nullptr;
        if (w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_BF16) {
            const ggml_type_traits_t traits = ggml_internal_get_type_traits(w->type);
            if (!traits.to_float) {
                return false;
            }
            to_float = traits.to_float;
        }

        // Deduplicate shared tables (ple.* layout shares per_layer_token_embd across all engram layers).
        int tidx = -1;
        for (size_t i = 0; i < tables.size(); ++i) {
            const auto & t = tables[i];
            if (t.path == path && t.file_off == file_off && t.type == w->type &&
                t.key_len == w->ne[0] && t.n_rows == w->ne[1] && t.row_bytes == row_bytes) {
                tidx = (int) i;
                break;
            }
        }
        if (tidx < 0) {
            TableDesc td;
            td.path      = path;
            td.file_off  = file_off;
            td.type      = w->type;
            td.key_len   = w->ne[0];
            td.n_rows    = w->ne[1];
            td.row_bytes = row_bytes;
            td.to_float  = to_float;
            tidx = (int) tables.size();
            tables.push_back(std::move(td));
        }

        if ((int) eg_to_table.size() <= eg) {
            eg_to_table.resize((size_t) eg + 1, -1);
        }
        eg_to_table[(size_t) eg] = tidx;
        return true;
    }

    bool init() {
        if (initialized) {
            return enabled;
        }
        initialized = true;

#if !defined(__linux__)
        return false;
#else
        const char * env_enable = std::getenv("ENGRAM_DIRECT");
        if (env_enable && std::strcmp(env_enable, "0") == 0) {
            LLAMA_LOG_INFO("[engram-io] disabled via ENGRAM_DIRECT=0 (using mmap fallback)\n");
            return false;
        }
        if (tables.empty()) {
            return false;
        }

        // Open each unique backing file with O_DIRECT | O_RDONLY | O_CLOEXEC.
        for (auto & t : tables) {
            int fidx = -1;
            for (size_t i = 0; i < files.size(); ++i) {
                if (files[i].path == t.path) {
                    fidx = (int) i;
                    break;
                }
            }
            if (fidx < 0) {
                const int fd = open(t.path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
                if (fd < 0) {
                    LLAMA_LOG_WARN("[engram-io] open(O_DIRECT) failed for '%s': %s (falling back to mmap)\n",
                            t.path.c_str(), std::strerror(errno));
                    cleanup();
                    return false;
                }
                fidx = (int) files.size();
                files.push_back({t.path, fd});
            }
            t.fd_idx = fidx;
            if (t.row_bytes > max_row_bytes) {
                max_row_bytes = t.row_bytes;
            }
        }

        // Each read slot must hold any single row even if it straddles a 4 KiB page boundary.
        slot_bytes = std::max<size_t>(8192ULL, (max_row_bytes + 8191ULL) & ~kPageMask);
        qd = kDefaultQd;
        while (qd > 16 && (size_t) qd * slot_bytes > kMaxScratchBytes) {
            qd /= 2;
        }
        scratch_size = (size_t) qd * slot_bytes;
        void * mem = nullptr;
        if (posix_memalign(&mem, (size_t) kPageSize, scratch_size) != 0 || !mem) {
            LLAMA_LOG_WARN("[engram-io] posix_memalign(%zu) failed (falling back to mmap)\n", scratch_size);
            cleanup();
            return false;
        }
        scratch = (uint8_t *) mem;

#if defined(LLAMA_HAS_LIBURING)
        const int uret = io_uring_queue_init(qd, &ring, 0);
        if (uret == 0) {
            has_uring = true;

            std::vector<int> fds;
            fds.reserve(files.size());
            for (const auto & f : files) {
                fds.push_back(f.fd);
            }
            if (!fds.empty() && io_uring_register_files(&ring, fds.data(), (unsigned) fds.size()) == 0) {
                has_fixed_files = true;
            }

            struct iovec iov = { scratch, scratch_size };
            if (io_uring_register_buffers(&ring, &iov, 1) == 0) {
                has_fixed_buffers = true;
            }
        } else {
            LLAMA_LOG_WARN("[engram-io] io_uring_queue_init(%u) failed: %s (using O_DIRECT pread fallback)\n",
                    qd, std::strerror(-uret));
        }
#endif

        size_t lru_mib = 1024;
        if (const char * env_lru = std::getenv("ENGRAM_LRU_MIB")) {
            char * end = nullptr;
            const unsigned long long v = std::strtoull(env_lru, &end, 10);
            if (end && end != env_lru) {
                lru_mib = (size_t) v;
            }
        }
        const size_t lru_target_bytes = lru_mib * 1024ULL * 1024ULL;
        if (lru_target_bytes > 0 && !lru.init(lru_target_bytes, max_row_bytes)) {
            LLAMA_LOG_WARN("[engram-io] LRU allocation (%zu MiB) failed; continuing with O_DIRECT without LRU\n",
                    lru_mib);
        }

        enabled = true;
        LLAMA_LOG_INFO("[engram-io] enabled: O_DIRECT %s (FIXED_FILE=%s, READ_FIXED=%s, qd=%u, slot=%zu B), "
                "tables=%zu, files=%zu, row_bytes=%zu, lru=%u rows (%.1f MiB lazy)\n",
                has_uring ? "+ io_uring" : "(pread)",
                has_fixed_files ? "yes" : "no",
                has_fixed_buffers ? "yes" : "no",
                qd,
                slot_bytes,
                tables.size(),
                files.size(),
                max_row_bytes,
                lru.cap,
                (double) lru.total_bytes() / (1024.0 * 1024.0));
        return true;
#endif
    }

    ssize_t execute_pread_fallback(const IoOp & op, uint8_t * buf) {
#if defined(__linux__)
        const int fd = files[op.fd_idx].fd;
        size_t done = 0;
        while (done < op.rd_len) {
            const ssize_t r = pread(fd, buf + done, op.rd_len - done, (off_t) (op.aligned_off + done));
            if (r < 0) {
                if (errno == EINTR) continue;
                return -1;
            }
            if (r == 0) break;
            done += (size_t) r;
        }
        stat_pread_fallbacks++;
        return (ssize_t) done;
#else
        (void) op;
        (void) buf;
        return -1;
#endif
    }

    void complete_op(const IoOp & op, const uint8_t * buf, ssize_t res, const std::vector<layer_request> & reqs) {
        for (uint32_t m = 0; m < op.miss_count; ) {
            const MissRef & ref0 = miss_refs[op.first_miss + m];
            const TableDesc & t  = tables[ref0.table_idx];
            const uint64_t rel   = ref0.byte_off - op.aligned_off;
            const uint64_t key   = ((uint64_t) ref0.table_idx << 32) | (uint32_t) ref0.row_id;

            const bool ok = (res >= 0 && rel + t.row_bytes <= (uint64_t) res);
            if (ok) {
                lru.insert(key, buf + rel, t.row_bytes);
            }
            // Write all duplicate references sharing this exact (table_idx, row_id).
            uint32_t end_m = m + 1;
            while (end_m < op.miss_count) {
                const MissRef & next = miss_refs[op.first_miss + end_m];
                if (next.table_idx != ref0.table_idx || next.row_id != ref0.row_id) {
                    break;
                }
                end_m++;
            }
            for (uint32_t k = m; k < end_m; ++k) {
                const MissRef & rk = miss_refs[op.first_miss + k];
                float * dst = reqs[rk.req_idx].dst + (size_t) rk.pos_in_req * (size_t) t.key_len;
                if (ok) {
                    dequantize_row(t, buf + rel, dst);
                } else {
                    std::memset(dst, 0, (size_t) t.key_len * sizeof(float));
                }
            }
            stat_unique_misses++;
            stat_logical_bytes += t.row_bytes;
            m = end_m;
        }
    }

    bool fetch_layers(const std::vector<layer_request> & reqs) {
#if !defined(__linux__)
        (void) reqs;
        return false;
#else
        std::lock_guard<std::mutex> lock(mutex);
        if (!enabled) {
            return false;
        }

        miss_refs.clear();
        io_ops.clear();

        // Phase 1: Serve all LRU hits across all layers (L1 & L14) and gather misses.
        for (uint32_t ri = 0; ri < (uint32_t) reqs.size(); ++ri) {
            const auto & r = reqs[ri];
            if (r.eg < 0 || (size_t) r.eg >= eg_to_table.size()) {
                continue;
            }
            const int tidx = eg_to_table[(size_t) r.eg];
            if (tidx < 0 || !r.ids || !r.dst || r.n_rows <= 0) {
                continue;
            }
            const TableDesc & t = tables[(size_t) tidx];
            for (int j = 0; j < r.n_rows; ++j) {
                const int32_t row_id = r.ids[j];
                float * dst = r.dst + (size_t) j * (size_t) t.key_len;
                if (row_id < 0 || row_id >= t.n_rows) {
                    std::memset(dst, 0, (size_t) t.key_len * sizeof(float));
                    continue;
                }
                const uint64_t key = ((uint64_t) (uint32_t) tidx << 32) | (uint32_t) row_id;
                if (const uint8_t * cached = lru.lookup(key)) {
                    dequantize_row(t, cached, dst);
                    stat_hits++;
                    continue;
                }
                stat_misses++;
                const uint64_t byte_off    = t.file_off + (uint64_t) row_id * (uint64_t) t.row_bytes;
                const uint64_t aligned_off = byte_off & ~kPageMask;
                const uint64_t aligned_end = (byte_off + (uint64_t) t.row_bytes + kPageMask) & ~kPageMask;
                miss_refs.push_back({(uint32_t) tidx, row_id, ri, (uint32_t) j, byte_off, aligned_off, aligned_end});
            }
        }

        if (miss_refs.empty()) {
            return true;
        }

        // Phase 2: Sort by (fd, byte_off) to deduplicate identical rows and coalesce overlapping pages.
        std::sort(miss_refs.begin(), miss_refs.end(), [&](const MissRef & a, const MissRef & b) {
            const uint32_t fa = (uint32_t) tables[a.table_idx].fd_idx;
            const uint32_t fb = (uint32_t) tables[b.table_idx].fd_idx;
            if (fa != fb) return fa < fb;
            if (a.byte_off != b.byte_off) return a.byte_off < b.byte_off;
            if (a.table_idx != b.table_idx) return a.table_idx < b.table_idx;
            return a.row_id < b.row_id;
        });

        for (uint32_t i = 0; i < (uint32_t) miss_refs.size(); ) {
            const MissRef & m0 = miss_refs[i];
            const uint32_t fidx = (uint32_t) tables[m0.table_idx].fd_idx;
            uint64_t off = m0.aligned_off;
            uint64_t end = m0.aligned_end;
            uint32_t j = i + 1;
            while (j < (uint32_t) miss_refs.size()) {
                const MissRef & mj = miss_refs[j];
                if ((uint32_t) tables[mj.table_idx].fd_idx != fidx) break;
                if (mj.aligned_off >= end) break; // disjoint pages
                const uint64_t merged_end = std::max(end, mj.aligned_end);
                if (merged_end - off > slot_bytes) break;
                end = merged_end;
                j++;
            }
            io_ops.push_back({fidx, off, (uint32_t) (end - off), i, j - i});
            i = j;
        }

        // Phase 3: Dispatch all coalesced O_DIRECT reads in QD-sized io_uring batches.
        const uint32_t n_ops = (uint32_t) io_ops.size();
        for (uint32_t base = 0; base < n_ops; base += qd) {
            const uint32_t count = std::min(qd, n_ops - base);
            stat_io_batches++;
            stat_io_reads += count;

#if defined(LLAMA_HAS_LIBURING)
            if (has_uring) {
                uint32_t submitted = 0;
                for (uint32_t s = 0; s < count; ++s) {
                    struct io_uring_sqe * sqe = io_uring_get_sqe(&ring);
                    if (!sqe) {
                        break;
                    }
                    const IoOp & op = io_ops[base + s];
                    uint8_t * buf = scratch + (size_t) s * slot_bytes;
                    const int fd_arg = has_fixed_files ? (int) op.fd_idx : files[op.fd_idx].fd;
                    if (has_fixed_buffers) {
                        io_uring_prep_read_fixed(sqe, fd_arg, buf, op.rd_len, (uint64_t) op.aligned_off, 0);
                    } else {
                        io_uring_prep_read(sqe, fd_arg, buf, op.rd_len, (uint64_t) op.aligned_off);
                    }
                    if (has_fixed_files) {
                        sqe->flags |= IOSQE_FIXED_FILE;
                    }
                    io_uring_sqe_set_data64(sqe, (uint64_t) s);
                    submitted++;
                }

                // Single syscall for all pending reads in this batch (all L1 & L14 lookups at token start).
                uint32_t done = 0;
                uint32_t total_submitted = 0;
                while (total_submitted < submitted) {
                    const int sret = io_uring_submit(&ring);
                    if (sret == -EINTR) continue;
                    if (sret <= 0) {
                        submitted = total_submitted;
                        break;
                    }
                    total_submitted += (uint32_t) sret;
                }

                uint8_t op_done[kDefaultQd] = {};
                while (done < submitted) {
                    struct io_uring_cqe * cqe = nullptr;
                    int wret = io_uring_wait_cqe(&ring, &cqe);
                    if (wret == -EINTR) continue;
                    if (wret < 0 || !cqe) {
                        break;
                    }
                    const uint32_t s = (uint32_t) io_uring_cqe_get_data64(cqe);
                    ssize_t res = (ssize_t) cqe->res;
                    io_uring_cqe_seen(&ring, cqe);
                    done++;
                    if (s < kDefaultQd) op_done[s] = 1;

                    const IoOp & op = io_ops[base + s];
                    uint8_t * buf = scratch + (size_t) s * slot_bytes;
                    if (res < 0) {
                        // Retry via synchronous pread if io_uring CQE reported an error.
                        res = execute_pread_fallback(op, buf);
                    }
                    if (res > 0) stat_io_bytes += (uint64_t) res;
                    complete_op(op, buf, res, reqs);
                }

                // Complete any un-submitted or un-reaped ops via pread.
                for (uint32_t s = 0; s < count; ++s) {
                    if (s < kDefaultQd && op_done[s]) continue;
                    const IoOp & op = io_ops[base + s];
                    uint8_t * buf = scratch + (size_t) s * slot_bytes;
                    const ssize_t res = execute_pread_fallback(op, buf);
                    if (res > 0) stat_io_bytes += (uint64_t) res;
                    complete_op(op, buf, res, reqs);
                }
                continue;
            }
#endif
            // Non-liburing O_DIRECT pread fallback.
            for (uint32_t s = 0; s < count; ++s) {
                const IoOp & op = io_ops[base + s];
                uint8_t * buf = scratch + (size_t) s * slot_bytes;
                const ssize_t res = execute_pread_fallback(op, buf);
                if (res > 0) stat_io_bytes += (uint64_t) res;
                complete_op(op, buf, res, reqs);
            }
        }

        return true;
#endif
    }
};

llama_engram_io::llama_engram_io() : pimpl(std::make_unique<impl>()) {}
llama_engram_io::~llama_engram_io() = default;

bool llama_engram_io::register_layer(int eg, const ggml_tensor * tensor, const char * path, uint64_t file_off) {
    return pimpl->register_layer(eg, tensor, path, file_off);
}

bool llama_engram_io::init() {
    return pimpl->init();
}

bool llama_engram_io::is_enabled() const {
    return pimpl->enabled;
}

bool llama_engram_io::has_layer(int eg) const {
    return pimpl->enabled && eg >= 0 && (size_t) eg < pimpl->eg_to_table.size() && pimpl->eg_to_table[(size_t) eg] >= 0;
}

bool llama_engram_io::fetch_layers(const std::vector<layer_request> & reqs) {
    return pimpl->fetch_layers(reqs);
}
