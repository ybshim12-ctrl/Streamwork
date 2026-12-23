#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "streamwork/types.hpp"

namespace streamwork {

struct DeviceFacts {
    int32_t  device_count = 0;
    int32_t  rank = 0;
    int32_t  world_size = 1;
    int32_t  p2p_available = 0;
    int32_t  sm_major = 0;
    int32_t  sm_minor = 0;
    uint64_t vram_bytes = 0;
    uint64_t host_pinned_budget_bytes = 0;
};

struct StreamSet {
    void* compute_stream = nullptr;
    void* h2d_stream = nullptr;
    void* d2h_stream = nullptr;
    void* collective_stream = nullptr;
};

class DeviceContext {
public:
    DeviceContext() = default;
    ~DeviceContext();

    DeviceContext(const DeviceContext&) = delete;
    DeviceContext& operator=(const DeviceContext&) = delete;

    Status initialize(int rank, int world_size, uint64_t host_pinned_budget_bytes);
    void shutdown();

    const DeviceFacts& facts() const { return facts_; }
    const StreamSet& streams() const { return streams_; }
    bool is_initialized() const { return initialized_; }

    Status memcpy_h2d_async(void* dst_dev, const void* src_host, size_t bytes, void* stream);
    Status memcpy_d2h_async(void* dst_host, const void* src_dev, size_t bytes, void* stream);
    Status sync_stream(void* stream);

    void* create_event();
    void destroy_event(void* event);
    Status record_event(void* event, void* stream);
    Status wait_event(void* stream, void* event);

    // Hard VRAM budget enforcement (0 = unlimited)
    void set_vram_budget(uint64_t budget_bytes);
    uint64_t vram_budget_bytes() const { return vram_budget_bytes_; }
    uint64_t vram_allocated_bytes() const;
    uint64_t vram_peak_bytes() const;
    Status vram_alloc(void** ptr, size_t bytes);
    void vram_free(void* ptr);

private:
    bool initialized_ = false;
    DeviceFacts facts_{};
    StreamSet streams_{};
    uint64_t vram_budget_bytes_ = 0;
    uint64_t vram_allocated_bytes_ = 0;
    uint64_t vram_peak_bytes_ = 0;
    mutable std::mutex vram_mu_;
    std::unordered_map<void*, size_t> vram_allocs_;
};

class PinnedHostPool {
public:
    struct Block {
        std::string key;
        void* ptr = nullptr;
        size_t bytes = 0;
        bool pinned_active = false;
    };

    explicit PinnedHostPool(size_t budget_bytes);
    ~PinnedHostPool();

    PinnedHostPool(const PinnedHostPool&) = delete;
    PinnedHostPool& operator=(const PinnedHostPool&) = delete;

    void* acquire(const std::string& key, size_t bytes, bool lock_active = false);
    void set_active(const std::string& key, bool active);
    void release(const std::string& key);

    size_t used_bytes() const { return used_bytes_; }
    size_t budget_bytes() const { return budget_bytes_; }
    size_t eviction_count() const { return evictions_; }

private:
    bool evict_until(size_t needed_bytes);
    static void* alloc_pinned(size_t bytes);
    static void free_pinned(void* ptr);

    size_t budget_bytes_ = 0;
    size_t used_bytes_ = 0;
    size_t evictions_ = 0;
    mutable std::mutex mu_;
    std::list<Block> lru_;
    std::unordered_map<std::string, std::list<Block>::iterator> index_;
};

class ExpertStreamingCache {
public:
    struct ExpertKey {
        uint32_t layer_id;
        uint32_t expert_id;
        bool operator==(const ExpertKey& o) const {
            return layer_id == o.layer_id && expert_id == o.expert_id;
        }
    };

    struct ExpertKeyHash {
        size_t operator()(const ExpertKey& k) const noexcept {
            return (static_cast<size_t>(k.layer_id) << 32) ^ k.expert_id;
        }
    };

    struct Stats {
        uint64_t hits = 0;
        uint64_t misses = 0;
        uint64_t pcie_bytes_transferred = 0;
        uint64_t evictions = 0;
        uint64_t event_waits = 0;
    };

    ExpertStreamingCache(DeviceContext* ctx, size_t vram_slot_count, size_t expert_bytes);
    ~ExpertStreamingCache();

    void register_host_expert(uint32_t layer_id, uint32_t expert_id, const void* host_ptr);
    void* fetch_expert_async(uint32_t layer_id, uint32_t expert_id);
    void prefetch_experts(uint32_t layer_id, const std::vector<uint32_t>& expert_ids);

    Status wait_expert_ready(uint32_t layer_id, uint32_t expert_id, void* compute_stream);
    Status mark_expert_consumed(uint32_t layer_id, uint32_t expert_id, void* compute_stream);
    size_t shrink_slots(size_t target_slots);

    Stats stats() const { return stats_; }
    size_t resident_count() const { return lru_.size(); }

private:
    struct FreeSlot {
        void* dev_ptr = nullptr;
        void* ready_event = nullptr;
        void* consumed_event = nullptr;
    };

    struct Slot {
        ExpertKey key;
        void* dev_ptr = nullptr;
        void* ready_event = nullptr;
        void* consumed_event = nullptr;
        uint64_t heat = 0;
        bool has_pending_h2d = false;
        bool has_compute_use = false;
    };

    void* alloc_device_slot(size_t bytes);
    void free_device_slot(void* ptr);

    DeviceContext* ctx_ = nullptr;
    size_t max_slots_ = 0;
    size_t expert_bytes_ = 0;
    std::vector<FreeSlot> free_dev_slots_;
    std::list<Slot> lru_;
    std::unordered_map<ExpertKey, std::list<Slot>::iterator, ExpertKeyHash> resident_;
    std::unordered_map<ExpertKey, const void*, ExpertKeyHash> host_sources_;
    Stats stats_{};
};

class HostStreamedKVCache {
public:
    HostStreamedKVCache(DeviceContext* ctx,
                        PinnedHostPool* host_pool,
                        size_t block_tokens,
                        size_t bytes_per_token,
                        size_t vram_sink_blocks,
                        size_t vram_tail_blocks);
    ~HostStreamedKVCache();

    Status append_block(uint32_t block_id, const void* block_data);
    Status gather_blocks_to_vram(const std::vector<uint32_t>& selected_block_ids,
                                 void* staging_vram_out,
                                 size_t* out_pcie_fetches);

    size_t vram_block_count() const { return vram_blocks_.size(); }
    size_t host_block_count() const { return host_blocks_.size(); }
    size_t block_bytes() const { return block_tokens_ * bytes_per_token_; }

private:
    DeviceContext* ctx_ = nullptr;
    PinnedHostPool* host_pool_ = nullptr;
    size_t block_tokens_ = 4;
    size_t bytes_per_token_ = 0;
    size_t sink_blocks_ = 1;
    size_t tail_blocks_ = 4;
    void* h2d_done_event_ = nullptr;

    std::vector<uint32_t> order_;
    std::unordered_map<uint32_t, void*> vram_blocks_;
    std::unordered_map<uint32_t, void*> host_blocks_;
};

class DirectIOReader {
public:
    DirectIOReader() = default;
    ~DirectIOReader();

    Status open(const std::string& path);
    void close();

    Status read_at(uint64_t offset, void* dst_buf, size_t bytes) const;
    uint64_t file_size() const { return file_size_; }
    bool is_direct() const { return direct_mode_; }

private:
    int fd_ = -1;
    uint64_t file_size_ = 0;
    bool direct_mode_ = false;
};

}  // namespace streamwork
