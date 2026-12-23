#include "streamwork/runtime.hpp"

#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace streamwork {

namespace {

constexpr size_t kDirectAlign = 4096;

void* aligned_alloc_bytes(size_t alignment, size_t bytes) {
    void* ptr = nullptr;
    if (posix_memalign(&ptr, alignment, std::max(bytes, alignment)) != 0) {
        return nullptr;
    }
    return ptr;
}

}  // namespace

// -------------------- DeviceContext --------------------

DeviceContext::~DeviceContext() {
    shutdown();
}

Status DeviceContext::initialize(int rank, int world_size, uint64_t host_pinned_budget_bytes) {
    if (initialized_) return Status::Ok;

    facts_ = {};
    facts_.rank = rank;
    facts_.world_size = world_size;
    facts_.host_pinned_budget_bytes = host_pinned_budget_bytes;

    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        return Status::Unsupported;
    }
    if (rank < 0 || rank >= count) {
        return Status::InvalidArg;
    }
    if (cudaSetDevice(rank) != cudaSuccess) {
        return Status::DeviceError;
    }

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, rank);
    facts_.device_count = count;
    facts_.sm_major = prop.major;
    facts_.sm_minor = prop.minor;
    facts_.vram_bytes = static_cast<uint64_t>(prop.totalGlobalMem);

    int p2p_ok = 1;
    for (int peer = 0; peer < world_size && peer < count; ++peer) {
        if (peer == rank) continue;
        int can_access = 0;
        if (cudaDeviceCanAccessPeer(&can_access, rank, peer) != cudaSuccess || !can_access) {
            p2p_ok = 0;
            break;
        }
        cudaError_t err = cudaDeviceEnablePeerAccess(peer, 0);
        if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
            p2p_ok = 0;
            break;
        }
    }
    facts_.p2p_available = p2p_ok;

    cudaStream_t cs = nullptr, h2d = nullptr, d2h = nullptr, coll = nullptr;
    if (cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&h2d, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&d2h, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&coll, cudaStreamNonBlocking) != cudaSuccess) {
        return Status::DeviceError;
    }
    streams_.compute_stream = cs;
    streams_.h2d_stream = h2d;
    streams_.d2h_stream = d2h;
    streams_.collective_stream = coll;
    initialized_ = true;
    return Status::Ok;
}

void DeviceContext::shutdown() {
    if (!initialized_) return;
    if (streams_.compute_stream) cudaStreamDestroy(static_cast<cudaStream_t>(streams_.compute_stream));
    if (streams_.h2d_stream) cudaStreamDestroy(static_cast<cudaStream_t>(streams_.h2d_stream));
    if (streams_.d2h_stream) cudaStreamDestroy(static_cast<cudaStream_t>(streams_.d2h_stream));
    if (streams_.collective_stream) cudaStreamDestroy(static_cast<cudaStream_t>(streams_.collective_stream));
    streams_ = {};
    initialized_ = false;
}

Status DeviceContext::memcpy_h2d_async(void* dst_dev, const void* src_host, size_t bytes, void* stream) {
    if (!dst_dev || !src_host) return Status::InvalidArg;
    cudaError_t err = cudaMemcpyAsync(dst_dev, src_host, bytes, cudaMemcpyHostToDevice,
                                      static_cast<cudaStream_t>(stream));
    return err == cudaSuccess ? Status::Ok : Status::DeviceError;
}

Status DeviceContext::memcpy_d2h_async(void* dst_host, const void* src_dev, size_t bytes, void* stream) {
    if (!dst_host || !src_dev) return Status::InvalidArg;
    cudaError_t err = cudaMemcpyAsync(dst_host, src_dev, bytes, cudaMemcpyDeviceToHost,
                                      static_cast<cudaStream_t>(stream));
    return err == cudaSuccess ? Status::Ok : Status::DeviceError;
}

Status DeviceContext::sync_stream(void* stream) {
    return cudaStreamSynchronize(static_cast<cudaStream_t>(stream)) == cudaSuccess
               ? Status::Ok
               : Status::DeviceError;
}

void* DeviceContext::create_event() {
    cudaEvent_t ev = nullptr;
    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) return nullptr;
    return ev;
}

void DeviceContext::destroy_event(void* event) {
    if (event) cudaEventDestroy(static_cast<cudaEvent_t>(event));
}

Status DeviceContext::record_event(void* event, void* stream) {
    if (!event) return Status::InvalidArg;
    return cudaEventRecord(static_cast<cudaEvent_t>(event), static_cast<cudaStream_t>(stream)) == cudaSuccess
               ? Status::Ok
               : Status::DeviceError;
}

Status DeviceContext::wait_event(void* stream, void* event) {
    if (!event) return Status::InvalidArg;
    return cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), static_cast<cudaEvent_t>(event), 0) == cudaSuccess
               ? Status::Ok
               : Status::DeviceError;
}

void DeviceContext::set_vram_budget(uint64_t budget_bytes) {
    std::lock_guard<std::mutex> lk(vram_mu_);
    vram_budget_bytes_ = budget_bytes;
}

uint64_t DeviceContext::vram_allocated_bytes() const {
    std::lock_guard<std::mutex> lk(vram_mu_);
    return vram_allocated_bytes_;
}

uint64_t DeviceContext::vram_peak_bytes() const {
    std::lock_guard<std::mutex> lk(vram_mu_);
    return vram_peak_bytes_;
}

Status DeviceContext::vram_alloc(void** ptr, size_t bytes) {
    if (!ptr) return Status::InvalidArg;
    *ptr = nullptr;
    if (bytes == 0) return Status::Ok;
    std::lock_guard<std::mutex> lk(vram_mu_);
    if (vram_budget_bytes_ > 0 && vram_allocated_bytes_ + bytes > vram_budget_bytes_) {
        return Status::OutOfMemory;
    }
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return Status::OutOfMemory;
    vram_allocs_[p] = bytes;
    vram_allocated_bytes_ += bytes;
    if (vram_allocated_bytes_ > vram_peak_bytes_) vram_peak_bytes_ = vram_allocated_bytes_;
    *ptr = p;
    return Status::Ok;
}

void DeviceContext::vram_free(void* ptr) {
    if (!ptr) return;
    std::lock_guard<std::mutex> lk(vram_mu_);
    auto it = vram_allocs_.find(ptr);
    if (it != vram_allocs_.end()) {
        vram_allocated_bytes_ -= it->second;
        vram_allocs_.erase(it);
    }
    cudaFree(ptr);
}

// -------------------- PinnedHostPool --------------------

PinnedHostPool::PinnedHostPool(size_t budget_bytes) : budget_bytes_(budget_bytes) {}

PinnedHostPool::~PinnedHostPool() {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& b : lru_) free_pinned(b.ptr);
    lru_.clear();
    index_.clear();
    used_bytes_ = 0;
}

void* PinnedHostPool::alloc_pinned(size_t bytes) {
    void* ptr = nullptr;
    return (cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault) == cudaSuccess) ? ptr : nullptr;
}

void PinnedHostPool::free_pinned(void* ptr) {
    if (ptr) cudaFreeHost(ptr);
}

bool PinnedHostPool::evict_until(size_t needed_bytes) {
    if (needed_bytes > budget_bytes_) return false;
    while (used_bytes_ + needed_bytes > budget_bytes_) {
        bool evicted_any = false;
        for (auto it = lru_.rbegin(); it != lru_.rend(); ++it) {
            if (!it->pinned_active) {
                auto fwd = std::next(it).base();
                used_bytes_ -= fwd->bytes;
                free_pinned(fwd->ptr);
                index_.erase(fwd->key);
                lru_.erase(fwd);
                ++evictions_;
                evicted_any = true;
                break;
            }
        }
        if (!evicted_any) return false;
    }
    return true;
}

void* PinnedHostPool::acquire(const std::string& key, size_t bytes, bool lock_active) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = index_.find(key);
    if (it != index_.end()) {
        lru_.splice(lru_.begin(), lru_, it->second);
        it->second->pinned_active = it->second->pinned_active || lock_active;
        return it->second->ptr;
    }
    if (!evict_until(bytes)) return nullptr;
    void* ptr = alloc_pinned(bytes);
    if (!ptr) return nullptr;
    lru_.push_front(Block{key, ptr, bytes, lock_active});
    index_[key] = lru_.begin();
    used_bytes_ += bytes;
    return ptr;
}

void PinnedHostPool::set_active(const std::string& key, bool active) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = index_.find(key);
    if (it != index_.end()) it->second->pinned_active = active;
}

void PinnedHostPool::release(const std::string& key) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = index_.find(key);
    if (it == index_.end()) return;
    used_bytes_ -= it->second->bytes;
    free_pinned(it->second->ptr);
    lru_.erase(it->second);
    index_.erase(it);
}

// -------------------- ExpertStreamingCache --------------------

ExpertStreamingCache::ExpertStreamingCache(DeviceContext* ctx, size_t vram_slot_count, size_t expert_bytes)
    : ctx_(ctx), max_slots_(vram_slot_count), expert_bytes_(expert_bytes) {
    free_dev_slots_.reserve(vram_slot_count);
    for (size_t i = 0; i < vram_slot_count; ++i) {
        void* p = alloc_device_slot(expert_bytes);
        if (p) {
            free_dev_slots_.push_back(FreeSlot{p, ctx_->create_event(), ctx_->create_event()});
        }
    }
}

ExpertStreamingCache::~ExpertStreamingCache() {
    for (auto& s : lru_) {
        ctx_->destroy_event(s.ready_event);
        ctx_->destroy_event(s.consumed_event);
        free_device_slot(s.dev_ptr);
    }
    for (auto& fs : free_dev_slots_) {
        ctx_->destroy_event(fs.ready_event);
        ctx_->destroy_event(fs.consumed_event);
        free_device_slot(fs.dev_ptr);
    }
}

void* ExpertStreamingCache::alloc_device_slot(size_t bytes) {
    void* ptr = nullptr;
    return (cudaMalloc(&ptr, bytes) == cudaSuccess) ? ptr : nullptr;
}

void ExpertStreamingCache::free_device_slot(void* ptr) {
    if (ptr) cudaFree(ptr);
}

void ExpertStreamingCache::register_host_expert(uint32_t layer_id, uint32_t expert_id, const void* host_ptr) {
    host_sources_[ExpertKey{layer_id, expert_id}] = host_ptr;
}

void* ExpertStreamingCache::fetch_expert_async(uint32_t layer_id, uint32_t expert_id) {
    ExpertKey key{layer_id, expert_id};
    auto it = resident_.find(key);
    if (it != resident_.end()) {
        ++stats_.hits;
        it->second->heat++;
        lru_.splice(lru_.begin(), lru_, it->second);
        return it->second->dev_ptr;
    }

    auto src_it = host_sources_.find(key);
    if (src_it == host_sources_.end() || !src_it->second) return nullptr;

    ++stats_.misses;
    FreeSlot slot_res{};
    bool wait_consumed = false;
    if (!free_dev_slots_.empty()) {
        slot_res = free_dev_slots_.back();
        free_dev_slots_.pop_back();
    } else if (!lru_.empty()) {
        auto victim = std::prev(lru_.end());
        slot_res = {victim->dev_ptr, victim->ready_event, victim->consumed_event};
        wait_consumed = victim->has_compute_use;
        resident_.erase(victim->key);
        lru_.erase(victim);
        ++stats_.evictions;
    } else {
        return nullptr;
    }

    if (wait_consumed && slot_res.consumed_event) {
        ctx_->wait_event(ctx_->streams().h2d_stream, slot_res.consumed_event);
        ++stats_.event_waits;
    }

    if (!ok(ctx_->memcpy_h2d_async(slot_res.dev_ptr, src_it->second, expert_bytes_, ctx_->streams().h2d_stream))) {
        free_dev_slots_.push_back(slot_res);
        return nullptr;
    }
    if (slot_res.ready_event) ctx_->record_event(slot_res.ready_event, ctx_->streams().h2d_stream);

    stats_.pcie_bytes_transferred += expert_bytes_;
    lru_.push_front(Slot{key, slot_res.dev_ptr, slot_res.ready_event, slot_res.consumed_event, 1, true, false});
    resident_[key] = lru_.begin();
    return slot_res.dev_ptr;
}

void ExpertStreamingCache::prefetch_experts(uint32_t layer_id, const std::vector<uint32_t>& expert_ids) {
    for (uint32_t eid : expert_ids) fetch_expert_async(layer_id, eid);
}

Status ExpertStreamingCache::wait_expert_ready(uint32_t layer_id, uint32_t expert_id, void* compute_stream) {
    auto it = resident_.find(ExpertKey{layer_id, expert_id});
    if (it == resident_.end()) return Status::NotFound;
    if (it->second->has_pending_h2d && it->second->ready_event) {
        Status st = ctx_->wait_event(compute_stream, it->second->ready_event);
        if (!ok(st)) return st;
        it->second->has_pending_h2d = false;
        ++stats_.event_waits;
    }
    return Status::Ok;
}

Status ExpertStreamingCache::mark_expert_consumed(uint32_t layer_id, uint32_t expert_id, void* compute_stream) {
    auto it = resident_.find(ExpertKey{layer_id, expert_id});
    if (it == resident_.end()) return Status::NotFound;
    if (it->second->consumed_event) {
        Status st = ctx_->record_event(it->second->consumed_event, compute_stream);
        if (!ok(st)) return st;
        it->second->has_compute_use = true;
    }
    return Status::Ok;
}

size_t ExpertStreamingCache::shrink_slots(size_t target_slots) {
    size_t released = 0;
    while (free_dev_slots_.size() + lru_.size() > target_slots) {
        if (!free_dev_slots_.empty()) {
            FreeSlot fs = free_dev_slots_.back();
            free_dev_slots_.pop_back();
            ctx_->destroy_event(fs.ready_event);
            ctx_->destroy_event(fs.consumed_event);
            free_device_slot(fs.dev_ptr);
            ++released;
        } else if (!lru_.empty()) {
            auto victim = std::prev(lru_.end());
            if (victim->has_compute_use) ctx_->sync_stream(ctx_->streams().compute_stream);
            ctx_->destroy_event(victim->ready_event);
            ctx_->destroy_event(victim->consumed_event);
            free_device_slot(victim->dev_ptr);
            resident_.erase(victim->key);
            lru_.erase(victim);
            ++stats_.evictions;
            ++released;
        } else {
            break;
        }
    }
    max_slots_ = std::min(max_slots_, target_slots);
    return released;
}

// -------------------- HostStreamedKVCache --------------------

HostStreamedKVCache::HostStreamedKVCache(DeviceContext* ctx,
                                         PinnedHostPool* host_pool,
                                         size_t block_tokens,
                                         size_t bytes_per_token,
                                         size_t vram_sink_blocks,
                                         size_t vram_tail_blocks)
    : ctx_(ctx),
      host_pool_(host_pool),
      block_tokens_(block_tokens),
      bytes_per_token_(bytes_per_token),
      sink_blocks_(vram_sink_blocks),
      tail_blocks_(vram_tail_blocks),
      h2d_done_event_(ctx ? ctx->create_event() : nullptr) {}

HostStreamedKVCache::~HostStreamedKVCache() {
    if (ctx_ && h2d_done_event_) {
        ctx_->destroy_event(h2d_done_event_);
        h2d_done_event_ = nullptr;
    }
    for (auto& kv : vram_blocks_) cudaFree(kv.second);
    for (auto& kv : host_blocks_) host_pool_->release("kv_blk_" + std::to_string(kv.first));
}

Status HostStreamedKVCache::append_block(uint32_t block_id, const void* block_data) {
    const size_t bytes = block_bytes();
    void* dev_ptr = nullptr;
    if (cudaMalloc(&dev_ptr, bytes) != cudaSuccess) return Status::OutOfMemory;

    Status st = ctx_->memcpy_h2d_async(dev_ptr, block_data, bytes, ctx_->streams().h2d_stream);
    if (!ok(st)) {
        cudaFree(dev_ptr);
        return st;
    }
    if (h2d_done_event_) ctx_->record_event(h2d_done_event_, ctx_->streams().h2d_stream);

    vram_blocks_[block_id] = dev_ptr;
    order_.push_back(block_id);

    if (order_.size() > sink_blocks_ + tail_blocks_) {
        size_t demote_idx = order_.size() - tail_blocks_ - 1;
        if (demote_idx >= sink_blocks_) {
            uint32_t victim_id = order_[demote_idx];
            auto vit = vram_blocks_.find(victim_id);
            if (vit != vram_blocks_.end()) {
                void* host_ptr = host_pool_->acquire("kv_blk_" + std::to_string(victim_id), bytes, true);
                if (!host_ptr) return Status::OutOfMemory;
                if (h2d_done_event_) ctx_->wait_event(ctx_->streams().d2h_stream, h2d_done_event_);
                ctx_->memcpy_d2h_async(host_ptr, vit->second, bytes, ctx_->streams().d2h_stream);
                ctx_->sync_stream(ctx_->streams().d2h_stream);
                cudaFree(vit->second);
                vram_blocks_.erase(vit);
                host_blocks_[victim_id] = host_ptr;
            }
        }
    }
    return Status::Ok;
}

Status HostStreamedKVCache::gather_blocks_to_vram(const std::vector<uint32_t>& selected_block_ids,
                                                  void* staging_vram_out,
                                                  size_t* out_pcie_fetches) {
    const size_t bytes = block_bytes();
    size_t fetches = 0;
    auto* dst_base = static_cast<uint8_t*>(staging_vram_out);

    for (size_t i = 0; i < selected_block_ids.size(); ++i) {
        uint32_t bid = selected_block_ids[i];
        void* dst = dst_base + i * bytes;
        auto vit = vram_blocks_.find(bid);
        if (vit != vram_blocks_.end()) {
            cudaMemcpyAsync(dst, vit->second, bytes, cudaMemcpyDeviceToDevice,
                            static_cast<cudaStream_t>(ctx_->streams().compute_stream));
            continue;
        }
        auto hit = host_blocks_.find(bid);
        if (hit != host_blocks_.end()) {
            Status st = ctx_->memcpy_h2d_async(dst, hit->second, bytes, ctx_->streams().h2d_stream);
            if (!ok(st)) return st;
            ++fetches;
            continue;
        }
        return Status::InvalidArg;
    }

    if (fetches > 0 && h2d_done_event_) {
        Status st = ctx_->record_event(h2d_done_event_, ctx_->streams().h2d_stream);
        if (!ok(st)) return st;
        st = ctx_->wait_event(ctx_->streams().compute_stream, h2d_done_event_);
        if (!ok(st)) return st;
    }

    if (out_pcie_fetches) *out_pcie_fetches = fetches;
    return Status::Ok;
}

// -------------------- DirectIOReader --------------------

DirectIOReader::~DirectIOReader() {
    close();
}

Status DirectIOReader::open(const std::string& path) {
    close();
#ifdef O_DIRECT
    fd_ = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd_ >= 0) {
        direct_mode_ = true;
    } else {
        fd_ = ::open(path.c_str(), O_RDONLY);
        direct_mode_ = false;
    }
#else
    fd_ = ::open(path.c_str(), O_RDONLY);
    direct_mode_ = false;
#endif
    if (fd_ < 0) return Status::IoError;

    struct stat st{};
    if (::fstat(fd_, &st) != 0) {
        close();
        return Status::IoError;
    }
    file_size_ = static_cast<uint64_t>(st.st_size);
    return Status::Ok;
}

void DirectIOReader::close() {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    file_size_ = 0;
    direct_mode_ = false;
}

Status DirectIOReader::read_at(uint64_t offset, void* dst_buf, size_t bytes) const {
    if (fd_ < 0 || !dst_buf || offset + bytes > file_size_) return Status::InvalidArg;
    if (bytes == 0) return Status::Ok;

    const uint64_t aligned_off = (offset / kDirectAlign) * kDirectAlign;
    const size_t head_pad = static_cast<size_t>(offset - aligned_off);
    const size_t total_needed = head_pad + bytes;
    const size_t aligned_len = ((total_needed + kDirectAlign - 1) / kDirectAlign) * kDirectAlign;

    void* bounce = aligned_alloc_bytes(kDirectAlign, aligned_len);
    if (!bounce) return Status::OutOfMemory;

    size_t read_total = 0;
    while (read_total < total_needed) {
        ssize_t n = ::pread(fd_, static_cast<uint8_t*>(bounce) + read_total,
                            aligned_len - read_total,
                            static_cast<off_t>(aligned_off + read_total));
        if (n <= 0) {
            std::free(bounce);
            return Status::IoError;
        }
        read_total += static_cast<size_t>(n);
        if (aligned_off + read_total >= file_size_) break;
    }

    std::memcpy(dst_buf, static_cast<uint8_t*>(bounce) + head_pad, bytes);
    std::free(bounce);
    return Status::Ok;
}

}  // namespace streamwork
