// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <optional>
#include <climits>
#include <vector>
#include <thread>
#include <atomic>

#include "common/common_types.h"

#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;
class Scheduler;

struct StagingBufferRef {
    VkBuffer buffer;
    VkDeviceAddress device_address;
    VkDeviceSize offset;
    std::span<u8> mapped_span;
    MemoryUsage usage;
    u32 log2_level;
    u64 index;
};

class StagingBufferPool {
public:
    static constexpr size_t NUM_SYNCS = 16;

    explicit StagingBufferPool(const Device& device, MemoryAllocator& memory_allocator,
                               Scheduler& scheduler);
    ~StagingBufferPool();

    StagingBufferRef Request(size_t size, MemoryUsage usage, bool deferred = false);

    /// Upload staging in host-cached memory (MemoryUsage::Download), for data the CPU writes with
    /// file reads and then reads back, where write-combined memory is slow: a slice of a ring
    /// buffer made on first use, reused once the GPU is done with the work recorded with it.
    /// Nothing when the ring has no free room or the size is over half of it (the caller then
    /// uses ordinary upload staging). Valid for the current tick only.
    std::optional<StagingBufferRef> RequestCachedUpload(size_t size);
    void FreeDeferred(StagingBufferRef& ref);
    /// The running title (any thread, at load): the next TickFrame reserves the large upload
    /// buffers its earlier sessions used (upload_reserve), and the pool's destructor saves this
    /// session's peaks for it.
    void SetUploadProfileTitle(u64 title_id) noexcept {
        pending_profile_title.store(title_id, std::memory_order_release);
    }

    [[nodiscard]] VkBuffer StreamBuf() const noexcept {
        return *stream_buffer;
    }

    void TickFrame();

private:
    struct StreamBufferCommit {
        size_t upper_bound;
        u64 tick;
    };

    struct StagingBuffer {
        vk::Buffer buffer;
        VkDeviceAddress device_address;
        std::span<u8> mapped_span;
        MemoryUsage usage;
        u32 log2_level;
        u64 index;
        u64 tick = 0;
        bool deferred{};

        StagingBufferRef Ref() const noexcept {
            return {
                .buffer = *buffer,
                .device_address = device_address,
                .offset = 0,
                .mapped_span = mapped_span,
                .usage = usage,
                .log2_level = log2_level,
                .index = index,
            };
        }
    };

    struct StagingBuffers {
        std::vector<StagingBuffer> entries;
        size_t delete_index = 0;
        size_t iterate_index = 0;
    };

    static constexpr size_t NUM_LEVELS = sizeof(size_t) * CHAR_BIT;
    using StagingBuffersCache = std::array<StagingBuffers, NUM_LEVELS>;

    StagingBufferRef GetStreamBuffer(size_t size);

    /// RequestCachedUpload's ring: the stream buffer's scheme on a buffer of its own.
    struct CachedRing {
        vk::Buffer buffer;
        VkDeviceAddress address{};
        std::span<u8> pointer;
        size_t size = 0;
        size_t region_size = 0;
        size_t iterator = 0;
        size_t used_iterator = 0;
        size_t free_iterator = 0;
        std::array<u64, NUM_SYNCS> sync_ticks{};
    };
    std::optional<StagingBufferRef> GetCachedRingSlice(size_t size);
    bool AreCachedRingRegionsActive(size_t region_begin, size_t region_end) const;

    bool AreRegionsActive(size_t region_begin, size_t region_end) const;

    StagingBufferRef GetStagingBuffer(size_t size, MemoryUsage usage, bool deferred = false);

    std::optional<StagingBufferRef> TryGetReservedBuffer(size_t size, MemoryUsage usage,
                                                         bool deferred);

    StagingBufferRef CreateStagingBuffer(size_t size, MemoryUsage usage, bool deferred);

    StagingBuffersCache& GetCache(MemoryUsage usage);

    void ReleaseCache(MemoryUsage usage);

    void ReleaseLevel(StagingBuffersCache& cache, size_t log2);

    /// Upload buffers kept while free, up to this many bytes (ReleaseCache); also the most
    /// upload_reserve takes.
    static constexpr u64 UPLOAD_RETAIN_BYTES = 256ULL << 20;
    /// Smallest retained (and profiled) upload buffer: 4 MiB.
    static constexpr size_t UPLOAD_RETAIN_MIN_LOG2 = 22;
    /// Makes upload_reserve from the title's profile (TickFrame, once a title is set).
    void ReserveUploadBuffers(u64 title_id);
    /// Writes the title's profile when it changed: per size, the most of these buffers any
    /// session had. From TickFrame a while after the peaks last grew (a session that crashes or
    /// is killed keeps what it learned), and at destruction.
    void SaveUploadProfile();
    size_t Region(size_t iter) const noexcept {
        return iter / region_size;
    }

    const Device& device;
    MemoryAllocator& memory_allocator;
    Scheduler& scheduler;

    vk::Buffer stream_buffer;
    VkDeviceAddress stream_buffer_address{};
    std::span<u8> stream_pointer;
    VkDeviceSize stream_buffer_size;
    VkDeviceSize region_size;

    size_t iterator = 0;
    size_t used_iterator = 0;
    size_t free_iterator = 0;
    std::array<u64, NUM_SYNCS> sync_ticks{};

    std::optional<CachedRing> cached_ring;
    bool cached_ring_failed = false;

    StagingBuffersCache device_local_cache;
    StagingBuffersCache upload_cache;
    StagingBuffersCache download_cache;

    size_t current_delete_level = 0;

    /// Upload buffers made when a title starts, in the sizes and numbers its large uploads (an
    /// area's textures) took in earlier sessions (its profile, CacheDir/upload/<title>.txt), and
    /// written once on prefault_thread: a buffer's first writes fault its pages in (about 2.5x
    /// the cost of later writes), so the first large upload doesn't pay that on the GPU thread.
    /// Kept busy (deferred) until written, then freed into the pool by TickFrame, where they are
    /// retained buffers like any other (released past UPLOAD_RETAIN_BYTES of free ones).
    std::vector<StagingBufferRef> upload_reserve;
    std::atomic<u64> pending_profile_title{};
    u64 profile_title = 0;
    /// Per size (log2), the most upload buffers there were: this session's, merged with the
    /// profile's when it is loaded.
    std::array<u32, NUM_LEVELS> upload_peaks{};
    std::array<u32, NUM_LEVELS> loaded_profile{}; ///< then as last saved
    u64 frames = 0;
    u64 peaks_grew_frame = 0; ///< 0: saved since
    std::atomic_bool upload_reserve_written{};
    std::jthread prefault_thread;
    u64 buffer_index = 0;
    u64 unique_ids{};
};

} // namespace Vulkan
