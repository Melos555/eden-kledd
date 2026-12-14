// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <format>

#include "common/alignment.h"
#include "common/assert.h"
#include "common/bit_util.h"
#include "common/common_types.h"
#include "common/fs/fs.h"
#include "common/fs/path_util.h"
#include "common/literals.h"
#include "common/logging.h"
#include "video_core/frame_diag.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {
namespace {

using namespace Common::Literals;

// Maximum potential alignment of a Vulkan buffer
constexpr VkDeviceSize MAX_ALIGNMENT = 256;

// Stream buffer size in bytes
// *NIX drivers are more sensitive to increased buffers for streaming.
// Windows ones however, can intake bigger buffers and generally do not OOM.
// - GTX 960 on Windows will not OOM with 256mib
// - GT 1030 on ^NIX will OOM with 256mib
#if defined(__FreeBSD__)
constexpr VkDeviceSize MAX_STREAM_BUFFER_SIZE = 128_MiB;
#else
constexpr VkDeviceSize MAX_STREAM_BUFFER_SIZE = 256_MiB;
#endif

size_t GetStreamBufferSize(const Device& device) {
    if (!device.HasDebuggingToolAttached()) {
        return MAX_STREAM_BUFFER_SIZE;
    }

    VkDeviceSize size{0};
    bool has_device_local_host_visible_heap{};
    ForEachDeviceLocalHostVisibleHeap(device, [&size, &has_device_local_host_visible_heap](
                                                  size_t index, VkMemoryHeap& heap) {
        has_device_local_host_visible_heap = true;
        size = (std::max)(size, heap.size);
    });
    if (has_device_local_host_visible_heap) {
        // If rebar is not supported, cut the max heap size to 40%. This will allow 2 captures to be
        // loaded at the same time in RenderDoc. If rebar is supported, this shouldn't be an issue
        // as the heap will be much larger.
        if (size <= MAX_STREAM_BUFFER_SIZE) {
            size = size * 40 / 100;
        }
    } else {
        size = MAX_STREAM_BUFFER_SIZE;
    }
    return (std::min)(Common::AlignUp(size, MAX_ALIGNMENT), MAX_STREAM_BUFFER_SIZE);
}
} // Anonymous namespace

StagingBufferPool::StagingBufferPool(const Device& device_, MemoryAllocator& memory_allocator_,
                                     Scheduler& scheduler_)
    : device{device_}, memory_allocator{memory_allocator_}, scheduler{scheduler_},
      stream_buffer_size{GetStreamBufferSize(device)}, region_size{stream_buffer_size /
                                                                   StagingBufferPool::NUM_SYNCS} {
    VkBufferCreateInfo stream_ci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .size = stream_buffer_size,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                 VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    if (device.IsExtTransformFeedbackSupported()) {
        stream_ci.usage |= VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT;
    }
    if (device.IsBufferDeviceAddressSupported()) {
        stream_ci.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    }
    stream_buffer = memory_allocator.CreateBuffer(stream_ci, MemoryUsage::Stream);
    if (device.HasDebuggingToolAttached()) {
        stream_buffer.SetObjectNameEXT("Stream Buffer");
    }
    if (device.IsBufferDeviceAddressSupported()) {
        stream_buffer_address = device.GetLogical().GetBufferDeviceAddress(*stream_buffer);
    }
    stream_pointer = stream_buffer.Mapped();
    ASSERT_MSG(!stream_pointer.empty(), "Stream buffer must be host visible!");
}

StagingBufferPool::~StagingBufferPool() {
    SaveUploadProfile();
}

namespace {
/// A title's upload profile: lines of "<log2 size> <count>" after a version line.
constexpr std::string_view UPLOAD_PROFILE_VERSION = "eden-upload-profile 1";

std::filesystem::path UploadProfilePath(u64 title_id) {
    return Common::FS::GetEdenPath(Common::FS::EdenPath::CacheDir) / "upload" /
           std::format("{:016X}.txt", title_id);
}
} // Anonymous namespace

void StagingBufferPool::ReserveUploadBuffers(u64 title_id) {
    profile_title = title_id;
    {
        std::ifstream file{UploadProfilePath(title_id)};
        std::string line;
        if (file && std::getline(file, line) && line == UPLOAD_PROFILE_VERSION) {
            u32 log2{};
            u32 count{};
            while (file >> log2 >> count) {
                if (log2 >= UPLOAD_RETAIN_MIN_LOG2 && log2 < NUM_LEVELS && count < 1024) {
                    loaded_profile[log2] = count;
                }
            }
        }
    }
    for (size_t log2 = 0; log2 < NUM_LEVELS; ++log2) {
        upload_peaks[log2] = (std::max)(upload_peaks[log2], loaded_profile[log2]);
    }
    if (std::getenv("EDEN_NO_UPLOAD_RESERVE") != nullptr) {
        return;
    }
    // Smallest first, within the retained budget (more would be released again): the sizes an
    // area's textures take come before a rare huge upload that would crowd them out.
    std::vector<std::span<u8>> spans;
    u64 bytes = 0;
    for (size_t log2 = UPLOAD_RETAIN_MIN_LOG2; log2 < NUM_LEVELS; ++log2) {
        const size_t have = upload_cache[log2].entries.size();
        for (u32 i = static_cast<u32>(have); i < loaded_profile[log2]; ++i) {
            const u64 size = u64{1} << log2;
            if (bytes + size > UPLOAD_RETAIN_BYTES) {
                break;
            }
            const StagingBufferRef ref = CreateStagingBuffer(size, MemoryUsage::Upload, true);
            if (ref.mapped_span.empty()) {
                continue;
            }
            bytes += size;
            upload_reserve.push_back(ref);
            spans.push_back(ref.mapped_span);
        }
    }
    if (spans.empty()) {
        LOG_INFO(Render_Vulkan, "Upload reserve for {:016X}: none (no large uploads profiled yet)",
                 title_id);
        return;
    }
    LOG_INFO(Render_Vulkan, "Upload reserve for {:016X}: {} buffers, {} MiB (profiled)", title_id,
             spans.size(), bytes >> 20);
    prefault_thread = std::jthread([this, spans = std::move(spans)] {
        for (const std::span<u8> span : spans) {
            std::memset(span.data(), 0, span.size());
        }
        upload_reserve_written.store(true, std::memory_order_release);
    });
}

StagingBufferRef StagingBufferPool::Request(size_t size, MemoryUsage usage, bool deferred) {
    if (!deferred && usage == MemoryUsage::Upload && size <= region_size) {
        return GetStreamBuffer(size);
    }
    return GetStagingBuffer(size, usage, deferred);
}

std::optional<StagingBufferRef> StagingBufferPool::RequestCachedUpload(size_t size) {
    return GetCachedRingSlice(size);
}

std::optional<StagingBufferRef> StagingBufferPool::GetCachedRingSlice(size_t size) {
    // Ring size: room for a burst of new textures in one frame (an MP4 cutscene start loads
    // ~150-180 MiB of BCn data in one frame), like the stream buffer's.
    constexpr size_t CACHED_RING_SIZE = MAX_STREAM_BUFFER_SIZE;
    if (cached_ring_failed || size == 0 || size > CACHED_RING_SIZE / 2) {
        return std::nullopt;
    }
    if (!cached_ring) {
        VkBufferCreateInfo ci{
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .size = CACHED_RING_SIZE,
            .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
        };
        CachedRing ring;
        // Filled by worker threads and submitted without a flush: host-coherent memory only.
        ring.buffer = memory_allocator.CreateCoherentBuffer(ci, MemoryUsage::Download);
        ring.pointer = ring.buffer.Mapped();
        if (ring.pointer.empty() || !ring.buffer.IsHostCoherent()) {
            cached_ring_failed = true;
            return std::nullopt;
        }
        if (device.HasDebuggingToolAttached()) {
            ring.buffer.SetObjectNameEXT("Cached Upload Ring");
        }
        ring.size = CACHED_RING_SIZE;
        ring.region_size = CACHED_RING_SIZE / NUM_SYNCS;
        cached_ring.emplace(std::move(ring));
    }
    CachedRing& ring = *cached_ring;
    const auto region = [&ring](size_t iter) { return iter / ring.region_size; };
    // The same scheme as GetStreamBuffer: regions handed out since the last call are stamped
    // with the current tick, and a region is reused once the GPU has passed its tick.
    if (AreCachedRingRegionsActive(region(ring.free_iterator) + 1,
                                   (std::min)(region(ring.iterator + size) + 1, NUM_SYNCS))) {
        return std::nullopt;
    }
    const u64 current_tick = scheduler.CurrentTick();
    std::fill(ring.sync_ticks.begin() + region(ring.used_iterator),
              ring.sync_ticks.begin() + region(ring.iterator), current_tick);
    ring.used_iterator = ring.iterator;
    ring.free_iterator = (std::max)(ring.free_iterator, ring.iterator + size);
    if (ring.iterator + size >= ring.size) {
        // The start must be free before the cursors move there (as GetStreamBuffer).
        if (AreCachedRingRegionsActive(0, region(size) + 1)) {
            return std::nullopt;
        }
        std::fill(ring.sync_ticks.begin() + region(ring.used_iterator), ring.sync_ticks.end(),
                  current_tick);
        ring.used_iterator = 0;
        ring.iterator = 0;
        ring.free_iterator = size;
    }
    const size_t offset = ring.iterator;
    ring.iterator = Common::AlignUp(ring.iterator + size, MAX_ALIGNMENT);
    return StagingBufferRef{
        .buffer = *ring.buffer,
        .device_address = ring.address,
        .offset = static_cast<VkDeviceSize>(offset),
        .mapped_span = ring.pointer.subspan(offset, size),
        .usage{},
        .log2_level{},
        .index{},
    };
}

bool StagingBufferPool::AreCachedRingRegionsActive(size_t region_begin, size_t region_end) const {
    const u64 gpu_tick = scheduler.GetMasterSemaphore().KnownGpuTick();
    return std::any_of(cached_ring->sync_ticks.begin() + region_begin,
                       cached_ring->sync_ticks.begin() + region_end,
                       [gpu_tick](u64 sync_tick) { return gpu_tick < sync_tick; });
}

void StagingBufferPool::FreeDeferred(StagingBufferRef& ref) {
    auto& entries = GetCache(ref.usage)[ref.log2_level].entries;
    const auto is_this_one = [&ref](const StagingBuffer& entry) {
        return entry.index == ref.index;
    };
    auto it = std::find_if(entries.begin(), entries.end(), is_this_one);
    ASSERT(it != entries.end());
    ASSERT(it->deferred);
    it->tick = scheduler.CurrentTick();
    it->deferred = false;
}

void StagingBufferPool::SaveUploadProfile() {
    if (profile_title == 0 || upload_peaks == loaded_profile) {
        return;
    }
    loaded_profile = upload_peaks;
    const auto path = UploadProfilePath(profile_title);
    if (!Common::FS::CreateDirs(path.parent_path())) {
        return;
    }
    std::ostringstream text;
    text << UPLOAD_PROFILE_VERSION << '\n';
    for (size_t log2 = UPLOAD_RETAIN_MIN_LOG2; log2 < NUM_LEVELS; ++log2) {
        if (upload_peaks[log2] != 0) {
            text << log2 << ' ' << upload_peaks[log2] << '\n';
        }
    }
    std::ofstream file{path, std::ios::trunc};
    file << text.str();
    if (!file) {
        LOG_ERROR(Render_Vulkan, "Upload profile: can't write {}",
                  Common::FS::PathToUTF8String(path));
    }
}

void StagingBufferPool::TickFrame() {
    current_delete_level = (current_delete_level + 1) % NUM_LEVELS;
    if (const u64 title = pending_profile_title.exchange(0, std::memory_order_acq_rel);
        title != 0 && profile_title == 0) {
        ReserveUploadBuffers(title);
    }
    ++frames;
    for (size_t log2 = UPLOAD_RETAIN_MIN_LOG2; log2 < NUM_LEVELS; ++log2) {
        const u32 count = static_cast<u32>(upload_cache[log2].entries.size());
        if (count > upload_peaks[log2]) {
            upload_peaks[log2] = count;
            peaks_grew_frame = frames;
        }
    }
    // Saved once the burst of large uploads (an area loading) is over: 10 s at 60 fps.
    static constexpr u64 SAVE_DELAY_FRAMES = 600;
    if (peaks_grew_frame != 0 && frames - peaks_grew_frame >= SAVE_DELAY_FRAMES) {
        peaks_grew_frame = 0;
        SaveUploadProfile();
    }
    if (!upload_reserve.empty() && upload_reserve_written.load(std::memory_order_acquire)) {
        for (StagingBufferRef& ref : upload_reserve) {
            FreeDeferred(ref);
        }
        upload_reserve.clear();
    }

    ReleaseCache(MemoryUsage::DeviceLocal);
    ReleaseCache(MemoryUsage::Upload);
    ReleaseCache(MemoryUsage::Download);
}

StagingBufferRef StagingBufferPool::GetStreamBuffer(size_t size) {
    if (AreRegionsActive(Region(free_iterator) + 1,
                         (std::min)(Region(iterator + size) + 1, NUM_SYNCS))) {
        // Avoid waiting for the previous usages to be free
        return GetStagingBuffer(size, MemoryUsage::Upload);
    }
    const u64 current_tick = scheduler.CurrentTick();
    std::fill(sync_ticks.begin() + Region(used_iterator), sync_ticks.begin() + Region(iterator),
              current_tick);
    used_iterator = iterator;
    free_iterator = (std::max)(free_iterator, iterator + size);

    if (iterator + size >= stream_buffer_size) {
        // The start must be free before the cursors move there: a fallback keeps them, so the
        // next request checks the start again (else it would take regions still in use).
        if (AreRegionsActive(0, Region(size) + 1)) {
            // Avoid waiting for the previous usages to be free
            return GetStagingBuffer(size, MemoryUsage::Upload);
        }
        std::fill(sync_ticks.begin() + Region(used_iterator), sync_ticks.begin() + NUM_SYNCS,
                  current_tick);
        used_iterator = 0;
        iterator = 0;
        free_iterator = size;
    }
    const size_t offset = iterator;
    iterator = Common::AlignUp(iterator + size, MAX_ALIGNMENT);
    return StagingBufferRef{
        .buffer = *stream_buffer,
        .device_address = stream_buffer_address,
        .offset = static_cast<VkDeviceSize>(offset),
        .mapped_span = stream_pointer.subspan(offset, size),
        .usage{},
        .log2_level{},
        .index{},
    };
}

bool StagingBufferPool::AreRegionsActive(size_t region_begin, size_t region_end) const {
    const u64 gpu_tick = scheduler.GetMasterSemaphore().KnownGpuTick();
    return std::any_of(sync_ticks.begin() + region_begin, sync_ticks.begin() + region_end,
                       [gpu_tick](u64 sync_tick) { return gpu_tick < sync_tick; });
};

StagingBufferRef StagingBufferPool::GetStagingBuffer(size_t size, MemoryUsage usage,
                                                     bool deferred) {
    if (const std::optional<StagingBufferRef> ref = TryGetReservedBuffer(size, usage, deferred)) {
        return *ref;
    }
    VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::BcnStagingCreated);
    return CreateStagingBuffer(size, usage, deferred);
}

std::optional<StagingBufferRef> StagingBufferPool::TryGetReservedBuffer(size_t size,
                                                                        MemoryUsage usage,
                                                                        bool deferred) {
    StagingBuffers& cache_level = GetCache(usage)[Common::Log2Ceil(size)];

    const auto is_free = [this](const StagingBuffer& entry) {
        return !entry.deferred && scheduler.IsFree(entry.tick);
    };
    auto& entries = cache_level.entries;
    const auto hint_it = entries.begin() + cache_level.iterate_index;
    auto it = std::find_if(entries.begin() + cache_level.iterate_index, entries.end(), is_free);
    if (it == entries.end()) {
        it = std::find_if(entries.begin(), hint_it, is_free);
        if (it == hint_it) {
            return std::nullopt;
        }
    }
    cache_level.iterate_index = std::distance(entries.begin(), it) + 1;
    it->tick = deferred ? (std::numeric_limits<u64>::max)() : scheduler.CurrentTick();
    ASSERT(!it->deferred);
    it->deferred = deferred;
    return it->Ref();
}

StagingBufferRef StagingBufferPool::CreateStagingBuffer(size_t size, MemoryUsage usage, bool deferred) {
    auto const log2_size = Common::Log2Ceil<u32>(u32(size));
    VkBufferCreateInfo buffer_ci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .size = 1ULL << log2_size,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                 VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    if (device.IsExtTransformFeedbackSupported()) {
        buffer_ci.usage |= VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT;
    }
    if (device.IsBufferDeviceAddressSupported()) {
        buffer_ci.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    }
    vk::Buffer buffer = memory_allocator.CreateBuffer(buffer_ci, usage);
    if (device.HasDebuggingToolAttached()) {
        ++buffer_index;
        buffer.SetObjectNameEXT(std::format("Staging Buffer {}", buffer_index).c_str());
    }
    const std::span<u8> mapped_span = buffer.Mapped();
    const VkDeviceAddress buffer_address =
        device.IsBufferDeviceAddressSupported()
            ? device.GetLogical().GetBufferDeviceAddress(*buffer)
            : VkDeviceAddress{};
    StagingBuffer& entry = GetCache(usage)[log2_size].entries.emplace_back(StagingBuffer{
        .buffer = std::move(buffer),
        .device_address = buffer_address,
        .mapped_span = mapped_span,
        .usage = usage,
        .log2_level = log2_size,
        .index = unique_ids++,
        .tick = deferred ? (std::numeric_limits<u64>::max)() : scheduler.CurrentTick(),
        .deferred = deferred,
    });
    return entry.Ref();
}

StagingBufferPool::StagingBuffersCache& StagingBufferPool::GetCache(MemoryUsage usage) {
    switch (usage) {
    case MemoryUsage::DeviceLocal:
        return device_local_cache;
    case MemoryUsage::Upload:
        return upload_cache;
    case MemoryUsage::Download:
        return download_cache;
    default:
        ASSERT_MSG(false, "Invalid memory usage={}", usage);
        return upload_cache;
    }
}

void StagingBufferPool::ReleaseCache(MemoryUsage usage) {
    StagingBuffersCache& cache = GetCache(usage);
    if (usage == MemoryUsage::Upload) {
        // Free upload buffers are kept while they add up to at most UPLOAD_RETAIN_BYTES: a new
        // buffer's first writes fault its pages in, about 2.5x the cost of writing a buffer used
        // before (192 MiB: 26-34 ms against 10.5 ms on RADV), and large uploads (an area's
        // textures) come in bursts that the per-frame release would otherwise free in between.
        // Only for large buffers (4 MiB up): small ones are released as before.
        if (current_delete_level < UPLOAD_RETAIN_MIN_LOG2) {
            ReleaseLevel(cache, current_delete_level);
            return;
        }
        u64 free_bytes = 0;
        for (size_t log2 = UPLOAD_RETAIN_MIN_LOG2; log2 < cache.size(); ++log2) {
            for (const StagingBuffer& entry : cache[log2].entries) {
                if (scheduler.IsFree(entry.tick)) {
                    free_bytes += u64{1} << log2;
                }
            }
        }
        if (free_bytes <= UPLOAD_RETAIN_BYTES) {
            return;
        }
    }
    ReleaseLevel(cache, current_delete_level);
}

void StagingBufferPool::ReleaseLevel(StagingBuffersCache& cache, size_t log2) {
    constexpr size_t deletions_per_tick = 16;
    auto& staging = cache[log2];
    auto& entries = staging.entries;
    const size_t old_size = entries.size();

    const auto is_deletable = [this](const StagingBuffer& entry) {
        return scheduler.IsFree(entry.tick);
    };
    const size_t begin_offset = staging.delete_index;
    const size_t end_offset = (std::min)(begin_offset + deletions_per_tick, old_size);
    const auto begin = entries.begin() + begin_offset;
    const auto end = entries.begin() + end_offset;
    entries.erase(std::remove_if(begin, end, is_deletable), end);

    const size_t new_size = entries.size();
    staging.delete_index += deletions_per_tick;
    if (staging.delete_index >= new_size) {
        staging.delete_index = 0;
    }
    if (staging.iterate_index > new_size) {
        staging.iterate_index = 0;
    }
}

} // namespace Vulkan
