// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <iterator>

#include <boost/container/small_vector.hpp>

#include "common/alignment.h"
#include "video_core/renderer_vulkan/vk_read_feedback.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"

namespace Vulkan {

namespace {
/// Room for the slots of several frames of draws in flight, then the sink.
constexpr VkDeviceSize RingSize = 64ULL << 20;
constexpr VkDeviceSize SinkSize = 1ULL << 20;
} // Anonymous namespace

ReadFeedback::ReadFeedback(const Device& device_, MemoryAllocator& allocator, Scheduler& scheduler_,
                           bool assume_read_)
    : device{device_}, scheduler{scheduler_}, capacity{RingSize},
      alignment{device_.GetStorageBufferAlignment()},
      assume_read{assume_read_} {
    const auto make = [&](VkDeviceSize size, VkBufferUsageFlags usage, MemoryUsage memory) {
        return allocator.CreateBuffer(
            VkBufferCreateInfo{
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .size = size,
                .usage = usage,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                .queueFamilyIndexCount = 0,
                .pQueueFamilyIndices = nullptr,
            },
            memory);
    };
    // Shaders write the slots in device memory; once per frame the used ones are copied to
    // host memory for the CPU and cleared for reuse (CoverPending).
    VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                               VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (device.IsBufferDeviceAddressSupported()) {
        usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    }
    buffer = make(capacity + SinkSize, usage, MemoryUsage::DeviceLocal);
    readback = make(capacity, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryUsage::Download);
    if (device.IsBufferDeviceAddressSupported()) {
        address = device.GetLogical().GetBufferDeviceAddress(*buffer);
    }
}

ReadFeedback::~ReadFeedback() = default;

std::optional<ReadFeedback::Slice> ReadFeedback::Allocate(u32 slots, u64 access_seq,
                                                          u64 last_write_seq,
                                                          std::span<const Run> stage_runs) {
    if (!cleared) {
        return std::nullopt; // the first CoverPending clears the slots
    }
    if (!pending.empty()) {
        const Pending& last = pending.back();
        if (last.covered_tick == 0 && last.slots == slots && last.access_seq > last_write_seq &&
            last.num_runs == stage_runs.size() &&
            std::equal(stage_runs.begin(), stage_runs.end(), runs.end() - last.num_runs)) {
            ++stats.shared;
            return SliceAt(last);
        }
    }
    const VkDeviceSize size = Common::AlignUp(VkDeviceSize{slots} * sizeof(u32), alignment);
    // The pending slices occupy [tail, head) of the ring, wrapping at its end.
    VkDeviceSize offset = head;
    if (!pending.empty() && head <= tail) {
        if (offset + size > tail) {
            ++stats.ring_full;
            return std::nullopt;
        }
    } else if (offset + size > capacity) {
        if (!pending.empty() && size > tail) {
            ++stats.ring_full;
            return std::nullopt;
        }
        offset = 0;
    }
    // Zero already: cleared after its previous use, or at creation.
    head = offset + size;
    if (pending.empty()) {
        tail = offset;
    }
    ++stats.stages;
    stats.runs += stage_runs.size();
    runs.insert(runs.end(), stage_runs.begin(), stage_runs.end());
    pending.push_back(Pending{
        .offset = offset,
        .size = size,
        .slots = slots,
        .num_runs = static_cast<u32>(stage_runs.size()),
        .access_seq = access_seq,
        .covered_tick = 0,
    });
    return SliceAt(pending.back());
}

ReadFeedback::Slice ReadFeedback::SliceAt(const Pending& slice) const {
    return Slice{
        .buffer = *buffer,
        .address = address,
        .offset = slice.offset,
        .size = slice.size,
    };
}

void ReadFeedback::CoverPending() {
    if (!cleared) {
        // Created while the game loads: the slots are cleared here, on the GPU thread, before
        // any draw is given some.
        cleared = true;
        scheduler.RequestOutsideRenderPassOperationContext();
        scheduler.Record([buffer = *buffer, size = capacity](vk::CommandBuffer cmdbuf) {
            cmdbuf.FillBuffer(buffer, 0, size, 0);
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                                   VkMemoryBarrier{
                                       .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                       .pNext = nullptr,
                                       .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                                       .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                                   });
        });
        return;
    }
    if (pending.empty() || pending.back().covered_tick != 0) {
        return;
    }
    // The slices since the last call are contiguous, except where they wrap to the ring's start.
    auto first = pending.end();
    while (first != pending.begin() && std::prev(first)->covered_tick == 0) {
        --first;
    }
    boost::container::small_vector<VkBufferCopy, 2> ranges;
    for (auto it = first; it != pending.end(); ++it) {
        if (!ranges.empty() && ranges.back().srcOffset + ranges.back().size == it->offset) {
            ranges.back().size += it->size;
        } else {
            ranges.push_back({.srcOffset = it->offset, .dstOffset = it->offset, .size = it->size});
        }
    }
    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([buffer = *buffer, readback = *readback, ranges](vk::CommandBuffer cmdbuf) {
        const auto barrier = [&](VkAccessFlags src, VkAccessFlags dst, VkPipelineStageFlags src_stage,
                                 VkPipelineStageFlags dst_stage) {
            cmdbuf.PipelineBarrier(src_stage, dst_stage, 0,
                                   VkMemoryBarrier{
                                       .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                       .pNext = nullptr,
                                       .srcAccessMask = src,
                                       .dstAccessMask = dst,
                                   });
        };
        barrier(VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        cmdbuf.CopyBuffer(buffer, readback, ranges);
        barrier(VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        for (const VkBufferCopy& range : ranges) {
            cmdbuf.FillBuffer(buffer, range.srcOffset, range.size, 0);
        }
        // The copies for the host; the cleared slots for the draws that reuse them.
        barrier(VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    });
    const u64 tick = scheduler.CurrentTick();
    for (auto it = first; it != pending.end(); ++it) {
        it->covered_tick = tick;
    }
}

ReadFeedback::Slice ReadFeedback::Sink(u32 slots) const {
    return Slice{
        .buffer = *buffer,
        .address = address,
        .offset = capacity,
        .size = (std::min)(Common::AlignUp(VkDeviceSize{slots} * sizeof(u32), alignment), SinkSize),
    };
}

ReadFeedback::Stats ReadFeedback::TakeStats() {
    return std::exchange(stats, Stats{});
}

bool ReadFeedback::IsFree(u64 tick) const {
    return scheduler.IsFree(tick);
}

const u32* ReadFeedback::SlotsAt(VkDeviceSize offset) {
    readback.Invalidate();
    return reinterpret_cast<const u32*>(readback.Mapped().data() + offset);
}

} // namespace Vulkan
