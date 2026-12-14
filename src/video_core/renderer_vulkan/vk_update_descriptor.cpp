// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <variant>
#include <boost/container/static_vector.hpp>

#include "common/assert.h"
#include "common/logging.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

UpdateDescriptorQueue::UpdateDescriptorQueue(const Device& device_, size_t frame_payload_size_,
                                             bool supports_descriptor_buffer_)
    : device{device_}, frame_payload_size{frame_payload_size_},
      supports_descriptor_buffer{supports_descriptor_buffer_},
      payload(frame_payload_size_ * FRAMES_IN_FLIGHT), region_size{payload.size() / RING_REGIONS}
{
    payload_cursor = payload.data();
}

UpdateDescriptorQueue::~UpdateDescriptorQueue() = default;

void UpdateDescriptorQueue::TickFrame() {
    // The payload is a ring that is reused once the worker has read it, not per frame.
}

void UpdateDescriptorQueue::Acquire(Scheduler& scheduler, size_t required_entries,
                                    bool use_descriptor_buffer_) {
    use_descriptor_buffer = supports_descriptor_buffer && use_descriptor_buffer_;
    static constexpr size_t DEFAULT_REQUIRED_ENTRIES = 0x400;
    const size_t reserve = required_entries > 0 ? required_entries : DEFAULT_REQUIRED_ENTRIES;
    // The same bound as a frame's payload had: a reservation may span several regions, each
    // checked as it is entered below.
    ASSERT_MSG(reserve <= frame_payload_size, "Descriptor reservation {} > frame payload {}",
               reserve, frame_payload_size);
    // Entries are read when the worker records the command using them, so a part of the ring is
    // free again once the worker has passed it. A reservation stays contiguous: one that doesn't
    // fit before the end starts the next lap.
    size_t offset = static_cast<size_t>(payload_cursor - payload.data());
    if (offset + reserve > payload.size()) {
        lap_base += payload.size();
        offset = 0;
    }
    const u64 position = lap_base + offset;
    const u64 end = position + reserve;
    if (end > next_region_start) {
        do {
            // Entering a region: what the previous lap wrote there must have been read.
            const u64 region_end = next_region_start + region_size;
            if (region_end > payload.size() &&
                recorded_position.load(std::memory_order_acquire) <
                    region_end - payload.size()) {
                LOG_WARNING(Render_Vulkan,
                            "Descriptor ring caught up with the command recorder ({} entries)",
                            payload.size());
                scheduler.WaitWorker();
                recorded_position.store(position, std::memory_order_release);
            }
            next_region_start = region_end;
        } while (end > next_region_start);
        // When the worker gets here, every earlier reservation has been read.
        scheduler.Record([this, position](vk::CommandBuffer) {
            recorded_position.store(position, std::memory_order_release);
        });
    }
    payload_cursor = payload.data() + offset;
    upload_start = payload_cursor;
}

} // namespace Vulkan
