// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "common/common_types.h"
#include "video_core/vulkan_common/vulkan.h"

namespace FFmpeg {

/// The renderer's Vulkan device, offered to FFmpeg so that video frames are decoded on the device
/// that samples them. Published by the Vulkan renderer while its device exists.
struct VulkanVideoDevice {
    struct QueueFamily {
        u32 index{};
        u32 count{};
        VkQueueFlags flags{};
        VkVideoCodecOperationFlagsKHR video_operations{};
    };
    PFN_vkGetInstanceProcAddr get_instance_proc_addr{};
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkDevice device{};
    std::vector<std::string> instance_extensions;
    std::vector<std::string> device_extensions;
    /// The features the device was created with (a chain owned by the renderer's device, which
    /// outlives every decoder: they are stopped before the GPU is destroyed).
    const VkPhysicalDeviceFeatures2* enabled_features{};
    std::vector<QueueFamily> queue_families;
    VkVideoCodecOperationFlagsKHR decode_operations{};
    /// Queues are shared with the renderer: every submission must hold this lock.
    std::function<void(u32 family, u32 index)> lock_queue;
    std::function<void(u32 family, u32 index)> unlock_queue;
};

void SetVulkanVideoDevice(std::shared_ptr<const VulkanVideoDevice> device);
std::shared_ptr<const VulkanVideoDevice> GetVulkanVideoDevice();

} // namespace FFmpeg
