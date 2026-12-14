// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <array>
#include <memory>
#include <string>
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace FFmpeg {
class Frame;
}
namespace Vulkan {
class Device;
class Scheduler;

struct VicVulkanViews;

class VicVulkanViewCache {
public:
    VicVulkanViewCache();
    ~VicVulkanViewCache();
    void RetireUnusedPools();

private:
    friend class VicImportedFrame;
    struct Impl;
    std::unique_ptr<Impl> impl;
};

class VicImportedFrame {
public:
    static std::shared_ptr<VicImportedFrame> Import(const Device& device,
                                                    std::shared_ptr<const FFmpeg::Frame> frame,
                                                    std::string& reason, VicVulkanViewCache& cache);
    ~VicImportedFrame();
    void Acquire(Scheduler& scheduler);
    void Release(Scheduler& scheduler);
    std::array<VkImageView, 3> Views() const;

private:
    explicit VicImportedFrame(const Device& device);
    /// A frame FFmpeg decoded on the renderer's device: its images are sampled in place.
    static std::shared_ptr<VicImportedFrame>
    ImportVulkan(const Device& device, std::shared_ptr<const FFmpeg::Frame> frame,
                 std::string& reason, VicVulkanViewCache& cache);
    const Device& device;
    std::shared_ptr<const FFmpeg::Frame> owner;
    std::shared_ptr<VicVulkanViews> vulkan_views;
    struct Plane {
        VkImage image{};
        VkDeviceMemory memory{};
        VkImageView view{};
    };
    std::array<Plane, 3> planes{};
    u32 count{};
    /// The images belong to FFmpeg's frame (Vulkan decoding) rather than to this import.
    bool decoder_images{};
};
} // namespace Vulkan
