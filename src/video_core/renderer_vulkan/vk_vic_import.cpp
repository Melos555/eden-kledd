// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <bit>
#include <map>
#include <string>
#include <vector>
#include "video_core/host1x/ffmpeg.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_vic_import.h"
#include "video_core/vulkan_common/vulkan_device.h"
extern "C" {
#include <libavutil/hwcontext_vulkan.h>
}
#if defined(__linux__) && !defined(__ANDROID__)
#include <unistd.h>
extern "C" {
#include <libavutil/hwcontext_drm.h>
}
#endif

namespace Vulkan {
namespace {
struct VicFramePool {
    explicit VicFramePool(AVBufferRef* frames) : owner{av_buffer_ref(frames)} {}
    ~VicFramePool() { av_buffer_unref(&owner); }
    AVBufferRef* owner;
};
} // namespace

struct VicVulkanViews {
    const Device& device;
    // Keep the pool's images alive until after these views have been destroyed.
    std::shared_ptr<VicFramePool> pool;
    std::array<VkImageView, 2> views{};
    VicVulkanViews(const Device& device_, std::shared_ptr<VicFramePool> pool_)
        : device{device_}, pool{std::move(pool_)} {}
    ~VicVulkanViews() {
        for (auto view : views) {
            if (view) {
                vk::NoteDescriptorObjectDestroyed();
                device.GetDispatchLoader().vkDestroyImageView(*device.GetLogical(), view, nullptr);
            }
        }
    }
};

struct VicVulkanViewCache::Impl {
    struct Pool {
        struct ImageLess {
            bool operator()(const std::array<VkImage, 2>& a,
                            const std::array<VkImage, 2>& b) const {
                const std::less<VkImage> less;
                return less(a[0], b[0]) || (a[0] == b[0] && less(a[1], b[1]));
            }
        };
        std::shared_ptr<VicFramePool> owner;
        std::map<std::array<VkImage, 2>, std::shared_ptr<VicVulkanViews>, ImageLess> views;
    };
    // The context identity scopes image handles to their owning pool, including decoder resets.
    std::map<const AVHWFramesContext*, Pool> pools;
};

VicVulkanViewCache::VicVulkanViewCache() : impl{std::make_unique<Impl>()} {}
VicVulkanViewCache::~VicVulkanViewCache() = default;

void VicVulkanViewCache::RetireUnusedPools() {
    std::erase_if(impl->pools, [](const auto& entry) {
        return av_buffer_get_ref_count(entry.second.owner->owner) == 1;
    });
}

VicImportedFrame::VicImportedFrame(const Device& device_) : device{device_} {}

VicImportedFrame::~VicImportedFrame() {
    if (decoder_images)
        return;
    const auto& dld = device.GetDispatchLoader();
    for (auto& plane : planes) {
        if (plane.view) {
            vk::NoteDescriptorObjectDestroyed();
            dld.vkDestroyImageView(*device.GetLogical(), plane.view, nullptr);
        }
        if (plane.image)
            dld.vkDestroyImage(*device.GetLogical(), plane.image, nullptr);
        if (plane.memory)
            dld.vkFreeMemory(*device.GetLogical(), plane.memory, nullptr);
    }
}

std::shared_ptr<VicImportedFrame>
VicImportedFrame::ImportVulkan(const Device& device, std::shared_ptr<const FFmpeg::Frame> frame,
                               std::string& reason, VicVulkanViewCache& cache) {
    const auto reject = [&](std::string why) -> std::shared_ptr<VicImportedFrame> {
        reason = std::move(why);
        return {};
    };
    const AVFrame* decoded = frame->GetFrame();
    if (!decoded->hw_frames_ctx || !decoded->data[0])
        return reject("Vulkan frame has no frame pool or image");
    const auto* frames = reinterpret_cast<const AVHWFramesContext*>(decoded->hw_frames_ctx->data);
    const auto* decoder_device = static_cast<const AVVulkanDeviceContext*>(frames->device_ctx->hwctx);
    if (decoder_device->act_dev != *device.GetLogical())
        return reject("frame was decoded on another Vulkan device");
    if (frames->sw_format != AV_PIX_FMT_NV12)
        return reject("Vulkan frame is not 8-bit NV12");
    const auto* frames_vulkan = static_cast<const AVVulkanFramesContext*>(frames->hwctx);
    if (!(frames_vulkan->usage & VK_IMAGE_USAGE_SAMPLED_BIT) ||
        !(frames_vulkan->img_flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT))
        return reject("Vulkan frame images cannot be sampled through integer plane views");
    const auto* vkf = reinterpret_cast<const AVVkFrame*>(decoded->data[0]);
    // NV12 is one two-plane image, or one image per plane.
    const u32 images = vkf->img[1] ? 2U : 1U;
    for (u32 index = 0; index < images; ++index) {
        if (vkf->queue_family[index] != VK_QUEUE_FAMILY_IGNORED)
            return reject("Vulkan frame images are owned by one queue family");
    }
    auto& pool = cache.impl->pools[frames];
    if (!pool.owner) {
        pool.owner = std::make_shared<VicFramePool>(decoded->hw_frames_ctx);
        if (!pool.owner->owner) {
            cache.impl->pools.erase(frames);
            return reject("cannot retain Vulkan frame pool");
        }
    }
    const std::array<VkImage, 2> key{vkf->img[0], vkf->img[1]};
    const auto cached = pool.views.find(key);
    auto views = cached != pool.views.end() ? cached->second
                                            : std::make_shared<VicVulkanViews>(device, pool.owner);
    auto result = std::shared_ptr<VicImportedFrame>(new VicImportedFrame(device));
    result->owner = std::move(frame);
    result->vulkan_views = views;
    result->decoder_images = true;
    result->count = 2;
    const VkDevice logical = *device.GetLogical();
    const auto& dld = device.GetDispatchLoader();
    for (u32 plane = 0; plane < 2; ++plane) {
        const VkImageViewUsageCreateInfo usage{
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
            .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
        };
        const VkImageViewCreateInfo view{
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .pNext = &usage,
            .image = vkf->img[images == 2 ? plane : 0],
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = plane == 0 ? VK_FORMAT_R8_UINT : VK_FORMAT_R8G8_UINT,
            .subresourceRange = {images == 2  ? VK_IMAGE_ASPECT_COLOR_BIT
                                 : plane == 0 ? VK_IMAGE_ASPECT_PLANE_0_BIT
                                              : VK_IMAGE_ASPECT_PLANE_1_BIT,
                                 0, 1, 0, 1},
        };
        auto& target = result->planes[plane];
        target.image = view.image;
        if (!views->views[plane]) {
            if (const VkResult status =
                    dld.vkCreateImageView(logical, &view, nullptr, &views->views[plane]);
                status != VK_SUCCESS)
                return reject("Vulkan frame plane view failed: " + std::to_string(status));
        }
        target.view = views->views[plane];
    }
    if (cached == pool.views.end())
        pool.views.emplace(key, std::move(views));
    reason = "Vulkan decoded frame";
    return result;
}

std::shared_ptr<VicImportedFrame>
VicImportedFrame::Import(const Device& device, std::shared_ptr<const FFmpeg::Frame> frame,
                         std::string& reason, VicVulkanViewCache& cache) {
    if (frame->GetFrame()->format == AV_PIX_FMT_VULKAN)
        return ImportVulkan(device, std::move(frame), reason, cache);
#if defined(__linux__) && !defined(__ANDROID__)
    const auto reject = [&](std::string why) -> std::shared_ptr<VicImportedFrame> {
        reason = std::move(why);
        return {};
    };
    if (!device.CanImportVideoDmaBuf())
        return reject("Vulkan DMA-BUF/modifier/foreign-queue extensions unavailable");
    const auto& dld = device.GetDispatchLoader();
    if (!dld.vkGetMemoryFdPropertiesKHR || !dld.vkGetPhysicalDeviceImageFormatProperties2 ||
        !dld.vkGetImageMemoryRequirements2)
        return reject("Vulkan import functions unavailable");
    AVFrame* mapped = frame->GetDrmFrame();
    if (!mapped || mapped->format != AV_PIX_FMT_DRM_PRIME || !mapped->data[0])
        return reject("decoder frame has no direct DRM mapping");
    const auto& drm = *reinterpret_cast<const AVDRMFrameDescriptor*>(mapped->data[0]);
    const bool planar = frame->GetPixelFormat() == AV_PIX_FMT_YUV420P;
    const int count = planar ? 3 : 2;
    if ((!planar && frame->GetPixelFormat() != AV_PIX_FMT_NV12) || drm.nb_layers != count ||
        drm.nb_objects < 1 || drm.nb_objects > AV_DRM_MAX_PLANES)
        return reject("DRM export is not separate 8-bit YUV layers");
    if (frame->GetWidth() <= 0 || frame->GetHeight() <= 0)
        return reject("invalid decoded extent");
    const auto fourcc = [](char a, char b, char c, char d) {
        return u32(a) | (u32(b) << 8) | (u32(c) << 16) | (u32(d) << 24);
    };
    auto result = std::shared_ptr<VicImportedFrame>(new VicImportedFrame(device));
    result->owner = std::move(frame);
    result->count = u32(count);
    const VkDevice logical = *device.GetLogical();
    const VkPhysicalDevice physical = device.GetPhysical();
    for (int index = 0; index < count; ++index) {
        const auto& layer = drm.layers[index];
        const u32 components = index == 0 || planar ? 1 : 2;
        const u32 expected_fourcc =
            components == 1 ? fourcc('R', '8', ' ', ' ') : fourcc('G', 'R', '8', '8');
        if (layer.format != expected_fourcc || layer.nb_planes < 1 ||
            layer.nb_planes > AV_DRM_MAX_PLANES)
            return reject("unsupported DRM layer format/plane count");
        const int object_index = layer.planes[0].object_index;
        if (object_index < 0 || object_index >= drm.nb_objects)
            return reject("invalid DRM object index");
        const auto& object = drm.objects[object_index];
        if (object.fd < 0 || object.size == 0)
            return reject("invalid DMA-BUF object");
        const u32 width =
            index ? (u32(result->owner->GetWidth()) + 1) / 2 : u32(result->owner->GetWidth());
        const u32 height =
            index ? (u32(result->owner->GetHeight()) + 1) / 2 : u32(result->owner->GetHeight());
        std::array<VkSubresourceLayout, AV_DRM_MAX_PLANES> layouts{};
        for (int plane = 0; plane < layer.nb_planes; ++plane) {
            const auto& info = layer.planes[plane];
            if (info.object_index != object_index || info.offset < 0 || info.pitch <= 0 ||
                u64(info.offset) >= object.size)
                return reject("DRM layer spans unsupported objects or offsets");
            layouts[plane].offset = u64(info.offset);
            layouts[plane].rowPitch = u64(info.pitch);
        }
        if (u64(layer.planes[0].pitch) < u64(width) * components)
            return reject("DRM plane pitch is too small");
        const VkFormat format = components == 1 ? VK_FORMAT_R8_UINT : VK_FORMAT_R8G8_UINT;
        VkDrmFormatModifierPropertiesListEXT modifiers{
            .sType = VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT};
        VkFormatProperties2 properties{.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
                                       .pNext = &modifiers};
        dld.vkGetPhysicalDeviceFormatProperties2(physical, format, &properties);
        std::vector<VkDrmFormatModifierPropertiesEXT> supported(modifiers.drmFormatModifierCount);
        modifiers.pDrmFormatModifierProperties = supported.data();
        dld.vkGetPhysicalDeviceFormatProperties2(physical, format, &properties);
        const bool supported_modifier =
            std::any_of(supported.begin(), supported.end(), [&](const auto& modifier) {
                return modifier.drmFormatModifier == object.format_modifier &&
                       modifier.drmFormatModifierPlaneCount == u32(layer.nb_planes) &&
                       (modifier.drmFormatModifierTilingFeatures &
                        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT);
            });
        if (!supported_modifier)
            return reject("decoder DRM modifier cannot be sampled on rendering GPU");
        const VkPhysicalDeviceImageDrmFormatModifierInfoEXT modifier_query{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
            .drmFormatModifier = object.format_modifier,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };
        const VkPhysicalDeviceExternalImageFormatInfo external_query{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
            .pNext = &modifier_query,
            .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        const VkPhysicalDeviceImageFormatInfo2 query{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
            .pNext = &external_query,
            .format = format,
            .type = VK_IMAGE_TYPE_2D,
            .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
            .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
            .flags = VK_IMAGE_CREATE_ALIAS_BIT,
        };
        VkExternalImageFormatProperties external_properties{
            .sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES};
        VkImageFormatProperties2 image_properties{
            .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2, .pNext = &external_properties};
        if (dld.vkGetPhysicalDeviceImageFormatProperties2(physical, &query, &image_properties) !=
                VK_SUCCESS ||
            !(external_properties.externalMemoryProperties.externalMemoryFeatures &
              VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT))
            return reject("DMA-BUF image import unsupported for this format/modifier");
        const VkImageDrmFormatModifierExplicitCreateInfoEXT modifier_info{
            .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
            .drmFormatModifier = object.format_modifier,
            .drmFormatModifierPlaneCount = u32(layer.nb_planes),
            .pPlaneLayouts = layouts.data(),
        };
        const VkExternalMemoryImageCreateInfo external_info{
            .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
            .pNext = &modifier_info,
            .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        const VkImageCreateInfo image_info{
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .pNext = &external_info,
            .flags = VK_IMAGE_CREATE_ALIAS_BIT,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = format,
            .extent = {width, height, 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
            .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };
        auto& plane = result->planes[index];
        VkResult status = dld.vkCreateImage(logical, &image_info, nullptr, &plane.image);
        if (status != VK_SUCCESS)
            return reject("vkCreateImage import failed: " + std::to_string(status));
        VkMemoryDedicatedRequirements dedicated_requirements{
            .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS,
        };
        VkMemoryRequirements2 requirements2{
            .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
            .pNext = &dedicated_requirements,
        };
        const VkImageMemoryRequirementsInfo2 requirements_info{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
            .image = plane.image,
        };
        dld.vkGetImageMemoryRequirements2(logical, &requirements_info, &requirements2);
        const auto& requirements = requirements2.memoryRequirements;
        VkMemoryFdPropertiesKHR fd_properties{.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
        status = dld.vkGetMemoryFdPropertiesKHR(
            logical, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, object.fd, &fd_properties);
        const u32 types = requirements.memoryTypeBits & fd_properties.memoryTypeBits;
        if (status != VK_SUCCESS || !types || requirements.size > object.size)
            return reject("DMA-BUF memory requirements incompatible with rendering GPU");
        const int fd = dup(object.fd);
        if (fd < 0)
            return reject("cannot duplicate DMA-BUF descriptor");
        const VkMemoryDedicatedAllocateInfo dedicated{
            .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
            .image = plane.image,
        };
        const VkImportMemoryFdInfoKHR import{
            .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
            .pNext = (dedicated_requirements.requiresDedicatedAllocation ||
                      (external_properties.externalMemoryProperties.externalMemoryFeatures &
                       VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT))
                         ? &dedicated
                         : nullptr,
            .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
            .fd = fd,
        };
        const VkMemoryAllocateInfo allocation{
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .pNext = &import,
            .allocationSize = object.size,
            .memoryTypeIndex = u32(std::countr_zero(types)),
        };
        status = dld.vkAllocateMemory(logical, &allocation, nullptr, &plane.memory);
        if (status != VK_SUCCESS) {
            close(fd);
            return reject("DMA-BUF memory import failed: " + std::to_string(status));
        }
        status = dld.vkBindImageMemory(logical, plane.image, plane.memory, 0);
        if (status != VK_SUCCESS)
            return reject("DMA-BUF image binding failed: " + std::to_string(status));
        const VkImageViewCreateInfo view{
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = plane.image,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = format,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        };
        status = dld.vkCreateImageView(logical, &view, nullptr, &plane.view);
        if (status != VK_SUCCESS)
            return reject("DMA-BUF image view failed: " + std::to_string(status));
    }
    reason = "direct DMA-BUF import";
    return result;
#else
    reason = "direct DMA-BUF import is unavailable on this platform";
    return {};
#endif
}

std::array<VkImageView, 3> VicImportedFrame::Views() const {
    return {planes[0].view, planes[1].view, planes[count == 3 ? 2 : 1].view};
}

void VicImportedFrame::Acquire(Scheduler& scheduler) {
    scheduler.RequestOutsideRenderPassOperationContext();
    if (decoder_images) {
        // FFmpeg's frame protocol: wait for the frame's timeline value, signal the next one, and
        // record the layout left behind, so its next use of the image waits for these reads.
        const AVFrame* decoded = owner->GetFrame();
        auto* frames = reinterpret_cast<AVHWFramesContext*>(decoded->hw_frames_ctx->data);
        auto* frames_vulkan = static_cast<AVVulkanFramesContext*>(frames->hwctx);
        auto* vkf = reinterpret_cast<AVVkFrame*>(decoded->data[0]);
        frames_vulkan->lock_frame(frames, vkf);
        for (u32 index = 0; index < (vkf->img[1] ? 2U : 1U); ++index) {
            const VkImageMemoryBarrier barrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .srcAccessMask = 0,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
                .oldLayout = vkf->layout[index],
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = vkf->img[index],
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
            };
            scheduler.Record([barrier](vk::CommandBuffer cmdbuf) {
                cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, barrier);
            });
            const u64 value = vkf->sem_value[index];
            scheduler.AddTimelineDependency(vkf->sem[index], value, value + 1);
            vkf->sem_value[index] = value + 1;
            vkf->layout[index] = VK_IMAGE_LAYOUT_GENERAL;
            vkf->access[index] = VK_ACCESS_2_SHADER_READ_BIT;
        }
        frames_vulkan->unlock_frame(frames, vkf);
        return;
    }
    for (u32 index = 0; index < count; ++index) {
        const VkImageMemoryBarrier barrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = 0,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT,
            .dstQueueFamilyIndex = device.GetGraphicsFamily(),
            .image = planes[index].image,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        };
        scheduler.Record([barrier](vk::CommandBuffer cmdbuf) {
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, barrier);
        });
    }
}

void VicImportedFrame::Release(Scheduler& scheduler) {
    if (decoder_images)
        return;
    for (u32 index = 0; index < count; ++index) {
        const VkImageMemoryBarrier barrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .dstAccessMask = 0,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = device.GetGraphicsFamily(),
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT,
            .image = planes[index].image,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        };
        scheduler.Record([barrier](vk::CommandBuffer cmdbuf) {
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, barrier);
        });
    }
}
} // namespace Vulkan
