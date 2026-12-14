// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
#define VMA_IMPLEMENTATION
#include "video_core/vulkan_common/vma.h"

#include "common/dynamic_library.h"
#include "common/logging.h"
#include "video_core/host1x/ffmpeg.h"
#include "video_core/renderer_vulkan/vk_vic_import.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_library.h"
#include <bit>
#include <iostream>
#include <memory>
#include <stdexcept>
extern "C" {
#include <libavutil/hwcontext_vulkan.h>
}

namespace {
void Require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

struct Allocation {
    Vulkan::Device& device;
    AVVkFrame frame{};
    explicit Allocation(Vulkan::Device& device_) : device{device_} {
        const auto& dld = device.GetDispatchLoader();
        for (u32 i = 0; i < 2; ++i) {
            const VkImageCreateInfo ci{
                .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                .flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
                .imageType = VK_IMAGE_TYPE_2D,
                .format = i ? VK_FORMAT_R8G8_UINT : VK_FORMAT_R8_UINT,
                .extent = {i ? 8U : 16U, i ? 8U : 16U, 1},
                .mipLevels = 1,
                .arrayLayers = 1,
                .samples = VK_SAMPLE_COUNT_1_BIT,
                .tiling = VK_IMAGE_TILING_OPTIMAL,
                .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            };
            Vulkan::vk::Check(dld.vkCreateImage(*device.GetLogical(), &ci, nullptr, &frame.img[i]));
            VkMemoryRequirements requirements{};
            dld.vkGetImageMemoryRequirements(*device.GetLogical(), frame.img[i], &requirements);
            const VkMemoryAllocateInfo ai{
                .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                .allocationSize = requirements.size,
                .memoryTypeIndex = static_cast<u32>(std::countr_zero(requirements.memoryTypeBits)),
            };
            Vulkan::vk::Check(
                dld.vkAllocateMemory(*device.GetLogical(), &ai, nullptr, &frame.mem[i]));
            Vulkan::vk::Check(
                dld.vkBindImageMemory(*device.GetLogical(), frame.img[i], frame.mem[i], 0));
            frame.queue_family[i] = VK_QUEUE_FAMILY_IGNORED;
        }
    }
    ~Allocation() {
        const auto& dld = device.GetDispatchLoader();
        for (u32 i = 0; i < 2; ++i) {
            dld.vkDestroyImage(*device.GetLogical(), frame.img[i], nullptr);
            dld.vkFreeMemory(*device.GetLogical(), frame.mem[i], nullptr);
        }
    }
};

// A real AVBufferPool with controlled destruction, allowing decoder reuse and
// teardown to be checked without a codec bitstream. The Vulkan images and views
// are real driver objects.
struct Pool {
    AVHWFramesContext frames{};
    AVHWDeviceContext device{};
    AVVulkanDeviceContext vulkan{};
    AVVulkanFramesContext frame_vulkan{};
    std::shared_ptr<Allocation> allocation;
    bool& destroyed;

    Pool(std::shared_ptr<Allocation> allocation_, bool& destroyed_)
        : allocation{std::move(allocation_)}, destroyed{destroyed_} {
        vulkan.act_dev = *allocation->device.GetLogical();
        device.hwctx = &vulkan;
        frames.device_ctx = &device;
        frames.hwctx = &frame_vulkan;
        frames.sw_format = AV_PIX_FMT_NV12;
        frame_vulkan.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        frame_vulkan.img_flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        frames.pool = av_buffer_pool_init2(
            sizeof(AVVkFrame), this,
            [](void* opaque, size_t size) -> AVBufferRef* {
                auto* self = static_cast<Pool*>(opaque);
                auto* owner = new std::shared_ptr<Allocation>{self->allocation};
                return av_buffer_create(
                    reinterpret_cast<u8*>(&self->allocation->frame), size,
                    [](void* value, u8*) {
                        delete static_cast<std::shared_ptr<Allocation>*>(value);
                    },
                    owner, 0);
            },
            nullptr);
        Require(frames.pool != nullptr, "pool allocation failed");
    }
    ~Pool() {
        av_buffer_pool_uninit(&frames.pool);
        destroyed = true;
    }
};

AVBufferRef* MakePool(std::shared_ptr<Allocation> allocation, bool& destroyed) {
    auto* pool = new Pool{std::move(allocation), destroyed};
    return av_buffer_create(
        reinterpret_cast<u8*>(&pool->frames), sizeof(AVHWFramesContext),
        [](void* value, u8*) { delete static_cast<Pool*>(value); }, pool, 0);
}

std::shared_ptr<FFmpeg::Frame> MakeFrame(AVBufferRef* pool) {
    auto result = std::make_shared<FFmpeg::Frame>();
    auto* frame = result->GetFrame();
    frame->hw_frames_ctx = av_buffer_ref(pool);
    auto* context = reinterpret_cast<AVHWFramesContext*>(pool->data);
    frame->buf[0] = av_buffer_pool_get(context->pool);
    Require(frame->buf[0] != nullptr, "frame allocation failed");
    frame->data[0] = frame->buf[0]->data;
    frame->width = 16;
    frame->height = 16;
    frame->format = AV_PIX_FMT_VULKAN;
    return result;
}
} // namespace

int main() try {
    Common::Log::Initialize();
    Common::Log::Start();
    auto library = Vulkan::OpenLibrary();
    Vulkan::vk::InstanceDispatch dispatch;
    Require(library->GetSymbol("vkGetInstanceProcAddr", &dispatch.vkGetInstanceProcAddr) &&
                Vulkan::vk::Load(dispatch),
            "Vulkan loader unavailable");
    // Device enables swapchain support even without a window, so its instance needs surface.
    std::vector<const char*> extensions{VK_KHR_SURFACE_EXTENSION_NAME};
#ifdef __APPLE__
    extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
#endif
    auto instance = Vulkan::vk::Instance::Create(VK_API_VERSION_1_3, {}, extensions, dispatch);
    Require(Vulkan::vk::Load(*instance, dispatch), "instance dispatch unavailable");
    auto physical = instance.EnumeratePhysicalDevices();
    Require(!physical.empty(), "no Vulkan physical device");
    Vulkan::Device device{
        *instance, Vulkan::vk::PhysicalDevice{physical[0], dispatch}, {}, dispatch};
    Vulkan::VicVulkanViewCache cache;
    auto allocation = std::make_shared<Allocation>(device);
    bool destroyed_a{}, destroyed_b{};
    auto* pool_a = MakePool(allocation, destroyed_a);
    auto* pool_b = MakePool(allocation, destroyed_b);
    Require(pool_a && pool_b, "context allocation failed");
    std::string reason;
    auto frame_a = MakeFrame(pool_a);
    auto a = Vulkan::VicImportedFrame::Import(device, frame_a, reason, cache);
    Require(a != nullptr, reason.c_str());
    auto repeated = Vulkan::VicImportedFrame::Import(device, frame_a, reason, cache);
    Require(repeated && repeated->Views() == a->Views(), "same frame did not reuse views");
    const auto saved_views = a->Views();
    const auto* saved_buffer = frame_a->GetFrame()->data[0];
    repeated.reset();
    a.reset();
    frame_a.reset();
    auto recycled = MakeFrame(pool_a);
    Require(recycled->GetFrame()->data[0] == saved_buffer, "frame pool did not recycle allocation");
    a = Vulkan::VicImportedFrame::Import(device, recycled, reason, cache);
    Require(a && a->Views() == saved_views, "recycled allocation recreated views");
    auto b = Vulkan::VicImportedFrame::Import(device, MakeFrame(pool_b), reason, cache);
    Require(b && b->Views() != a->Views(), "different pool reused cached image handles");
    av_buffer_unref(&pool_a);
    av_buffer_unref(&pool_b);
    recycled.reset();
    cache.RetireUnusedPools();
    Require(!destroyed_a && !destroyed_b, "pending imports lost their frame pool");
    a.reset();
    cache.RetireUnusedPools();
    Require(destroyed_a && !destroyed_b, "completed pool was not retired independently");
    b.reset();
    cache.RetireUnusedPools();
    Require(destroyed_b, "last pool survived without external owners");
    bool destroyed_c{};
    auto* pool_c = MakePool(allocation, destroyed_c);
    auto detached_cache = std::make_unique<Vulkan::VicVulkanViewCache>();
    auto c = Vulkan::VicImportedFrame::Import(device, MakeFrame(pool_c), reason, *detached_cache);
    Require(c != nullptr, reason.c_str());
    av_buffer_unref(&pool_c);
    detached_cache.reset();
    Require(!destroyed_c, "cache teardown invalidated a retained import");
    c.reset();
    Require(destroyed_c, "detached import leaked its pool");
    std::cout << "VIC import lifetime: reuse, pool isolation and deferred "
                 "destruction passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
