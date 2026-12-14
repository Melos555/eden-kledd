// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <deque>
#include <limits>
#include <array>
#include <format>
#include <optional>
#include <span>
#include <memory>
#include <utility>
#include <vector>
#include <unordered_map>
#include <string>
#include <mutex>
#include <boost/container/small_vector.hpp>
#include <bit>
#include <numeric>
#include "common/bit_util.h"
#include "common/settings.h"

#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/frame_diag.h"
#include "video_core/host1x/ffmpeg.h"
#include "video_core/gpu_logging/gpu_logging.h"

#include "video_core/engines/fermi_2d.h"
#include "video_core/renderer_vulkan/blit_image.h"
#include "video_core/renderer_vulkan/maxwell_to_vk.h"
#include "video_core/renderer_vulkan/vk_compute_pass.h"
#include "video_core/renderer_vulkan/vk_render_pass_cache.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/surface.h"
#include "video_core/texture_cache/bcn_cache.h"
#include "video_core/texture_cache/formatter.h"
#include "video_core/texture_cache/samples_helper.h"
#include "video_core/texture_cache/util.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#include "video_core/textures/decoders.h"

namespace Vulkan {

using Tegra::Engines::Fermi2D;
using Tegra::Texture::SwizzleSource;
using Tegra::Texture::TextureMipmapFilter;
using VideoCommon::BufferImageCopy;
using VideoCommon::ImageFlagBits;
using VideoCommon::ImageInfo;
using VideoCommon::ImageType;
using VideoCommon::SubresourceRange;
using VideoCore::Surface::BytesPerBlock;
using VideoCore::Surface::HasAlpha;
using VideoCore::Surface::IsPixelFormatASTC;
using VideoCore::Surface::IsPixelFormatInteger;
using VideoCore::Surface::IsPixelFormatSRGB;
using VideoCore::Surface::SurfaceType;

namespace {
constexpr bool ENABLE_MSAA_TILER_RESOLVE = true;
constexpr bool ENABLE_MSAA_RESOLVE_CONSUME = true;
constexpr bool ENABLE_MSAA_COLOR_DISCARD = true;
constexpr bool ENABLE_MSAA_DEPTH_STENCIL_DISCARD = true;

[[nodiscard]] constexpr bool NeedsExplicitBorderColorFormat(VkFormat format) {
    switch (format) {
    case VK_FORMAT_B4G4R4A4_UNORM_PACK16:
    case VK_FORMAT_B5G6R5_UNORM_PACK16:
    case VK_FORMAT_B5G5R5A1_UNORM_PACK16:
        return true;
    default:
        return false;
    }
}

constexpr VkBorderColor ConvertBorderColor(const std::array<float, 4>& color) {
    if (color == std::array<float, 4>{0, 0, 0, 0}) {
        return VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    } else if (color == std::array<float, 4>{0, 0, 0, 1}) {
        return VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
    } else if (color == std::array<float, 4>{1, 1, 1, 1}) {
        return VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    }
    if (color[0] + color[1] + color[2] > 1.35f) {
        // If color elements are brighter than roughly 0.5 average, use white border
        return VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    } else if (color[3] > 0.5f) {
        return VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
    } else {
        return VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    }
}

[[nodiscard]] VkImageType ConvertImageType(const ImageType type) {
    switch (type) {
    case ImageType::e1D:
        return VK_IMAGE_TYPE_1D;
    case ImageType::e2D:
    case ImageType::Linear:
        return VK_IMAGE_TYPE_2D;
    case ImageType::e3D:
        return VK_IMAGE_TYPE_3D;
    case ImageType::Buffer:
        break;
    }
    ASSERT_MSG(false, "Invalid image type={}", type);
    return {};
}

[[nodiscard]] VkSampleCountFlagBits ConvertSampleCount(u32 num_samples) {
    switch (num_samples) {
    case 1:
        return VK_SAMPLE_COUNT_1_BIT;
    case 2:
        return VK_SAMPLE_COUNT_2_BIT;
    case 4:
        return VK_SAMPLE_COUNT_4_BIT;
    case 8:
        return VK_SAMPLE_COUNT_8_BIT;
    case 16:
        return VK_SAMPLE_COUNT_16_BIT;
    default:
        ASSERT_MSG(false, "Invalid number of samples={}", num_samples);
        return VK_SAMPLE_COUNT_1_BIT;
    }
}

/// Color render targets get storage usage only when a shader binds them as storage images
/// (`force_storage`, Image::AddStorageUsage): drivers may not compress images that can be
/// written as storage images (RADV keeps no DCC with storage usage and a view format that allows
/// atomics, which every 32-bit color format has), and most render targets never are.
[[nodiscard]] VkImageUsageFlags ImageUsageFlags(const MaxwellToVK::FormatInfo& info,
                                                PixelFormat format, bool allow_storage = true,
                                                bool force_storage = false) {
    VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                              VK_IMAGE_USAGE_SAMPLED_BIT;
    if (info.attachable) {
        switch (VideoCore::Surface::GetFormatType(format)) {
        case VideoCore::Surface::SurfaceType::ColorTexture:
            usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
            break;
        case VideoCore::Surface::SurfaceType::Depth:
        case VideoCore::Surface::SurfaceType::Stencil:
        case VideoCore::Surface::SurfaceType::DepthStencil:
            usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
            break;
        default:
            ASSERT_MSG(false, "Invalid surface type");
            break;
        }
    }
    const bool color_target = (usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0;
    if (info.storage && allow_storage && (!color_target || force_storage)) {
        usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    }
    return usage;
}

[[nodiscard]] PixelFormat VicStoragePixelFormat(PixelFormat format) {
    switch (format) {
    case PixelFormat::A8B8G8R8_SRGB:
        return PixelFormat::A8B8G8R8_UNORM;
    case PixelFormat::B8G8R8A8_SRGB:
        return PixelFormat::B8G8R8A8_UNORM;
    default:
        return format;
    }
}

[[nodiscard]] bool WillUseAcceleratedAstcDecode(const Device& device, const ImageInfo& info) {
    if (!IsPixelFormatASTC(info.format) || device.IsOptimalAstcSupported()) {
        return false;
    }
    if (Settings::values.accelerate_astc.GetValue() != Settings::AstcDecodeMode::Gpu) {
        return false;
    }
    return Settings::values.astc_recompression.GetValue() ==
              Settings::AstcRecompression::Uncompressed &&
          info.size.depth == 1;
}

[[nodiscard]] VkImageCreateInfo MakeImageCreateInfo(const Device& device, const ImageInfo& info,
                                                    std::optional<VkFormat> format_override = {},
                                                    bool force_storage = false) {
    auto format_info =
        MaxwellToVK::SurfaceFormat(device, FormatType::Optimal, false, info.format);
    if (format_override) {
        format_info.format = *format_override;
        format_info.attachable = false;
        format_info.storage = true;
    }
    VkImageCreateFlags flags{};
    if (info.type == ImageType::e2D && info.resources.layers >= 6 &&
        info.size.width == info.size.height && !device.HasBrokenCubeImageCompatibility()) {
        flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    }
    if (info.type == ImageType::e3D) {
        flags |= VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT;
    }
    const auto [samples_x, samples_y] = VideoCommon::SamplesLog2(info.num_samples);
    const bool allow_storage =
        info.num_samples == 1 || device.IsStorageImageMultisampleSupported();
    return VkImageCreateInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = nullptr,
        .flags = flags,
        .imageType = ConvertImageType(info.type),
        .format = format_info.format,
        .extent{
            .width = info.size.width >> samples_x,
            .height = info.size.height >> samples_y,
            .depth = info.size.depth,
        },
        .mipLevels = static_cast<u32>(info.resources.levels),
        .arrayLayers = static_cast<u32>(info.resources.layers),
        .samples = ConvertSampleCount(info.num_samples),
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = ImageUsageFlags(format_info, info.format, allow_storage, force_storage),
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
}

[[nodiscard]] VkImageCreateInfo MakeMsaaScratchImageCreateInfo(const Device& device,
                                                               const ImageInfo& info,
                                                               VkImageUsageFlags usage) {
    ImageInfo temp_info = info;
    temp_info.num_samples = 1;
    VkImageCreateInfo image_ci = MakeImageCreateInfo(device, temp_info);
    image_ci.format =
        MaxwellToVK::SurfaceFormat(device, FormatType::Optimal, true, info.format).format;
    image_ci.usage = usage;
    return image_ci;
}

/// `extra_usage`: VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT for color targets sampled while
/// rendered (Image::KeepReadableWhileBound), ignored for images that can't be color attachments.
[[nodiscard]] vk::Image MakeImage(const Device& device, const MemoryAllocator& allocator,
                                  const ImageInfo& info, std::span<const VkFormat> view_formats,
                                  std::optional<VkFormat> format_override = {},
                                  bool force_storage = false, VkImageUsageFlags extra_usage = 0) {
    if (info.type == ImageType::Buffer) {
        return vk::Image{};
    }
    VkImageCreateInfo image_ci = MakeImageCreateInfo(device, info, format_override, force_storage);
    if ((image_ci.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0) {
        image_ci.usage |= extra_usage;
    }
    const VkImageFormatListCreateInfo image_format_list = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
        .pNext = nullptr,
        .viewFormatCount = static_cast<u32>(view_formats.size()),
        .pViewFormats = view_formats.data(),
    };
    if (view_formats.size() > 1) {
        image_ci.flags |=
            VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;

        const bool has_storage_compatible_view =
            std::any_of(view_formats.begin(), view_formats.end(), [&device](VkFormat view_format) {
                return device.IsFormatSupported(view_format, VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT,
                                                FormatType::Optimal);
            });
        const bool color_target = (image_ci.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0;
        if (has_storage_compatible_view && (!color_target || force_storage)) {
            image_ci.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
        }

        if (device.IsKhrImageFormatListSupported()) {
            image_ci.pNext = &image_format_list;
        }
    }
    return allocator.CreateImage(image_ci);
}

[[nodiscard]] VkFormat BcnVkFormat(VideoCommon::BcnFormat format, bool srgb) {
    switch (format) {
    case VideoCommon::BcnFormat::BC1:
        return srgb ? VK_FORMAT_BC1_RGBA_SRGB_BLOCK : VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
    case VideoCommon::BcnFormat::BC3:
        return srgb ? VK_FORMAT_BC3_SRGB_BLOCK : VK_FORMAT_BC3_UNORM_BLOCK;
    case VideoCommon::BcnFormat::BC4:
        return VK_FORMAT_BC4_UNORM_BLOCK;
    case VideoCommon::BcnFormat::BC5:
        return VK_FORMAT_BC5_UNORM_BLOCK;
    case VideoCommon::BcnFormat::BC7:
        break;
    }
    return srgb ? VK_FORMAT_BC7_SRGB_BLOCK : VK_FORMAT_BC7_UNORM_BLOCK;
}

/// A sampled-only image in the BCn cache entry's format. BC1, BC3 and BC7 images can be viewed
/// as sRGB or UNORM, like the ASTC image they replace.
[[nodiscard]] vk::Image MakeBcnImage(const Device& device, const MemoryAllocator& allocator,
                                     const ImageInfo& info, const VideoCommon::BcnCacheEntry& entry) {
    const VkFormat format = BcnVkFormat(entry.format, entry.srgb);
    VkImageCreateInfo image_ci = MakeImageCreateInfo(device, info, format);
    image_ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    const std::array<VkFormat, 2> view_formats{BcnVkFormat(entry.format, false),
                                               BcnVkFormat(entry.format, true)};
    const VkImageFormatListCreateInfo format_list{
        .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
        .pNext = nullptr,
        .viewFormatCount = static_cast<u32>(view_formats.size()),
        .pViewFormats = view_formats.data(),
    };
    if (view_formats[0] != view_formats[1]) {
        image_ci.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        if (device.IsKhrImageFormatListSupported()) {
            image_ci.pNext = &format_list;
        }
    }
    return allocator.CreateImage(image_ci);
}

[[nodiscard]] vk::ImageView MakeStorageView(const vk::Device& device, u32 level, VkImage image,
                                            VkFormat format) {
    static constexpr VkImageViewUsageCreateInfo storage_image_view_usage_create_info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
        .pNext = nullptr,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT,
    };
    return device.CreateImageView(VkImageViewCreateInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .pNext = &storage_image_view_usage_create_info,
        .flags = 0,
        .image = image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
        .format = format,
        .components{
            .r = VK_COMPONENT_SWIZZLE_IDENTITY,
            .g = VK_COMPONENT_SWIZZLE_IDENTITY,
            .b = VK_COMPONENT_SWIZZLE_IDENTITY,
            .a = VK_COMPONENT_SWIZZLE_IDENTITY,
        },
        .subresourceRange{
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = level,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = VK_REMAINING_ARRAY_LAYERS,
        },
    });
}

[[nodiscard]] VkImageAspectFlags ImageAspectMask(PixelFormat format) {
    switch (VideoCore::Surface::GetFormatType(format)) {
    case VideoCore::Surface::SurfaceType::ColorTexture:
        return VK_IMAGE_ASPECT_COLOR_BIT;
    case VideoCore::Surface::SurfaceType::Depth:
        return VK_IMAGE_ASPECT_DEPTH_BIT;
    case VideoCore::Surface::SurfaceType::Stencil:
        return VK_IMAGE_ASPECT_STENCIL_BIT;
    case VideoCore::Surface::SurfaceType::DepthStencil:
        return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    default:
        ASSERT_MSG(false, "Invalid surface type");
        return VkImageAspectFlags{};
    }
}

[[nodiscard]] bool IsLdrAstcFormat(VkFormat format) {
    return format >= VK_FORMAT_ASTC_4x4_UNORM_BLOCK && format <= VK_FORMAT_ASTC_12x12_SRGB_BLOCK;
}

[[nodiscard]] VkImageAspectFlags ImageViewAspectMask(const VideoCommon::ImageViewInfo& info) {
    if (info.IsRenderTarget()) {
        return ImageAspectMask(info.format);
    }
    bool any_r =
        std::ranges::any_of(info.Swizzle(), [](SwizzleSource s) { return s == SwizzleSource::R; });
    switch (info.format) {
    case PixelFormat::D24_UNORM_S8_UINT:
    case PixelFormat::D32_FLOAT_S8_UINT:
        // R = depth, G = stencil
        return any_r ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_STENCIL_BIT;
    case PixelFormat::S8_UINT_D24_UNORM:
        // R = stencil, G = depth
        return any_r ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT;
    case PixelFormat::D16_UNORM:
    case PixelFormat::D32_FLOAT:
    case PixelFormat::X8_D24_UNORM:
        return VK_IMAGE_ASPECT_DEPTH_BIT;
    case PixelFormat::S8_UINT:
        return VK_IMAGE_ASPECT_STENCIL_BIT;
    default:
        return VK_IMAGE_ASPECT_COLOR_BIT;
    }
}

[[nodiscard]] VkComponentSwizzle ComponentSwizzle(SwizzleSource swizzle) {
    switch (swizzle) {
    case SwizzleSource::Zero:
        return VK_COMPONENT_SWIZZLE_ZERO;
    case SwizzleSource::R:
        return VK_COMPONENT_SWIZZLE_R;
    case SwizzleSource::G:
        return VK_COMPONENT_SWIZZLE_G;
    case SwizzleSource::B:
        return VK_COMPONENT_SWIZZLE_B;
    case SwizzleSource::A:
        return VK_COMPONENT_SWIZZLE_A;
    case SwizzleSource::OneFloat:
    case SwizzleSource::OneInt:
        return VK_COMPONENT_SWIZZLE_ONE;
    }
    ASSERT_MSG(false, "Invalid swizzle={}", swizzle);
    return VK_COMPONENT_SWIZZLE_ZERO;
}

void SanitizeDepthStencilSwizzle(std::array<SwizzleSource, 4>& swizzle,
                                 bool supports_depth_stencil_swizzle_one) {
    if (supports_depth_stencil_swizzle_one) {
        return;
    }
    std::replace_if(swizzle.begin(), swizzle.end(),
                    [](SwizzleSource value) {
                        return value == SwizzleSource::OneFloat ||
                               value == SwizzleSource::OneInt;
                    },
                    SwizzleSource::Zero);
}

[[nodiscard]] VkImageViewType ImageViewType(Shader::TextureType type) {
    switch (type) {
    case Shader::TextureType::Color1D:
        return VK_IMAGE_VIEW_TYPE_1D;
    case Shader::TextureType::Color2D:
    case Shader::TextureType::Color2DRect:
        return VK_IMAGE_VIEW_TYPE_2D;
    case Shader::TextureType::ColorCube:
        return VK_IMAGE_VIEW_TYPE_CUBE;
    case Shader::TextureType::Color3D:
        return VK_IMAGE_VIEW_TYPE_3D;
    case Shader::TextureType::ColorArray1D:
        return VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    case Shader::TextureType::ColorArray2D:
        return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    case Shader::TextureType::ColorArrayCube:
        return VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    case Shader::TextureType::Buffer:
        ASSERT_MSG(false, "Texture buffers can't be image views");
        return VK_IMAGE_VIEW_TYPE_1D;
    }
    ASSERT_MSG(false, "Invalid image view type={}", type);
    return VK_IMAGE_VIEW_TYPE_2D;
}

[[nodiscard]] VkImageViewType ImageViewType(VideoCommon::ImageViewType type) {
    switch (type) {
    case VideoCommon::ImageViewType::e1D:
        return VK_IMAGE_VIEW_TYPE_1D;
    case VideoCommon::ImageViewType::e2D:
    case VideoCommon::ImageViewType::Rect:
        return VK_IMAGE_VIEW_TYPE_2D;
    case VideoCommon::ImageViewType::Cube:
        return VK_IMAGE_VIEW_TYPE_CUBE;
    case VideoCommon::ImageViewType::e3D:
        return VK_IMAGE_VIEW_TYPE_3D;
    case VideoCommon::ImageViewType::e1DArray:
        return VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    case VideoCommon::ImageViewType::e2DArray:
        return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    case VideoCommon::ImageViewType::CubeArray:
        return VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    case VideoCommon::ImageViewType::Buffer:
        ASSERT_MSG(false, "Texture buffers can't be image views");
        return VK_IMAGE_VIEW_TYPE_1D;
    }
    ASSERT_MSG(false, "Invalid image view type={}", type);
    return VK_IMAGE_VIEW_TYPE_2D;
}

[[nodiscard]] VkImageSubresourceLayers MakeImageSubresourceLayers(
    VideoCommon::SubresourceLayers subresource, VkImageAspectFlags aspect_mask) {
    return VkImageSubresourceLayers{
        .aspectMask = aspect_mask,
        .mipLevel = static_cast<u32>(subresource.base_level),
        .baseArrayLayer = static_cast<u32>(subresource.base_layer),
        .layerCount = static_cast<u32>(subresource.num_layers),
    };
}

[[nodiscard]] VkOffset3D MakeOffset3D(VideoCommon::Offset3D offset3d) {
    return VkOffset3D{
        .x = offset3d.x,
        .y = offset3d.y,
        .z = offset3d.z,
    };
}

[[nodiscard]] VkExtent3D MakeExtent3D(VideoCommon::Extent3D extent3d) {
    return VkExtent3D{
        .width = static_cast<u32>(extent3d.width),
        .height = static_cast<u32>(extent3d.height),
        .depth = static_cast<u32>(extent3d.depth),
    };
}

[[nodiscard]] VkImageCopy MakeImageCopy(const VideoCommon::ImageCopy& copy,
                                        VkImageAspectFlags aspect_mask) noexcept {
    return VkImageCopy{
        .srcSubresource = MakeImageSubresourceLayers(copy.src_subresource, aspect_mask),
        .srcOffset = MakeOffset3D(copy.src_offset),
        .dstSubresource = MakeImageSubresourceLayers(copy.dst_subresource, aspect_mask),
        .dstOffset = MakeOffset3D(copy.dst_offset),
        .extent = MakeExtent3D(copy.extent),
    };
}

[[nodiscard]] VkBufferImageCopy MakeBufferImageCopy(const VideoCommon::ImageCopy& copy, bool is_src,
                                                    VkImageAspectFlags aspect_mask) noexcept {
    return VkBufferImageCopy{
        .bufferOffset = 0,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource = MakeImageSubresourceLayers(
            is_src ? copy.src_subresource : copy.dst_subresource, aspect_mask),
        .imageOffset = MakeOffset3D(is_src ? copy.src_offset : copy.dst_offset),
        .imageExtent = MakeExtent3D(copy.extent),
    };
}

[[maybe_unused]] [[nodiscard]] boost::container::small_vector<VkBufferCopy, 16>
TransformBufferCopies(std::span<const VideoCommon::BufferCopy> copies, size_t buffer_offset) {
    boost::container::small_vector<VkBufferCopy, 16> result(copies.size());
    std::ranges::transform(
        copies, result.begin(), [buffer_offset](const VideoCommon::BufferCopy& copy) {
            return VkBufferCopy{
                .srcOffset = static_cast<VkDeviceSize>(copy.src_offset + buffer_offset),
                .dstOffset = static_cast<VkDeviceSize>(copy.dst_offset),
                .size = static_cast<VkDeviceSize>(copy.size),
            };
        });
    return result;
}

[[nodiscard]] boost::container::small_vector<VkBufferImageCopy, 16> TransformBufferImageCopies(
    std::span<const BufferImageCopy> copies, size_t buffer_offset, VkImageAspectFlags aspect_mask) {
    struct Maker {
        VkBufferImageCopy operator()(const BufferImageCopy& copy) const {
            return VkBufferImageCopy{
                .bufferOffset = copy.buffer_offset + buffer_offset,
                .bufferRowLength = copy.buffer_row_length,
                .bufferImageHeight = copy.buffer_image_height,
                .imageSubresource =
                    {
                        .aspectMask = aspect_mask,
                        .mipLevel = static_cast<u32>(copy.image_subresource.base_level),
                        .baseArrayLayer = static_cast<u32>(copy.image_subresource.base_layer),
                        .layerCount = static_cast<u32>(copy.image_subresource.num_layers),
                    },
                .imageOffset =
                    {
                        .x = copy.image_offset.x,
                        .y = copy.image_offset.y,
                        .z = copy.image_offset.z,
                    },
                .imageExtent =
                    {
                        .width = copy.image_extent.width,
                        .height = copy.image_extent.height,
                        .depth = copy.image_extent.depth,
                    },
            };
        }
        size_t buffer_offset;
        VkImageAspectFlags aspect_mask;
    };
    if (aspect_mask == (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) {
        boost::container::small_vector<VkBufferImageCopy, 16> result(copies.size() * 2);
        std::ranges::transform(copies, result.begin(),
                               Maker{buffer_offset, VK_IMAGE_ASPECT_DEPTH_BIT});
        std::ranges::transform(copies, result.begin() + copies.size(),
                               Maker{buffer_offset, VK_IMAGE_ASPECT_STENCIL_BIT});
        return result;
    } else {
        boost::container::small_vector<VkBufferImageCopy, 16> result(copies.size());
        std::ranges::transform(copies, result.begin(), Maker{buffer_offset, aspect_mask});
        return result;
    }
}

[[nodiscard]] VkImageSubresourceRange MakeSubresourceRange(VkImageAspectFlags aspect_mask,
                                                           const SubresourceRange& range) {
    return VkImageSubresourceRange{
        .aspectMask = aspect_mask,
        .baseMipLevel = static_cast<u32>(range.base.level),
        .levelCount = static_cast<u32>(range.extent.levels),
        .baseArrayLayer = static_cast<u32>(range.base.layer),
        .layerCount = static_cast<u32>(range.extent.layers),
    };
}

[[nodiscard]] VkImageSubresourceRange MakeSubresourceRange(const ImageView* image_view) {
    SubresourceRange range = image_view->range;
    if (True(image_view->flags & VideoCommon::ImageViewFlagBits::Slice)) {
        // Slice image views always affect a single layer, but their subresource range corresponds
        // to the slice. Override the value to affect a single layer.
        range.base.layer = 0;
        range.extent.layers = 1;
    }
    return MakeSubresourceRange(ImageAspectMask(image_view->format), range);
}

[[nodiscard]] VkImageSubresourceLayers MakeSubresourceLayers(const ImageView* image_view) {
    return VkImageSubresourceLayers{
        .aspectMask = ImageAspectMask(image_view->format),
        .mipLevel = static_cast<u32>(image_view->range.base.level),
        .baseArrayLayer = static_cast<u32>(image_view->range.base.layer),
        .layerCount = static_cast<u32>(image_view->range.extent.layers),
    };
}

[[nodiscard]] SwizzleSource ConvertGreenRed(SwizzleSource value) {
    switch (value) {
    case SwizzleSource::G:
        return SwizzleSource::R;
    default:
        return value;
    }
}

[[nodiscard]] SwizzleSource SwapBlueRed(SwizzleSource value) {
    switch (value) {
    case SwizzleSource::R:
        return SwizzleSource::B;
    case SwizzleSource::B:
        return SwizzleSource::R;
    default:
        return value;
    }
}

[[nodiscard]] SwizzleSource SwapGreenRed(SwizzleSource value) {
    switch (value) {
    case SwizzleSource::R:
        return SwizzleSource::G;
    case SwizzleSource::G:
        return SwizzleSource::R;
    default:
        return value;
    }
}

[[nodiscard]] SwizzleSource SwapSpecial(SwizzleSource value) {
    switch (value) {
    case SwizzleSource::A:
        return SwizzleSource::R;
    case SwizzleSource::R:
        return SwizzleSource::A;
    case SwizzleSource::G:
        return SwizzleSource::B;
    case SwizzleSource::B:
        return SwizzleSource::G;
    default:
        return value;
    }
}
struct RangedBarrierRange {
    u32 min_mip = (std::numeric_limits<u32>::max)();
    u32 max_mip = (std::numeric_limits<u32>::min)();
    u32 min_layer = (std::numeric_limits<u32>::max)();
    u32 max_layer = (std::numeric_limits<u32>::min)();

    void AddLayers(const VkImageSubresourceLayers& layers) {
        min_mip = (std::min)(min_mip, layers.mipLevel);
        max_mip = (std::max)(max_mip, layers.mipLevel + 1);
        min_layer = (std::min)(min_layer, layers.baseArrayLayer);
        max_layer = (std::max)(max_layer, layers.baseArrayLayer + layers.layerCount);
    }

    VkImageSubresourceRange SubresourceRange(VkImageAspectFlags aspect_mask) const noexcept {
        return VkImageSubresourceRange{
            .aspectMask = aspect_mask,
            .baseMipLevel = min_mip,
            .levelCount = max_mip - min_mip,
            .baseArrayLayer = min_layer,
            .layerCount = max_layer - min_layer,
        };
    }
};
void CopyBufferToImage(vk::CommandBuffer cmdbuf, VkBuffer src_buffer, VkImage image,
                       VkImageAspectFlags aspect_mask, bool is_initialized,
                       std::span<const VkBufferImageCopy> copies) {
    static constexpr VkAccessFlags WRITE_ACCESS_FLAGS =
                                           VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                           VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    static constexpr VkAccessFlags READ_ACCESS_FLAGS = VK_ACCESS_SHADER_READ_BIT |
                                                       VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                                       VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT;

    //  Compute exact mip/layer range being written to
    RangedBarrierRange range;
    for (const auto& region : copies) {
        range.AddLayers(region.imageSubresource);
    }
    const VkImageSubresourceRange subresource_range = range.SubresourceRange(aspect_mask);

    const VkImageMemoryBarrier read_barrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = WRITE_ACCESS_FLAGS,
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout = is_initialized ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image,
            .subresourceRange = subresource_range,
    };

    const VkImageMemoryBarrier write_barrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = WRITE_ACCESS_FLAGS | READ_ACCESS_FLAGS,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image,
            .subresourceRange = subresource_range,
    };

    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                           VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                           read_barrier);
    cmdbuf.CopyBufferToImage(src_buffer, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, copies);
    // TODO: Move this to another API
    cmdbuf.PipelineBarrier(
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            0, nullptr, nullptr, write_barrier);
}

[[nodiscard]] VkImageBlit MakeImageBlit(const Region2D& dst_region, const Region2D& src_region,
                                        const VkImageSubresourceLayers& dst_layers,
                                        const VkImageSubresourceLayers& src_layers) {
    return VkImageBlit{
        .srcSubresource = src_layers,
        .srcOffsets =
            {
                {
                    .x = src_region.start.x,
                    .y = src_region.start.y,
                    .z = 0,
                },
                {
                    .x = src_region.end.x,
                    .y = src_region.end.y,
                    .z = 1,
                },
            },
        .dstSubresource = dst_layers,
        .dstOffsets =
            {
                {
                    .x = dst_region.start.x,
                    .y = dst_region.start.y,
                    .z = 0,
                },
                {
                    .x = dst_region.end.x,
                    .y = dst_region.end.y,
                    .z = 1,
                },
            },
    };
}

[[nodiscard]] bool HaveSameExtent(const Region2D& dst_region, const Region2D& src_region) {
    return dst_region.end.x - dst_region.start.x == src_region.end.x - src_region.start.x &&
           dst_region.end.y - dst_region.start.y == src_region.end.y - src_region.start.y;
}

[[nodiscard]] VkImageResolve MakeImageResolve(const Region2D& dst_region,
                                              const Region2D& src_region,
                                              const VkImageSubresourceLayers& dst_layers,
                                              const VkImageSubresourceLayers& src_layers) {
    return VkImageResolve{
        .srcSubresource = src_layers,
        .srcOffset =
            {
                .x = src_region.start.x,
                .y = src_region.start.y,
                .z = 0,
            },
        .dstSubresource = dst_layers,
        .dstOffset =
            {
                .x = dst_region.start.x,
                .y = dst_region.start.y,
                .z = 0,
            },
        .extent =
            {
                .width = static_cast<u32>(dst_region.end.x - dst_region.start.x),
                .height = static_cast<u32>(dst_region.end.y - dst_region.start.y),
                .depth = 1,
            },
    };
}

void TryTransformSwizzleIfNeeded(PixelFormat format, std::array<SwizzleSource, 4>& swizzle,
                                 bool emulate_bgr565, bool emulate_a4b4g4r4) {
    switch (format) {
    case PixelFormat::A1B5G5R5_UNORM:
        std::ranges::transform(swizzle, swizzle.begin(), SwapBlueRed);
        break;
    case PixelFormat::B5G6R5_UNORM:
        if (emulate_bgr565) {
            std::ranges::transform(swizzle, swizzle.begin(), SwapBlueRed);
        }
        break;
    case PixelFormat::A5B5G5R1_UNORM:
        std::ranges::transform(swizzle, swizzle.begin(), SwapSpecial);
        break;
    case PixelFormat::G4R4_UNORM:
        std::ranges::transform(swizzle, swizzle.begin(), SwapGreenRed);
        break;
    case PixelFormat::A4B4G4R4_UNORM:
        if (emulate_a4b4g4r4) {
            std::ranges::reverse(swizzle);
        }
        break;
    default:
        break;
    }
}



[[nodiscard]] VkFormat Format(Shader::ImageFormat format) {
    switch (format) {
    case Shader::ImageFormat::Typeless:
        break;
    case Shader::ImageFormat::R8_SINT:
        return VK_FORMAT_R8_SINT;
    case Shader::ImageFormat::R8_UINT:
        return VK_FORMAT_R8_UINT;
    case Shader::ImageFormat::R16_UINT:
        return VK_FORMAT_R16_UINT;
    case Shader::ImageFormat::R16_SINT:
        return VK_FORMAT_R16_SINT;
    case Shader::ImageFormat::R32_UINT:
        return VK_FORMAT_R32_UINT;
    case Shader::ImageFormat::R32G32_UINT:
        return VK_FORMAT_R32G32_UINT;
    case Shader::ImageFormat::R32G32B32A32_UINT:
        return VK_FORMAT_R32G32B32A32_UINT;
    }
    ASSERT_MSG(false, "Invalid image format={}", format);
    return VK_FORMAT_R32_UINT;
}

/// Copies every level and layer of a color image into another of the same creation info (`info`
/// as given to MakeImage), whose previous contents are discarded. Both are in the general
/// layout before and after.
void CopyWholeImage(Scheduler& scheduler, VkImage src_image, VkImage dst_image,
                    const ImageInfo& info) {
    const auto [samples_x, samples_y] = VideoCommon::SamplesLog2(info.num_samples);
    const u32 width = info.size.width >> samples_x;
    const u32 height = info.size.height >> samples_y;
    const u32 depth = info.size.depth;
    const bool is_3d = info.type == ImageType::e3D;
    const s32 levels = info.resources.levels;
    const u32 layers = static_cast<u32>(info.resources.layers);
    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([src_image, dst_image, width, height, depth, is_3d, levels,
                      layers](vk::CommandBuffer cmdbuf) {
        boost::container::small_vector<VkImageCopy, 16> regions;
        for (s32 level = 0; level < levels; ++level) {
            const VkImageSubresourceLayers subresource{
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .mipLevel = static_cast<u32>(level),
                .baseArrayLayer = 0,
                .layerCount = layers,
            };
            regions.push_back({
                .srcSubresource = subresource,
                .srcOffset = {0, 0, 0},
                .dstSubresource = subresource,
                .dstOffset = {0, 0, 0},
                .extent{
                    .width = (std::max)(1U, width >> level),
                    .height = (std::max)(1U, height >> level),
                    .depth = is_3d ? (std::max)(1U, depth >> level) : 1U,
                },
            });
        }
        const VkImageSubresourceRange range{
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = VK_REMAINING_MIP_LEVELS,
            .baseArrayLayer = 0,
            .layerCount = VK_REMAINING_ARRAY_LAYERS,
        };
        const auto barrier = [&range](VkImage image, VkAccessFlags src, VkAccessFlags dst,
                                      VkImageLayout old_layout, VkImageLayout new_layout) {
            return VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = src,
                .dstAccessMask = dst,
                .oldLayout = old_layout,
                .newLayout = new_layout,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = image,
                .subresourceRange = range,
            };
        };
        const std::array read_barriers{
            barrier(src_image, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                    VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
            barrier(dst_image, 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
        };
        const std::array write_barriers{
            barrier(src_image, 0, 0, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_IMAGE_LAYOUT_GENERAL),
            barrier(dst_image, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL),
        };
        cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                               VK_PIPELINE_STAGE_TRANSFER_BIT, 0, nullptr, nullptr, read_barriers);
        cmdbuf.CopyImage(src_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_image,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, regions);
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, vk::PIPELINE_STAGE_GRAPHICS_COMPUTE,
                               0, nullptr, nullptr, write_barriers);
    });
}

void BlitScale(Scheduler& scheduler, VkImage src_image, VkImage dst_image, const ImageInfo& info,
               VkImageAspectFlags aspect_mask, const Settings::ResolutionScalingInfo& resolution,
               bool up_scaling = true) {
    const bool is_2d = info.type == ImageType::e2D;
    const auto resources = info.resources;
    const VkExtent2D extent{
        .width = info.size.width,
        .height = info.size.height,
    };
    // Depth and integer formats must use NEAREST filter for blits.
    const bool is_color{aspect_mask == VK_IMAGE_ASPECT_COLOR_BIT};
    const bool is_bilinear{is_color && !IsPixelFormatInteger(info.format)};
    const VkFilter vk_filter = is_bilinear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;

    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([dst_image, src_image, extent, resources, aspect_mask, resolution, is_2d,
                      vk_filter, up_scaling](vk::CommandBuffer cmdbuf) {
        const u32 scaled_width = resolution.ScaleUp(extent.width);
        const u32 scaled_height = is_2d ? resolution.ScaleUp(extent.height) : extent.height;
        const VkOffset2D src_size{
            .x = static_cast<s32>(up_scaling ? extent.width : scaled_width),
            .y = static_cast<s32>(up_scaling ? extent.height : scaled_height),
        };
        const VkOffset2D dst_size{
            .x = static_cast<s32>(up_scaling ? scaled_width : extent.width),
            .y = static_cast<s32>(up_scaling ? scaled_height : extent.height),
        };
        boost::container::small_vector<VkImageBlit, 4> regions;
        regions.reserve(resources.levels);
        for (s32 level = 0; level < resources.levels; level++) {
            regions.push_back({
                .srcSubresource{
                    .aspectMask = aspect_mask,
                    .mipLevel = static_cast<u32>(level),
                    .baseArrayLayer = 0,
                    .layerCount = static_cast<u32>(resources.layers),
                },
                .srcOffsets{
                    {
                        .x = 0,
                        .y = 0,
                        .z = 0,
                    },
                    {
                        .x = (std::max)(1, src_size.x >> level),
                        .y = (std::max)(1, src_size.y >> level),
                        .z = 1,
                    },
                },
                .dstSubresource{
                    .aspectMask = aspect_mask,
                    .mipLevel = static_cast<u32>(level),
                    .baseArrayLayer = 0,
                    .layerCount = static_cast<u32>(resources.layers),
                },
                .dstOffsets{
                    {
                        .x = 0,
                        .y = 0,
                        .z = 0,
                    },
                    {
                        .x = (std::max)(1, dst_size.x >> level),
                        .y = (std::max)(1, dst_size.y >> level),
                        .z = 1,
                    },
                },
            });
        }
        const VkImageSubresourceRange subresource_range{
            .aspectMask = aspect_mask,
            .baseMipLevel = 0,
            .levelCount = VK_REMAINING_MIP_LEVELS,
            .baseArrayLayer = 0,
            .layerCount = VK_REMAINING_ARRAY_LAYERS,
        };
        const std::array read_barriers{
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = src_image,
                .subresourceRange = subresource_range,
            },
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT |
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, // Discard contents
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dst_image,
                .subresourceRange = subresource_range,
            },
        };
        const std::array write_barriers{
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = 0,
                .dstAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = src_image,
                .subresourceRange = subresource_range,
            },
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dst_image,
                .subresourceRange = subresource_range,
            },
        };
        cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       0, nullptr, nullptr, read_barriers);
        cmdbuf.BlitImage(src_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_image,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, regions, vk_filter);
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, vk::PIPELINE_STAGE_GRAPHICS_COMPUTE,
                       0, nullptr, nullptr, write_barriers);
    });
}
} // Anonymous namespace

TextureCacheRuntime::TextureCacheRuntime(const Device& device_, Scheduler& scheduler_,
                                         MemoryAllocator& memory_allocator_,
                                         StagingBufferPool& staging_buffer_pool_,
                                         BlitImageHelper& blit_image_helper_,
                                         RenderPassCache& render_pass_cache_,
                                         DescriptorPool& descriptor_pool,
                                         ComputePassDescriptorQueue& compute_pass_descriptor_queue)
    : device{device_}, scheduler{scheduler_}, memory_allocator{memory_allocator_},
      staging_buffer_pool{staging_buffer_pool_}, sparse_tiles{device_},
      blit_image_helper{blit_image_helper_}, render_pass_cache{render_pass_cache_},
      vic_descriptor_pool{descriptor_pool}, vic_descriptor_queue{compute_pass_descriptor_queue},
      resolution{Settings::values.resolution_info} {
    surface_logical = SurfaceLogicalEnabled(device);
    // The texture cache's side of the surface model, only with these shaders.
    VideoCommon::SetSurfaceModelActive(surface_logical);
    if (surface_logical) {
        LOG_INFO(Render_Vulkan, "Surface model: textures may be read as part of a larger image");
    }
    if (GpuTextureTable::RequestedMode() != 0) {
        if (GpuTextureTable::Supported(device)) {
            gpu_table.emplace(device, memory_allocator);
            const char* const verify = std::getenv("EDEN_GPU_TABLE_VERIFY");
            table_verify = verify != nullptr && verify[0] != '0';
        } else {
            LOG_WARNING(Render_Vulkan, "GPU texture table requested but not supported");
        }
    }
    if (Settings::values.accelerate_astc.GetValue() == Settings::AstcDecodeMode::Gpu) {
        astc_decoder_pass.emplace(device, scheduler, descriptor_pool, staging_buffer_pool,
                                  compute_pass_descriptor_queue, memory_allocator);
    }
    bl2d_buffer_unswizzle_pass.emplace(device, scheduler, descriptor_pool, staging_buffer_pool,
                                       compute_pass_descriptor_queue);
    // BCn payloads are read straight into cached staging memory when the device has a cached,
    // coherent host type (desktop GPUs); otherwise through a copy into the upload kind.
    const auto memory_properties = device.GetPhysical().GetMemoryProperties().memoryProperties;
    static constexpr VkMemoryPropertyFlags cached_coherent = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                                             VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    bcn_cached_staging = std::ranges::any_of(
        std::span(memory_properties.memoryTypes, memory_properties.memoryTypeCount),
        [](const VkMemoryType& type) {
            return (type.propertyFlags & cached_coherent) == cached_coherent;
        });
    // The fill workers start with the first BCn upload (UploadBcn). Ticket 0 means nothing was
    // ever queued: then a submission takes no lock and waits for nothing. A ticket above 0 was
    // taken after the workers were made, on this thread, before the submission was recorded.
    scheduler.SetPreSubmitWait([this] { return bcn_fill ? bcn_fill->Ticket() : 0; },
                               [this](u64 ticket) {
                                   if (ticket != 0) {
                                       bcn_fill->WaitFor(ticket);
                                   }
                               });
    if (!device.IsKhrImageFormatListSupported()) {
        return;
    }
    for (size_t index_a = 0; index_a < VideoCore::Surface::MaxPixelFormat; index_a++) {
        const auto image_format = static_cast<PixelFormat>(index_a);
        if (IsPixelFormatASTC(image_format) && !device.IsOptimalAstcSupported()) {
            view_formats[index_a].push_back(VK_FORMAT_A8B8G8R8_UNORM_PACK32);
        }
        for (size_t index_b = 0; index_b < VideoCore::Surface::MaxPixelFormat; index_b++) {
            const auto view_format = static_cast<PixelFormat>(index_b);
            if (VideoCore::Surface::IsViewCompatible(image_format, view_format, false, true)) {
                const auto view_info =
                    MaxwellToVK::SurfaceFormat(device, FormatType::Optimal, true, view_format);
                view_formats[index_a].push_back(view_info.format);
            }
        }
    }

    if (Settings::values.gpu_unswizzle_enabled.GetValue()) {
        bl3d_unswizzle_pass.emplace(device, scheduler, descriptor_pool,
                                   staging_buffer_pool, compute_pass_descriptor_queue);
    }
}

bool TextureCacheRuntime::CanRenderVic(const Image& image) const {
    const auto format = MaxwellToVK::SurfaceFormat(device, FormatType::Optimal, true,
                                                   VicStoragePixelFormat(image.info.format));
    const auto native =
        MaxwellToVK::SurfaceFormat(device, FormatType::Optimal, false, image.info.format);
    const auto& formats = view_formats[static_cast<size_t>(image.info.format)];
    return (image.UsageFlags() & VK_IMAGE_USAGE_STORAGE_BIT) != 0 && format.storage &&
           (format.format == native.format ||
            std::find(formats.begin(), formats.end(), format.format) != formats.end()) &&
           device.IsFormatSupported(format.format, VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT,
                                    FormatType::Optimal);
}

std::optional<TextureCacheRuntime::VicInputs> TextureCacheRuntime::PrepareVicInputs(
    const Tegra::Host1x::VicGpuJob& job) {
    RetireVicResources();
    const auto previous = vic_surfaces.find(job.state.get());
    u64 output_bytes =
        std::max<u64>(u64(job.params.width) * job.params.height * 8, job.initial_surface.size());
    u64 raw_bytes = std::max<u64>(8, job.initial_slot.size());
    if (previous != vic_surfaces.end() && !previous->second.owner.expired()) {
        output_bytes = (std::max)(output_bytes, previous->second.size);
        raw_bytes = (std::max)(raw_bytes, previous->second.slot_size);
    }
    for (const auto& stage : job.stages) {
        raw_bytes =
            (std::max)(raw_bytes, u64(stage.params.input_width) * stage.params.input_height * 8);
        if (stage.raw_read_pixels > raw_bytes / 8)
            return std::nullopt;
    }
    if ((std::max)(output_bytes, raw_bytes) > device.GetMaxStorageBufferRange())
        return std::nullopt;
    VicInputs inputs;
    for (const auto& stage : job.stages) {
        std::shared_ptr<VicImportedFrame> imported;
        if (stage.frame->IsHardwareDecoded()) {
            std::string reason;
            imported = VicImportedFrame::Import(device, stage.frame, reason, vic_view_cache);
            if (!imported && reason != vic_last_import_failure) {
                vic_last_import_failure = reason;
                LOG_INFO(HW_GPU, "VIC zero-copy fallback: {}", reason);
            }
        }
        if (!imported) {
            if (!stage.frame->EnsureSoftwareFrame())
                return std::nullopt;
            const auto& p = stage.read_params;
            if (std::abs(s64(stage.frame->GetStride(0))) < p.y_stride ||
                std::abs(s64(stage.frame->GetStride(1))) < p.uv_stride ||
                ((p.planar & 1) && std::abs(s64(stage.frame->GetStride(2))) < p.uv_stride))
                return std::nullopt;
        }
        inputs.push_back(std::move(imported));
    }
    return inputs;
}

void TextureCacheRuntime::RenderVic(std::span<Image*> images, const Tegra::Host1x::VicGpuJob& job,
                                    const VicInputs& inputs) {
    auto& surface = vic_surfaces[job.state.get()];
    // A new channel may reuse the address of a state whose last commands are still in flight.
    if (surface.owner.expired()) {
        if (surface.buffer)
            retired_vic_buffers.push_back({surface.tick, std::move(surface.buffer)});
        if (surface.slot_buffer)
            retired_vic_buffers.push_back({surface.tick, std::move(surface.slot_buffer)});
        surface = {};
    }
    const u64 bytes = u64(job.params.width) * job.params.height * 8;
    const u64 output_capacity = std::max<u64>({surface.size, bytes, job.initial_surface.size()});
    u64 raw_capacity = std::max<u64>({8, surface.slot_size, job.initial_slot.size()});
    for (const auto& stage : job.stages)
        raw_capacity =
            (std::max)(raw_capacity, u64(stage.params.input_width) * stage.params.input_height * 8);
    const auto grow = [&](vk::Buffer& target, u64& capacity, u64 requested) {
        if (capacity >= requested)
            return;
        auto previous = std::move(target);
        const VkBufferCreateInfo ci{
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = requested,
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };
        target = memory_allocator.CreateBuffer(ci, MemoryUsage::DeviceLocal);
        if (previous) {
            scheduler.RequestOutsideRenderPassOperationContext();
            scheduler.Record(
                [src = *previous, dst = *target, size = capacity](vk::CommandBuffer cmdbuf) {
                    const VkMemoryBarrier barrier{
                        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                    };
                    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0, barrier);
                    cmdbuf.CopyBuffer(src, dst, VkBufferCopy{.size = size});
                });
            retired_vic_buffers.push_back({scheduler.CurrentTick(), std::move(previous)});
        }
        capacity = requested;
    };
    grow(surface.buffer, surface.size, output_capacity);
    grow(surface.slot_buffer, surface.slot_size, raw_capacity);
    surface.owner = job.state;
    const VkBuffer buffer = *surface.buffer;
    const VkBuffer raw_buffer = *surface.slot_buffer;
    const auto initialize = [&](std::span<const u8> data, VkBuffer destination) {
        if (data.empty())
            return;
        auto staging = UploadStagingBuffer(data.size());
        std::memcpy(staging.mapped_span.data(), data.data(), data.size());
        scheduler.RequestOutsideRenderPassOperationContext();
        scheduler.Record([src = staging.buffer, offset = staging.offset, destination,
                          size = data.size()](vk::CommandBuffer cmdbuf) {
            const VkMemoryBarrier barrier{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            };
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT, 0, barrier);
            cmdbuf.CopyBuffer(src, destination, VkBufferCopy{.srcOffset = offset, .size = size});
        });
    };
    initialize(job.initial_surface, buffer);
    initialize(job.initial_slot, raw_buffer);
    if (!vic_pass)
        vic_pass.emplace(device, scheduler, vic_descriptor_pool, vic_descriptor_queue);
    StagingBufferRef last;
    bool have_upload = false;
    for (size_t index = 0; index < job.stages.size(); ++index) {
        const auto& slot = job.stages[index];
        const auto& frame = *slot.frame;
        auto p = slot.read_params;
        ++vic_input_count;
        if (inputs[index]) {
            if (!vic_import_pass) {
                vic_import_pass.emplace(device, scheduler, vic_descriptor_pool,
                                        vic_descriptor_queue, true);
                const VkSamplerCreateInfo sampler{
                    .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
                    .magFilter = VK_FILTER_NEAREST,
                    .minFilter = VK_FILTER_NEAREST,
                    .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                    .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                    .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                    .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                    .borderColor = VK_BORDER_COLOR_INT_TRANSPARENT_BLACK,
                };
                vic_import_sampler = device.GetLogical().CreateSampler(sampler);
            }
            auto& imported = inputs[index];
            imported->Acquire(scheduler);
            if (p.work_width && p.work_height)
                vic_import_pass->RunTextures(*images.front(), imported->Views(),
                                             *vic_import_sampler, buffer, surface.size, raw_buffer,
                                             surface.slot_size, p);
            imported->Release(scheduler);
            pending_vic_imports.push_back({scheduler.CurrentTick(), imported});
            ++vic_import_count;
        } else {
            const u32 size = Common::AlignUp(((p.planar & 1) ? p.v_offset : p.u_offset) +
                                                 p.uv_stride * ((p.input_height + 1) / 2),
                                             4U);
            auto staging = UploadStagingBuffer(size);
            for (u32 plane = 0; plane < ((p.planar & 1) ? 3U : 2U); ++plane) {
                const u32 rows = plane ? (p.input_height + 1) / 2 : p.input_height;
                const u32 stride = plane ? p.uv_stride : p.y_stride;
                const u32 base = plane == 0 ? 0 : plane == 1 ? p.u_offset : p.v_offset;
                for (u32 row = 0; row < rows; ++row) {
                    std::memcpy(staging.mapped_span.data() + base + size_t(row) * stride,
                                frame.GetPlane(plane) + ptrdiff_t(row) * frame.GetStride(plane),
                                stride);
                }
            }
            if (p.work_width && p.work_height)
                vic_pass->Run(*images.front(), staging, buffer, surface.size, raw_buffer,
                              surface.slot_size, p);
            last = staging;
            have_upload = true;
            vic_yuv_upload_bytes += size;
        }
        auto blend = slot.params;
        if (blend.work_width && blend.work_height) {
            if (!have_upload) {
                last = UploadStagingBuffer(4);
                have_upload = true;
            }
            vic_pass->Run(*images.front(), last, buffer, surface.size, raw_buffer,
                          surface.slot_size, blend);
        }
        if (vic_input_count <= 4 || vic_input_count % 120 == 0) {
            LOG_INFO(HW_GPU,
                     "VIC inputs: {} zero-copy of {}, {} YUV upload bytes, {} CPU downloads, {} "
                     "imports pending",
                     vic_import_count, vic_input_count, vic_yuv_upload_bytes,
                     FFmpeg::Frame::CpuDownloadCount(), pending_vic_imports.size());
        }
    }
    if (!have_upload) {
        // Packing reads only the persistent surface. A valid descriptor is still required.
        last = UploadStagingBuffer(4);
    }
    if (job.clear_surface) {
        auto clear = job.params;
        clear.flags = 512;
        clear.work_width = clear.width;
        clear.work_height = clear.height;
        vic_pass->Run(*images.front(), last, buffer, surface.size, raw_buffer, surface.slot_size,
                      clear);
    }
    for (size_t n = 0; n < images.size(); ++n) {
        auto params = job.params;
        params.work_width = job.targets[n].width;
        params.work_height = job.targets[n].height;
        params.input_height = job.targets[0].height;
        params.flags |= 8;
        if (job.targets[n].components == 1)
            params.flags |= 16;
        if (job.targets[n].components == 2)
            params.flags |= 32 | (job.chroma_odd_rows ? 64 : 0);
        if (VicStoragePixelFormat(images[n]->info.format) == PixelFormat::B8G8R8A8_UNORM)
            params.flags |= 4;
        vic_pass->Run(*images[n], last, buffer, surface.size, raw_buffer, surface.slot_size,
                      params);
    }
    surface.tick = scheduler.CurrentTick();
}

bool TextureCacheRuntime::ReadVicSurface(const std::shared_ptr<Tegra::Host1x::VicGpuState>& state,
                                         std::span<u8> bytes, bool raw_slot) {
    const auto it = vic_surfaces.find(state.get());
    if (it == vic_surfaces.end() || it->second.owner.expired() ||
        (raw_slot ? it->second.slot_size : it->second.size) < bytes.size())
        return false;
    auto download = DownloadStagingBuffer(bytes.size());
    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([buffer = raw_slot ? *it->second.slot_buffer : *it->second.buffer,
                      dst = download.buffer, offset = download.offset,
                      size = bytes.size()](vk::CommandBuffer cmdbuf) {
        const VkMemoryBarrier barrier{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, barrier);
        cmdbuf.CopyBuffer(buffer, dst,
                          VkBufferCopy{.srcOffset = 0, .dstOffset = offset, .size = size});
    });
    it->second.tick = scheduler.CurrentTick();
    scheduler.Finish();
    std::memcpy(bytes.data(), download.mapped_span.data(), bytes.size());
    return true;
}

TextureCacheRuntime::~TextureCacheRuntime() {
    u64 last_vic_tick{};
    for (const auto& pending : pending_vic_imports)
        last_vic_tick = (std::max)(last_vic_tick, pending.tick);
    for (const auto& pending : retired_vic_buffers)
        last_vic_tick = (std::max)(last_vic_tick, pending.tick);
    for (const auto& [key, surface] : vic_surfaces)
        last_vic_tick = (std::max)(last_vic_tick, surface.tick);
    if (!scheduler.IsFree(last_vic_tick))
        scheduler.Finish();
    pending_vic_imports.clear();
    scheduler.SetPreSubmitWait({}, {});
}

void TextureCacheRuntime::Finish() {
    scheduler.Finish();
}

StagingBufferRef TextureCacheRuntime::UploadStagingBuffer(size_t size, bool deferred) {
    return staging_buffer_pool.Request(size, MemoryUsage::Upload, deferred);
}

StagingBufferRef TextureCacheRuntime::DownloadStagingBuffer(size_t size, bool deferred) {
    return staging_buffer_pool.Request(size, MemoryUsage::Download, deferred);
}

void TextureCacheRuntime::FreeDeferredStagingBuffer(StagingBufferRef& ref) {
    staging_buffer_pool.FreeDeferred(ref);
}

bool TextureCacheRuntime::ShouldReinterpret(Image& dst, Image& src) {
    if (VideoCore::Surface::GetFormatType(dst.info.format) ==
            VideoCore::Surface::SurfaceType::DepthStencil &&
        !device.IsExtShaderStencilExportSupported()) {
        return true;
    }

    if (VideoCore::Surface::GetFormatType(src.info.format) ==
            VideoCore::Surface::SurfaceType::DepthStencil &&
        !device.IsExtShaderStencilExportSupported()) {
        return true;
    }

    if (dst.info.format == PixelFormat::D32_FLOAT_S8_UINT ||
        src.info.format == PixelFormat::D32_FLOAT_S8_UINT) {
        return true;
    }
    return false;
}

VkBuffer TextureCacheRuntime::GetTemporaryBuffer(size_t needed_size) {
    const auto level = (8 * sizeof(size_t)) - std::countl_zero(needed_size - 1ULL);
    if (buffers[level]) {
        return *buffers[level];
    }
    const auto new_size = Common::NextPow2(needed_size);
    static constexpr VkBufferUsageFlags flags =
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
        VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT;
    const VkBufferCreateInfo temp_ci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .size = new_size,
        .usage = flags,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    buffers[level] = memory_allocator.CreateBuffer(temp_ci, MemoryUsage::DeviceLocal);
    return *buffers[level];
}

VkImageView TextureCacheRuntime::GetOrCreateResolveShadow(VkImage msaa_image, VkFormat format,
                                                          VkExtent2D extent, u32 layers,
                                                          VkImageAspectFlags aspect_mask) {
    ResolveShadow& shadow = resolve_shadows[msaa_image];
    if (shadow.image && shadow.format == format && shadow.extent.width == extent.width &&
        shadow.extent.height == extent.height && shadow.layers == layers &&
        shadow.aspect_mask == aspect_mask) {
        return *shadow.view;
    }
    VkImageUsageFlags shadow_usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if ((aspect_mask & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0) {
        shadow_usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    } else {
        shadow_usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    }
    if (shadow.image) {
        pending_resolve_shadows.emplace_back(scheduler.CurrentTick(), std::move(shadow));
    }
    shadow.image = memory_allocator.CreateImage(VkImageCreateInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = format,
        .extent = {extent.width, extent.height, 1},
        .mipLevels = 1,
        .arrayLayers = layers,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = shadow_usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    });
    shadow.view = device.GetLogical().CreateImageView(VkImageViewCreateInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .image = *shadow.image,
        .viewType = layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D,
        .format = format,
        .components{},
        .subresourceRange{
            .aspectMask = aspect_mask,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = layers,
        },
    });
    shadow.format = format;
    shadow.extent = extent;
    shadow.layers = layers;
    shadow.aspect_mask = aspect_mask;
    shadow.up_to_date = false;
    return *shadow.view;
}

VkImageView TextureCacheRuntime::GetOrCreateTirColorScratch(VkImage color_image, VkFormat format,
                                                            VkExtent2D extent, u32 layers,
                                                            VkSampleCountFlagBits samples) {
    TirColorScratch& scratch = tir_color_scratch[color_image];
    if (scratch.image && scratch.format == format && scratch.extent.width == extent.width &&
        scratch.extent.height == extent.height && scratch.layers == layers &&
        scratch.samples == samples) {
        return *scratch.view;
    }
    if (scratch.image) {
        scheduler.Finish();
    }
    scratch.image = memory_allocator.CreateImage(VkImageCreateInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = format,
        .extent = {extent.width, extent.height, 1},
        .mipLevels = 1,
        .arrayLayers = layers,
        .samples = samples,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    });
    scratch.view = device.GetLogical().CreateImageView(VkImageViewCreateInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .image = *scratch.image,
        .viewType = layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D,
        .format = format,
        .components{},
        .subresourceRange{
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = layers,
        },
    });
    scratch.format = format;
    scratch.extent = extent;
    scratch.layers = layers;
    scratch.samples = samples;
    return *scratch.view;
}

const TextureCacheRuntime::ResolveShadow* TextureCacheRuntime::GetValidResolveShadow(
    VkImage msaa_image) const {
    const auto it = resolve_shadows.find(msaa_image);
    if (it == resolve_shadows.end() || !it->second.up_to_date || !it->second.image) {
        return nullptr;
    }
    return &it->second;
}

void TextureCacheRuntime::MarkResolveShadowUpToDate(VkImage msaa_image) {
    const auto it = resolve_shadows.find(msaa_image);
    if (it != resolve_shadows.end()) {
        it->second.up_to_date = true;
    }
}

void TextureCacheRuntime::InvalidateResolveShadow(VkImage msaa_image) {
    const auto it = resolve_shadows.find(msaa_image);
    if (it != resolve_shadows.end()) {
        it->second.up_to_date = false;
    }
}

void TextureCacheRuntime::EraseResolveShadow(VkImage msaa_image) {
    const auto it = resolve_shadows.find(msaa_image);
    if (it == resolve_shadows.end()) {
        return;
    }
    if (it->second.image) {
        pending_resolve_shadows.emplace_back(scheduler.CurrentTick(), std::move(it->second));
    }
    resolve_shadows.erase(it);
}

void TextureCacheRuntime::BarrierFeedbackLoop() {
    VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::FeedbackBarriers);
    scheduler.RequestOutsideRenderPassOperationContext();
}

void TextureCacheRuntime::NoteDepthStencilWrite() {
    scheduler.NoteDepthWrite();
}

VkImageView TextureCacheRuntime::SnapshotAttachment(Image& image, const AttachmentSample& sample,
                                                    u64 render_targets_serial) {
    // A draw that samples the depth-stencil attachment it writes would otherwise read values
    // written by its own earlier primitives; it is given a copy taken before the draw.
    VkImageViewType view_type;
    switch (sample.type) {
    case Shader::TextureType::Color2D:
    case Shader::TextureType::Color2DRect:
        view_type = VK_IMAGE_VIEW_TYPE_2D;
        break;
    case Shader::TextureType::ColorArray2D:
        view_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        break;
    default:
        return VK_NULL_HANDLE;
    }
    if (image.info.type != VideoCommon::ImageType::e2D || image.info.num_samples != 1 ||
        // One level only: the snapshot holds the sampled level, so a view of several levels
        // (LOD selection, level queries) would change meaning.
        sample.aspect == 0 || sample.range.extent.levels != 1 || sample.range.extent.layers < 1 ||
        (view_type == VK_IMAGE_VIEW_TYPE_2D && sample.range.extent.layers != 1)) {
        return VK_NULL_HANDLE;
    }
    const u32 level = static_cast<u32>(sample.range.base.level);
    const u32 base_layer = static_cast<u32>(sample.range.base.layer);
    const u32 layers = static_cast<u32>(sample.range.extent.layers);
    const bool rescaled = image.IsRescaled();
    const u32 width = rescaled ? resolution.ScaleUp(image.info.size.width) : image.info.size.width;
    const u32 height =
        rescaled ? resolution.ScaleUp(image.info.size.height) : image.info.size.height;
    const VkExtent2D extent{(std::max)(width >> level, 1u), (std::max)(height >> level, 1u)};
    const VkFormat format =
        MaxwellToVK::SurfaceFormat(device, FormatType::Optimal, false, image.info.format).format;
    const auto same_swizzle = [&](const VkComponentMapping& a) {
        return a.r == sample.swizzle.r && a.g == sample.swizzle.g && a.b == sample.swizzle.b &&
               a.a == sample.swizzle.a;
    };
    auto it = std::ranges::find_if(attachment_snapshots, [&](const AttachmentSnapshot& s) {
        return s.format == format && s.extent.width == extent.width &&
               s.extent.height == extent.height && s.level == level &&
               s.base_layer == base_layer && s.layers == layers &&
               s.view_type == view_type && s.aspect == sample.aspect && same_swizzle(s.swizzle);
    });
    if (it == attachment_snapshots.end()) {
        AttachmentSnapshot snapshot{
            .format = format,
            .extent = extent,
            .level = level,
            .base_layer = base_layer,
            .layers = layers,
            .view_type = view_type,
            .aspect = sample.aspect,
            .swizzle = sample.swizzle,
        };
        snapshot.image = memory_allocator.CreateImage(VkImageCreateInfo{
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = format,
            .extent = {extent.width, extent.height, 1},
            .mipLevels = 1,
            .arrayLayers = layers,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        });
        snapshot.view = device.GetLogical().CreateImageView(VkImageViewCreateInfo{
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .image = *snapshot.image,
            .viewType = view_type,
            .format = format,
            .components = sample.swizzle,
            .subresourceRange = {sample.aspect, 0, 1, 0, layers},
        });
        attachment_snapshots.push_back(std::move(snapshot));
        it = std::prev(attachment_snapshots.end());
    }
    AttachmentSnapshot& snapshot = *it;
    // Later draws with the same render targets reuse the snapshot (taken before the first of
    // them) instead of copying before every draw: a copy ends the render pass, and a terrain pass
    // with a dozen such draws doubled the GPU time. A model of the guest GPU: its texture cache
    // isn't coherent with render target writes, so texture reads see depth rendered after the
    // snapshot only once the game invalidated the texture data cache (or used a tiled cache
    // barrier) after rendering it. Then, or when the game binds other render targets, a new
    // snapshot is taken. Only guest events decide (not how Eden batches the work), so the same
    // guest commands always see the same data.
    const bool depth_written = scheduler.DepthWrites() != snapshot.depth_writes;
    const bool invalidated =
        scheduler.TextureDataCacheInvalidations() != snapshot.texture_invalidations;
    if (snapshot.initialized && snapshot.source == image.Handle() &&
        snapshot.source_id == image.unique_id &&
        snapshot.render_targets_serial == render_targets_serial &&
        !(depth_written && invalidated)) {
        VideoCore::FrameDiag::Add(depth_written
                                      ? VideoCore::FrameDiag::Counter::StaleSnapshotReuses
                                      : VideoCore::FrameDiag::Counter::SnapshotReuses);
        snapshot.used_tick = scheduler.CurrentTick();
        snapshot.unused_frames = 0;
        return *snapshot.view;
    }
    snapshot.source = image.Handle();
    snapshot.source_id = image.unique_id;
    snapshot.render_targets_serial = render_targets_serial;
    snapshot.depth_writes = scheduler.DepthWrites();
    snapshot.texture_invalidations = scheduler.TextureDataCacheInvalidations();
    VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::AttachmentSnapshots);
    const bool initialized = std::exchange(snapshot.initialized, true);
    snapshot.used_tick = scheduler.CurrentTick();
    snapshot.unused_frames = 0;

    scheduler.RequestOutsideRenderPassOperationContext();
    const VkImage src_image = image.Handle();
    const VkImage dst_image = *snapshot.image;
    const VkImageAspectFlags full_aspect = ImageAspectMask(image.info.format);
    const VkImageAspectFlags aspect = sample.aspect;
    scheduler.Record([src_image, dst_image, extent, level, base_layer, layers, full_aspect,
                      aspect, initialized](vk::CommandBuffer cmdbuf) {
        const std::array pre_barriers{
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_MEMORY_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = src_image,
                .subresourceRange = {full_aspect, level, 1, base_layer, layers},
            },
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = initialized ? VkAccessFlags{VK_ACCESS_SHADER_READ_BIT}
                                             : VkAccessFlags{},
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = initialized ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dst_image,
                // Both aspects of a depth-stencil image: one alone is invalid without separate
                // depth/stencil layouts, and would leave the other undefined.
                .subresourceRange = {full_aspect, 0, 1, 0, layers},
            },
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, nullptr, nullptr, pre_barriers);
        const VkImageCopy copy{
            .srcSubresource = {aspect, level, base_layer, layers},
            .srcOffset = {0, 0, 0},
            .dstSubresource = {aspect, 0, 0, layers},
            .dstOffset = {0, 0, 0},
            .extent = {extent.width, extent.height, 1},
        };
        cmdbuf.CopyImage(src_image, VK_IMAGE_LAYOUT_GENERAL, dst_image, VK_IMAGE_LAYOUT_GENERAL,
                         copy);
        const std::array post_barriers{
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                .dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = src_image,
                .subresourceRange = {full_aspect, level, 1, base_layer, layers},
            },
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dst_image,
                .subresourceRange = {full_aspect, 0, 1, 0, layers},
            },
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                   VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                                   VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,
                               0, nullptr, nullptr, post_barriers);
    });
    return *snapshot.view;
}

void TextureCacheRuntime::ReinterpretImage(Image& dst, Image& src,
                                           std::span<const VideoCommon::ImageCopy> copies) {
    VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::ImageCopies);
    dst.PrepareSparseWrite();
    if (ENABLE_MSAA_RESOLVE_CONSUME) {
        InvalidateResolveShadow(dst.Handle());
    }
    boost::container::small_vector<VkBufferImageCopy, 16> vk_in_copies(copies.size());
    boost::container::small_vector<VkBufferImageCopy, 16> vk_out_copies(copies.size());
    const VkImageAspectFlags src_aspect_mask = src.AspectMask();
    const VkImageAspectFlags dst_aspect_mask = dst.AspectMask();

    const auto bpp_in = BytesPerBlock(src.info.format) / DefaultBlockWidth(src.info.format);
    const auto bpp_out = BytesPerBlock(dst.info.format) / DefaultBlockWidth(dst.info.format);
    std::ranges::transform(copies, vk_in_copies.begin(),
                           [src_aspect_mask, bpp_in, bpp_out](const auto& copy) {
                               auto copy2 = copy;
                               copy2.src_offset.x = (bpp_out * copy.src_offset.x) / bpp_in;
                               copy2.extent.width = (bpp_out * copy.extent.width) / bpp_in;
                               return MakeBufferImageCopy(copy2, true, src_aspect_mask);
                           });
    std::ranges::transform(copies, vk_out_copies.begin(), [dst_aspect_mask](const auto& copy) {
        return MakeBufferImageCopy(copy, false, dst_aspect_mask);
    });
    const u32 img_bpp = BytesPerBlock(dst.info.format);
    size_t total_size = 0;
    for (const auto& copy : copies) {
        total_size += copy.extent.width * copy.extent.height * copy.extent.depth * img_bpp;
    }
    const VkBuffer copy_buffer = GetTemporaryBuffer(total_size);
    const VkImage dst_image = dst.Handle();
    const VkImage src_image = src.Handle();
    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([dst_image, src_image, copy_buffer, src_aspect_mask, dst_aspect_mask,
                      vk_in_copies, vk_out_copies](vk::CommandBuffer cmdbuf) {
        RangedBarrierRange dst_range;
        RangedBarrierRange src_range;
        for (const VkBufferImageCopy& copy : vk_in_copies) {
            src_range.AddLayers(copy.imageSubresource);
        }
        for (const VkBufferImageCopy& copy : vk_out_copies) {
            dst_range.AddLayers(copy.imageSubresource);
        }
        static constexpr VkMemoryBarrier READ_BARRIER{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        };
        static constexpr VkMemoryBarrier WRITE_BARRIER{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        };
        const std::array pre_barriers{
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = src_image,
                .subresourceRange = src_range.SubresourceRange(src_aspect_mask),
            },
        };
        const std::array middle_in_barrier{
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = 0,
                .dstAccessMask = 0,
                .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = src_image,
                .subresourceRange = src_range.SubresourceRange(src_aspect_mask),
            },
        };
        const std::array middle_out_barrier{
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dst_image,
                .subresourceRange = dst_range.SubresourceRange(dst_aspect_mask),
            },
        };
        const std::array post_barriers{
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                 VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                 VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dst_image,
                .subresourceRange = dst_range.SubresourceRange(dst_aspect_mask),
            },
        };
        cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       0, {}, {}, pre_barriers);

        cmdbuf.CopyImageToBuffer(src_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, copy_buffer,
                                 vk_in_copies);
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, vk::PIPELINE_STAGE_GRAPHICS_COMPUTE,
                       0, WRITE_BARRIER, nullptr, middle_in_barrier);

        cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       0, READ_BARRIER, {}, middle_out_barrier);
        cmdbuf.CopyBufferToImage(copy_buffer, dst_image, VK_IMAGE_LAYOUT_GENERAL, vk_out_copies);
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, vk::PIPELINE_STAGE_GRAPHICS_COMPUTE,
                       0, {}, {}, post_barriers);
    });
}

void TextureCacheRuntime::BlitImage(Framebuffer* dst_framebuffer, ImageView& dst, ImageView& src,
                                    const Region2D& dst_region, const Region2D& src_region,
                                    Tegra::Engines::Fermi2D::Filter filter,
                                    Tegra::Engines::Fermi2D::Operation operation) {
    VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::Blits);
    const VkImageAspectFlags aspect_mask = ImageAspectMask(src.format);
    const bool is_dst_msaa = dst.Samples() != VK_SAMPLE_COUNT_1_BIT;
    const bool is_src_msaa = src.Samples() != VK_SAMPLE_COUNT_1_BIT;
    if (aspect_mask != ImageAspectMask(dst.format)) {
        UNIMPLEMENTED_MSG("Incompatible blit from format {} to {}", src.format, dst.format);
        return;
    }
    if (aspect_mask == VK_IMAGE_ASPECT_COLOR_BIT && !is_src_msaa && !is_dst_msaa) {
        blit_image_helper.BlitColor(dst_framebuffer, src, dst_region, src_region, filter,
                                    operation);
        return;
    }
    ASSERT(src.format == dst.format);
    if (is_src_msaa && !is_dst_msaa &&
        (aspect_mask & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0) {
        if ((aspect_mask & VK_IMAGE_ASPECT_DEPTH_BIT) == 0) {
            UNIMPLEMENTED_MSG("Stencil-only MSAA resolve is not supported");
            return;
        }
        blit_image_helper.ResolveDepthStencil(dst_framebuffer, src, dst_region, src_region);
        return;
    }
    if (aspect_mask == (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) {
        const auto format = src.format;
        const auto can_blit_depth_stencil = [this, format] {
            switch (format) {
            case VideoCore::Surface::PixelFormat::D24_UNORM_S8_UINT:
            case VideoCore::Surface::PixelFormat::S8_UINT_D24_UNORM:
                return device.IsBlitDepth24Stencil8Supported();
            case VideoCore::Surface::PixelFormat::D32_FLOAT_S8_UINT:
                return device.IsBlitDepth32Stencil8Supported();
            default:
                UNREACHABLE();
            }
        }();
        // Use shader-based depth/stencil blits if hardware doesn't support the format
        // Note: MSAA resolves (MSAA->single) use vkCmdResolveImage which works fine
        if (!can_blit_depth_stencil) {
            UNIMPLEMENTED_IF(is_src_msaa || is_dst_msaa);
            blit_image_helper.BlitDepthStencil(dst_framebuffer, src, dst_region, src_region,
                                               filter, operation);
            return;
        }
    }
    ASSERT(!(is_dst_msaa && !is_src_msaa));
    ASSERT(operation == Fermi2D::Operation::SrcCopy);

    const bool is_msaa_to_msaa = is_src_msaa && is_dst_msaa;
    if (is_msaa_to_msaa && aspect_mask == VK_IMAGE_ASPECT_COLOR_BIT) {
        blit_image_helper.BlitColorMSAA(dst_framebuffer, src, dst_region, src_region);
        return;
    }
    if (is_msaa_to_msaa) {
        blit_image_helper.BlitDepthStencilMSAA(dst_framebuffer, src, dst_region, src_region);
        return;
    }

    const bool is_resolve = is_src_msaa && !is_dst_msaa;
    if (is_resolve && !HaveSameExtent(dst_region, src_region)) {
        blit_image_helper.BlitColorMSAA(dst_framebuffer, src, dst_region, src_region);
        return;
    }

    const VkImage dst_image = dst.ImageHandle();
    const VkImage src_image = src.ImageHandle();
    const VkImageSubresourceLayers dst_layers = MakeSubresourceLayers(&dst);
    const VkImageSubresourceLayers src_layers = MakeSubresourceLayers(&src);
    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([filter, dst_region, src_region, dst_image, src_image, dst_layers, src_layers,
                      aspect_mask, is_resolve](vk::CommandBuffer cmdbuf) {
        const std::array read_barriers{
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT |
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = src_image,
                .subresourceRange{
                    .aspectMask = aspect_mask,
                    .baseMipLevel = 0,
                    .levelCount = VK_REMAINING_MIP_LEVELS,
                    .baseArrayLayer = 0,
                    .layerCount = VK_REMAINING_ARRAY_LAYERS,
                },
            },
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT |
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dst_image,
                .subresourceRange{
                    .aspectMask = aspect_mask,
                    .baseMipLevel = 0,
                    .levelCount = VK_REMAINING_MIP_LEVELS,
                    .baseArrayLayer = 0,
                    .layerCount = VK_REMAINING_ARRAY_LAYERS,
                },
            },
        };
        VkImageMemoryBarrier write_barrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                             VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                             VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                             VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = dst_image,
            .subresourceRange{
                .aspectMask = aspect_mask,
                .baseMipLevel = 0,
                .levelCount = VK_REMAINING_MIP_LEVELS,
                .baseArrayLayer = 0,
                .layerCount = VK_REMAINING_ARRAY_LAYERS,
            },
        };
        cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       0, nullptr, nullptr, read_barriers);
        if (is_resolve) {
            cmdbuf.ResolveImage(src_image, VK_IMAGE_LAYOUT_GENERAL, dst_image,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                MakeImageResolve(dst_region, src_region, dst_layers, src_layers));
        } else {
            const bool is_linear = filter == Fermi2D::Filter::Bilinear;
            const VkFilter vk_filter = is_linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
            cmdbuf.BlitImage(
                src_image, VK_IMAGE_LAYOUT_GENERAL, dst_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                MakeImageBlit(dst_region, src_region, dst_layers, src_layers), vk_filter);
        }
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, vk::PIPELINE_STAGE_GRAPHICS_COMPUTE,
                       0, write_barrier);
    });
}

void TextureCacheRuntime::ConvertImage(Framebuffer* dst, ImageView& dst_view, ImageView& src_view) {
    VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::Blits);
    if (!dst->RenderPass()) {
        return;
    }

    switch (dst_view.format) {
    case PixelFormat::R16_UNORM:
        if (src_view.format == PixelFormat::D16_UNORM) {
            return blit_image_helper.ConvertD16ToR16(dst, src_view);
        }
        break;
    case PixelFormat::A8B8G8R8_SRGB:
    case PixelFormat::B8G8R8A8_SRGB:
    case PixelFormat::B8G8R8A8_UNORM:
        if (src_view.format == PixelFormat::D32_FLOAT) {
            return blit_image_helper.ConvertD32FToABGR8(dst, src_view);
        }
        break;
    case PixelFormat::A8B8G8R8_UNORM:
        if (src_view.format == PixelFormat::S8_UINT_D24_UNORM) {
            return blit_image_helper.ConvertD24S8ToABGR8(dst, src_view);
        }
        if (src_view.format == PixelFormat::D24_UNORM_S8_UINT) {
            return blit_image_helper.ConvertS8D24ToABGR8(dst, src_view);
        }
        if (src_view.format == PixelFormat::D32_FLOAT) {
            return blit_image_helper.ConvertD32FToABGR8(dst, src_view);
        }
        break;
    case PixelFormat::R32_FLOAT:
        if (src_view.format == PixelFormat::D32_FLOAT) {
            return blit_image_helper.ConvertD32ToR32(dst, src_view);
        }
        break;
    case PixelFormat::D16_UNORM:
        if (src_view.format == PixelFormat::R16_UNORM) {
            return blit_image_helper.ConvertR16ToD16(dst, src_view);
        }
        break;
    case PixelFormat::S8_UINT_D24_UNORM:
        if (src_view.format == PixelFormat::A8B8G8R8_UNORM ||
            src_view.format == PixelFormat::B8G8R8A8_UNORM) {
            return blit_image_helper.ConvertABGR8ToD24S8(dst, src_view);
        }
        break;
    case PixelFormat::D32_FLOAT:
        if (src_view.format == PixelFormat::A8B8G8R8_UNORM ||
            src_view.format == PixelFormat::B8G8R8A8_UNORM ||
            src_view.format == PixelFormat::A8B8G8R8_SRGB ||
            src_view.format == PixelFormat::B8G8R8A8_SRGB) {
            return blit_image_helper.ConvertABGR8ToD32F(dst, src_view);
        }
        if (src_view.format == PixelFormat::R32_FLOAT) {
            return blit_image_helper.ConvertR32ToD32(dst, src_view);
        }
        break;
    case PixelFormat::D24_UNORM_S8_UINT:
        if (src_view.format == PixelFormat::A8B8G8R8_UNORM ||
            src_view.format == PixelFormat::B8G8R8A8_UNORM ||
            src_view.format == PixelFormat::A8B8G8R8_SRGB ||
            src_view.format == PixelFormat::B8G8R8A8_SRGB) {
            return blit_image_helper.ConvertABGR8ToD24S8(dst, src_view);
        }
        break;
    default:
        break;
    }

    if (src_view.format == PixelFormat::D32_FLOAT &&
        VideoCore::Surface::GetFormatType(dst_view.format) == SurfaceType::ColorTexture &&
        (dst_view.format == PixelFormat::B5G6R5_UNORM ||
         Settings::values.fix_bloom_effects.GetValue())) {
        const Region2D region{
            .start = {0, 0},
            .end = {static_cast<s32>(dst->RenderArea().width),
                    static_cast<s32>(dst->RenderArea().height)},
        };
        return blit_image_helper.BlitColor(dst, src_view, region, region,
                                        Tegra::Engines::Fermi2D::Filter::Point,
                                        Tegra::Engines::Fermi2D::Operation::SrcCopy);
    }

    LOG_DEBUG(Render_Vulkan, "Unimplemented texture conversion from {} to {} format type", src_view.format, dst_view.format);
}

VkFormat TextureCacheRuntime::GetSupportedFormat(VkFormat requested_format,
                                                VkFormatFeatureFlags required_features) const {
    if (requested_format == VK_FORMAT_A8B8G8R8_SRGB_PACK32 &&
        (required_features & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
        // Force valid depth format when sRGB requested in depth context
        return VK_FORMAT_D24_UNORM_S8_UINT;
    }
    return requested_format;
}

// Helper functions for format compatibility checks
bool TextureCacheRuntime::IsFormatDitherable(PixelFormat format) {
    switch (format) {
    case PixelFormat::B8G8R8A8_UNORM:
    case PixelFormat::A8B8G8R8_UNORM:
    case PixelFormat::B8G8R8A8_SRGB:
    case PixelFormat::A8B8G8R8_SRGB:
        return true;
    default:
        return false;
    }
}

bool TextureCacheRuntime::IsFormatScalable(PixelFormat format) {
    switch (format) {
    case PixelFormat::B8G8R8A8_UNORM:
    case PixelFormat::A8B8G8R8_UNORM:
    case PixelFormat::R16G16B16A16_FLOAT:
    case PixelFormat::R32G32B32A32_FLOAT:
        return true;
    default:
        return false;
    }
}

void TextureCacheRuntime::CopyImage(Image& dst, Image& src,
                                    std::span<const VideoCommon::ImageCopy> copies) {
    VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::ImageCopies);
    dst.PrepareSparseWrite();
    if (ENABLE_MSAA_RESOLVE_CONSUME) {
        InvalidateResolveShadow(dst.Handle());
    }
    // As per the size-compatible formats section of vulkan, copy manually via ReinterpretImage
    // these images that aren't size-compatible
    if (BytesPerBlock(src.info.format) != BytesPerBlock(dst.info.format)) {
#ifdef _WIN32
        // On Windows, linear images cause device loss when used in image copies.
        // Tested with TitleID: 0x010067300059A00 (Mario + Rabbids Kingdom Battle)
        if (src.info.type == ImageType::Linear || dst.info.type == ImageType::Linear) {
            return;
        }
#endif
        auto oneCopy = VideoCommon::ImageCopy{
            .src_offset = VideoCommon::Offset3D(0, 0, 0),
            .dst_offset = VideoCommon::Offset3D(0, 0, 0),
            .extent = dst.info.size
        };
        return ReinterpretImage(dst, src, std::span{&oneCopy, 1});
    }
    boost::container::small_vector<VkImageCopy, 16> vk_copies(copies.size());
    const VkImageAspectFlags aspect_mask = dst.AspectMask();
    ASSERT(aspect_mask == src.AspectMask());

    std::ranges::transform(copies, vk_copies.begin(), [aspect_mask](const auto& copy) {
        return MakeImageCopy(copy, aspect_mask);
    });
    const VkImage dst_image = dst.Handle();
    const VkImage src_image = src.Handle();
    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([dst_image, src_image, aspect_mask, vk_copies](vk::CommandBuffer cmdbuf) {
        RangedBarrierRange dst_range;
        RangedBarrierRange src_range;
        for (const VkImageCopy& copy : vk_copies) {
            dst_range.AddLayers(copy.dstSubresource);
            src_range.AddLayers(copy.srcSubresource);
        }
        const std::array pre_barriers{
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = src_image,
                .subresourceRange = src_range.SubresourceRange(aspect_mask),
            },
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dst_image,
                .subresourceRange = dst_range.SubresourceRange(aspect_mask),
            },
        };
        const std::array post_barriers{
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = 0,
                .dstAccessMask = 0,
                .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = src_image,
                .subresourceRange = src_range.SubresourceRange(aspect_mask),
            },
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                 VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                 VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = dst_image,
                .subresourceRange = dst_range.SubresourceRange(aspect_mask),
            },
        };
        cmdbuf.PipelineBarrier(
                VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, nullptr, nullptr, pre_barriers);
        cmdbuf.CopyImage(src_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_image,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, vk_copies);
        cmdbuf.PipelineBarrier(
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, nullptr, nullptr, post_barriers);
    });
}

void TextureCacheRuntime::CopyImageMSAA(Image& dst, Image& src,
                                        std::span<const VideoCommon::ImageCopy> copies) {
    VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::ImageCopies);
    dst.PrepareSparseWrite();
    const bool msaa_to_non_msaa = src.info.num_samples > 1 && dst.info.num_samples == 1;
    const u32 num_samples = msaa_to_non_msaa ? src.info.num_samples : dst.info.num_samples;
    if (ENABLE_MSAA_RESOLVE_CONSUME && msaa_to_non_msaa && copies.size() == 1 &&
        src.info.format == dst.info.format) {
        const VideoCommon::ImageCopy& copy = copies.front();
        const ResolveShadow* const shadow = GetValidResolveShadow(src.Handle());
        if (shadow != nullptr && shadow->aspect_mask == dst.AspectMask() &&
            copy.src_offset.x == 0 && copy.src_offset.y == 0 &&
            copy.src_subresource.base_level == 0 &&
            static_cast<u32>(copy.extent.width) <= shadow->extent.width &&
            static_cast<u32>(copy.extent.height) <= shadow->extent.height &&
            static_cast<u32>(copy.src_subresource.base_layer + copy.src_subresource.num_layers) <=
                shadow->layers) {
            const VkImageAspectFlags aspect_mask = shadow->aspect_mask;
            VkPipelineStageFlags attachment_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            VkAccessFlags attachment_write = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            VkAccessFlags attachment_read_write =
                VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            if ((aspect_mask & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0) {
                attachment_stage = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                   VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
                attachment_write = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                attachment_read_write = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            }
            const VkImage shadow_image = *shadow->image;
            const VkImage dst_image = dst.Handle();
            const VkImageCopy region{
                .srcSubresource{
                    .aspectMask = aspect_mask,
                    .mipLevel = 0,
                    .baseArrayLayer = static_cast<u32>(copy.src_subresource.base_layer),
                    .layerCount = static_cast<u32>(copy.src_subresource.num_layers),
                },
                .srcOffset = {0, 0, 0},
                .dstSubresource{
                    .aspectMask = aspect_mask,
                    .mipLevel = static_cast<u32>(copy.dst_subresource.base_level),
                    .baseArrayLayer = static_cast<u32>(copy.dst_subresource.base_layer),
                    .layerCount = static_cast<u32>(copy.dst_subresource.num_layers),
                },
                .dstOffset = {copy.dst_offset.x, copy.dst_offset.y, copy.dst_offset.z},
                .extent = {copy.extent.width, copy.extent.height, 1},
            };
            scheduler.RequestOutsideRenderPassOperationContext();
            scheduler.Record([shadow_image, dst_image, region, aspect_mask, attachment_stage,
                              attachment_write,
                              attachment_read_write](vk::CommandBuffer cmdbuf) {
                const std::array pre_barriers{
                    VkImageMemoryBarrier{
                        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                        .pNext = nullptr,
                        .srcAccessMask = attachment_write,
                        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .image = shadow_image,
                        .subresourceRange{aspect_mask, 0, VK_REMAINING_MIP_LEVELS, 0,
                                          VK_REMAINING_ARRAY_LAYERS},
                    },
                    VkImageMemoryBarrier{
                        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                        .pNext = nullptr,
                        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | attachment_write |
                                         VK_ACCESS_TRANSFER_WRITE_BIT,
                        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .image = dst_image,
                        .subresourceRange{aspect_mask, 0, VK_REMAINING_MIP_LEVELS, 0,
                                          VK_REMAINING_ARRAY_LAYERS},
                    },
                };
                const std::array post_barriers{
                    VkImageMemoryBarrier{
                        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                        .pNext = nullptr,
                        .srcAccessMask = 0,
                        .dstAccessMask = 0,
                        .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .image = shadow_image,
                        .subresourceRange{aspect_mask, 0, VK_REMAINING_MIP_LEVELS, 0,
                                          VK_REMAINING_ARRAY_LAYERS},
                    },
                    VkImageMemoryBarrier{
                        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                        .pNext = nullptr,
                        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | attachment_read_write |
                                         VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                        .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .image = dst_image,
                        .subresourceRange{aspect_mask, 0, VK_REMAINING_MIP_LEVELS, 0,
                                          VK_REMAINING_ARRAY_LAYERS},
                    },
                };
                cmdbuf.PipelineBarrier(attachment_stage | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       VK_PIPELINE_STAGE_TRANSFER_BIT, 0, nullptr, nullptr,
                                       pre_barriers);
                cmdbuf.CopyImage(shadow_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_image,
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, region);
                cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, nullptr, nullptr,
                                       post_barriers);
            });
            return;
        }
    }
    const VkImageAspectFlags dst_aspect_mask = dst.AspectMask();
    if ((dst_aspect_mask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0) {
        const bool copies_stencil = (dst_aspect_mask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0 &&
                                    device.IsExtShaderStencilExportSupported();
        blit_image_helper.CopyMSAADepth(render_pass_cache, dst.Handle(), dst.info.format,
                                        src.Handle(), src.info.format, num_samples, copies,
                                        copies_stencil, msaa_to_non_msaa);
        return;
    }
    if ((dst_aspect_mask & VK_IMAGE_ASPECT_COLOR_BIT) == 0) {
        UNIMPLEMENTED_MSG("Copying images with different samples is not supported.");
        return;
    }
    blit_image_helper.CopyMSAA(render_pass_cache, dst.Handle(), dst.info.format, src.Handle(),
                               src.info.format, num_samples, copies, msaa_to_non_msaa);
}

u64 TextureCacheRuntime::GetDeviceLocalMemory() const {
    return device.GetDeviceLocalMemory();
}

u64 TextureCacheRuntime::GetDeviceMemoryUsage() const {
    return device.GetDeviceMemoryUsage();
}

bool TextureCacheRuntime::CanDownloadMsaa(const VideoCommon::ImageInfo& info) const {
    const VkImageAspectFlags aspect_mask = ImageAspectMask(info.format);
    if ((aspect_mask & VK_IMAGE_ASPECT_COLOR_BIT) != 0) {
        return true;
    }
    if ((aspect_mask & VK_IMAGE_ASPECT_DEPTH_BIT) == 0) {
        return false;
    }
    if ((aspect_mask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0) {
        return device.IsExtShaderStencilExportSupported();
    }
    return true;
}

bool TextureCacheRuntime::CanReportMemoryUsage() const {
    return device.CanReportMemoryUsage();
}

void TextureCacheRuntime::FlushDeferredClear() {
    scheduler.FlushDeferredClear();
}

VkImage TextureCacheRuntime::AcquireMsaaScratchImage(const VkImageCreateInfo& image_ci) {
    const MsaaScratchKey key{
        .format = image_ci.format,
        .type = image_ci.imageType,
        .width = image_ci.extent.width,
        .height = image_ci.extent.height,
        .depth = image_ci.extent.depth,
        .levels = image_ci.mipLevels,
        .layers = image_ci.arrayLayers,
        .usage = image_ci.usage,
        .flags = image_ci.flags,
    };
    for (MsaaScratchImage& scratch : msaa_scratch_images) {
        if (scratch.key != key || !scheduler.IsFree(scratch.tick)) {
            continue;
        }
        scratch.tick = (std::numeric_limits<u64>::max)();
        scratch.unused_frames = 0;
        return *scratch.image;
    }
    MsaaScratchImage scratch{
        .key = key,
        .image = memory_allocator.CreateImage(image_ci),
        .tick = (std::numeric_limits<u64>::max)(),
        .unused_frames = 0,
    };
    const VkImage handle = *scratch.image;
    msaa_scratch_images.push_back(std::move(scratch));
    return handle;
}

void TextureCacheRuntime::ReleaseMsaaScratchImage(VkImage image) {
    for (MsaaScratchImage& scratch : msaa_scratch_images) {
        if (*scratch.image == image) {
            scratch.tick = scheduler.CurrentTick();
            return;
        }
    }
}

void TextureCacheRuntime::StartReadFeedback() {
    if (!read_feedback && VideoCommon::ReadFeedbackEnabled()) {
        read_feedback.emplace(device, memory_allocator, scheduler,
                              VideoCommon::ReadFeedbackAssumeRead());
    }
}

void TextureCacheRuntime::RetireVicResources() {
    std::erase_if(pending_vic_imports,
                  [this](const auto& pending) { return scheduler.IsFree(pending.tick); });
    vic_view_cache.RetireUnusedPools();
    std::erase_if(retired_vic_buffers,
                  [this](const auto& pending) { return scheduler.IsFree(pending.tick); });
    std::erase_if(vic_surfaces, [this](const auto& entry) {
        return entry.second.owner.expired() && scheduler.IsFree(entry.second.tick);
    });
}

void TextureCacheRuntime::RetireImage(vk::Image image, std::vector<vk::ImageView> views) {
    retired_images.push_back({scheduler.CurrentTick(), std::move(image), std::move(views)});
}

void TextureCacheRuntime::TickFrame() {
    std::erase_if(retired_images,
                  [this](const RetiredImage& retired) { return scheduler.IsFree(retired.tick); });
    if (gpu_table) {
        gpu_table->Collect(scheduler.GetMasterSemaphore().KnownGpuTick());
    }
    RetireVicResources();
    sparse_tiles.Tick(scheduler.GetMasterSemaphore().KnownGpuTick());
    static constexpr u32 MAX_UNUSED_SCRATCH_FRAMES = 60;
    // Recycled and spare sparse images hold no memory of their own, only the driver's page
    // tables, and using one saves binding a whole image to zeros (on RADV ~3-5 ms per 1 GiB
    // image, while later submissions wait). Games replace such images at area changes, seconds
    // apart, so they are kept for about a minute (and at most MAX_RECYCLED_SPARSE of them).
    static constexpr u32 MAX_UNUSED_RECYCLED_FRAMES = 3600;
    MakeSparseSpare();
    std::erase_if(recycled_sparse, [this](RecycledSparseImage& recycled) {
        // Destroyed only once the GPU is done with its rebind to zeros (like the scratch
        // resources below), whatever bounds the frames in flight.
        if (!scheduler.IsFree(recycled.ready_tick)) {
            recycled.unused_frames = 0;
            return false;
        }
        // Spares never expire: never used, at most a few per kind (RequestSparseSpare), and
        // game areas can be minutes apart.
        if (recycled.spare || ++recycled.unused_frames <= MAX_UNUSED_RECYCLED_FRAMES) {
            return false;
        }
        if (VideoCore::FrameDiag::Enabled()) {
            LOG_INFO(Render_Vulkan, "Recycled sparse image {}x{}x{} expired unused",
                     recycled.info.size.width, recycled.info.size.height,
                     recycled.info.size.depth);
        }
        return true;
    });
    std::erase_if(msaa_scratch_images, [this](MsaaScratchImage& scratch) {
        if (!scheduler.IsFree(scratch.tick)) {
            scratch.unused_frames = 0;
            return false;
        }
        return ++scratch.unused_frames > MAX_UNUSED_SCRATCH_FRAMES;
    });
    std::erase_if(pending_resolve_shadows, [this](const auto& pending) {
        return scheduler.IsFree(pending.first);
    });
    std::erase_if(attachment_snapshots, [this](AttachmentSnapshot& snapshot) {
        if (!scheduler.IsFree(snapshot.used_tick)) {
            snapshot.unused_frames = 0;
            return false;
        }
        return ++snapshot.unused_frames > MAX_UNUSED_SCRATCH_FRAMES;
    });
}

namespace {
/// New images start in the undefined layout, and everything after assumes the general one (render
/// passes, copies, barriers). The transition goes into the upload command buffer, which runs before
/// the rest of the submission, so it precedes any first use without ending a render pass. Without
/// it an image first used by something that doesn't upload it (a render target cleared or drawn
/// over, a rescale) stays undefined: on AMD a depth target's compression metadata (HTILE) is then
/// never set up, and its depth and stencil tests read whatever that memory held.
void InitializeImageLayout(Scheduler& scheduler, VkImage image, VkImageAspectFlags aspect_mask) {
    const VkImageMemoryBarrier barrier{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_NONE,
        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image,
        .subresourceRange{
            .aspectMask = aspect_mask,
            .baseMipLevel = 0,
            .levelCount = VK_REMAINING_MIP_LEVELS,
            .baseArrayLayer = 0,
            .layerCount = VK_REMAINING_ARRAY_LAYERS,
        },
    };
    scheduler.RecordWithUploadBuffer([barrier](vk::CommandBuffer, vk::CommandBuffer upload_cmdbuf) {
        upload_cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                      VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, barrier);
    });
}
} // Anonymous namespace

Image::Image(TextureCacheRuntime& runtime_, const ImageInfo& info_, GPUVAddr gpu_addr_,
             VAddr cpu_addr_)
    : VideoCommon::ImageBase(info_, gpu_addr_, cpu_addr_), scheduler{&runtime_.scheduler},
      runtime{&runtime_},
      aspect_mask(ImageAspectMask(info.format)) {
    static std::atomic<u64> next_unique_id{1};
    unique_id = next_unique_id.fetch_add(1, std::memory_order_relaxed);
    if (IsPixelFormatASTC(info.format) && !runtime->device.IsOptimalAstcSupported()) {
        switch (Settings::values.accelerate_astc.GetValue()) {
        case Settings::AstcDecodeMode::Gpu:
            if (WillUseAcceleratedAstcDecode(runtime->device, info)) {
                flags |= VideoCommon::ImageFlagBits::AcceleratedUpload;
            }
            break;
        case Settings::AstcDecodeMode::CpuAsynchronous:
            flags |= VideoCommon::ImageFlagBits::AsynchronousDecode;
            break;
        default:
            break;
        }
        flags |= VideoCommon::ImageFlagBits::Converted;
        flags |= VideoCommon::ImageFlagBits::CostlyLoad;
    }
    if (IsPixelFormatBCn(info.format) && !runtime->device.IsOptimalBcnSupported()) {
        flags |= VideoCommon::ImageFlagBits::Converted;
        flags |= VideoCommon::ImageFlagBits::CostlyLoad;
    }
    // An ASTC image the BCn cache can replace is created block-compressed and uploaded from the
    // cache instead of being decoded.
    const VideoCommon::BcnCacheEntry* const bcn_entry =
        IsPixelFormatASTC(info.format) ? runtime->pending_bcn : nullptr;
    if (bcn_entry) {
        // Reloading it is a file read, not an ASTC decode: no reason to protect it from the
        // garbage collector like decoded ASTC images (only images created from the cache, so
        // without the cache nothing changes).
        flags &= ~(VideoCommon::ImageFlagBits::AcceleratedUpload |
                   VideoCommon::ImageFlagBits::AsynchronousDecode |
                   VideoCommon::ImageFlagBits::CostlyLoad);
        flags |= VideoCommon::ImageFlagBits::BcnCached;
        original_image = MakeBcnImage(runtime->device, runtime->memory_allocator, info, *bcn_entry);
    } else if (!TryCreateSparseResident()) {
        // The flags above decide whether the image can be sparse resident.
        // A surface sampled while rendered before (TextureCache::NoteColorTargetReads).
        if (runtime->pending_uncompressed) {
            if (runtime->device.IsAttachmentFeedbackLoopSupported()) {
                extra_usage = VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;
            } else {
                storage_forced = true;
            }
        }
        original_image = MakeImage(runtime->device, runtime->memory_allocator, info,
                                   runtime->ViewFormats(info.format), std::nullopt,
                                   storage_forced, extra_usage);
    }
    if (original_image && !sparse) {
        InitializeImageLayout(*scheduler, *original_image, aspect_mask);
        initialized = true;
    }
    if (runtime->device.HasDebuggingToolAttached()) {
        original_image.SetObjectNameEXT(VideoCommon::Name(*this).c_str());
    }
    current_image = &Image::original_image;
    storage_image_views.resize(info.resources.levels);
}

SparseTilePool::SparseTilePool(const Device& device_) : device{device_} {}

SparseTilePool::~SparseTilePool() {
    const auto& dld = device.GetDispatchLoader();
    for (const Chunk& chunk : chunks) {
        if (chunk.buffer) {
            vk::NoteDescriptorObjectDestroyed();
            dld.vkDestroyBuffer(*device.GetLogical(), chunk.buffer, nullptr);
        }
    }
}

std::optional<SparseTilePool::Tile> SparseTilePool::Allocate(u32 memory_type,
                                                             const std::optional<Tile>& after) {
    std::scoped_lock lock{mutex};
    if (after && after->chunk < chunks.size()) {
        Chunk& chunk = chunks[after->chunk];
        const u32 wanted = static_cast<u32>(after->offset / TileSize) + 1;
        // Slots of a fresh chunk are handed out in order from the back, so a wanted slot is
        // usually the last one.
        const auto it = std::find(chunk.free_slots.rbegin(), chunk.free_slots.rend(), wanted);
        if (it != chunk.free_slots.rend()) {
            chunk.free_slots.erase(std::next(it).base());
            return Tile{.memory = *chunk.memory, .offset = wanted * TileSize, .chunk = after->chunk};
        }
    }
    for (u32 index = 0; index < chunks.size(); ++index) {
        Chunk& chunk = chunks[index];
        if (chunk.memory_type == memory_type && !chunk.free_slots.empty()) {
            const u32 slot = chunk.free_slots.back();
            chunk.free_slots.pop_back();
            return Tile{.memory = *chunk.memory, .offset = slot * TileSize, .chunk = index};
        }
    }
    Chunk chunk{.memory_type = memory_type};
    try {
        chunk.memory = device.GetLogical().AllocateMemory(VkMemoryAllocateInfo{
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .pNext = nullptr,
            .allocationSize = TileSize * ChunkTiles,
            .memoryTypeIndex = memory_type,
        });
    } catch (const vk::Exception& exception) {
        LOG_ERROR(Render_Vulkan, "Sparse tile memory allocation failed: {}", exception.what());
        return std::nullopt;
    }
    const VkBufferCreateInfo buffer_ci{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .size = TileSize * ChunkTiles,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    const auto& dld = device.GetDispatchLoader();
    if (dld.vkCreateBuffer(*device.GetLogical(), &buffer_ci, nullptr, &chunk.buffer) ==
        VK_SUCCESS) {
        const VkMemoryRequirements requirements =
            device.GetLogical().GetBufferMemoryRequirements(chunk.buffer);
        if ((requirements.memoryTypeBits & (1U << memory_type)) != 0 &&
            requirements.size <= TileSize * ChunkTiles) {
            vk::Check(dld.vkBindBufferMemory(*device.GetLogical(), chunk.buffer, *chunk.memory, 0));
        } else {
            vk::NoteDescriptorObjectDestroyed();
            dld.vkDestroyBuffer(*device.GetLogical(), chunk.buffer, nullptr);
            chunk.buffer = VK_NULL_HANDLE;
        }
    } else {
        chunk.buffer = VK_NULL_HANDLE;
    }
    chunk.free_slots.reserve(ChunkTiles);
    for (u32 slot = ChunkTiles; slot-- > 1;) {
        chunk.free_slots.push_back(slot);
    }
    const u32 index = static_cast<u32>(chunks.size());
    const VkDeviceMemory memory = *chunk.memory;
    chunks.push_back(std::move(chunk));
    return Tile{.memory = memory, .offset = 0, .chunk = index};
}

std::optional<SparseTilePool::Tile> SparseTilePool::ZeroRegion(u32 memory_type, u32 tiles,
                                                              Scheduler& scheduler) {
    std::scoped_lock lock{mutex};
    for (const ZeroRegionEntry& entry : zero_regions) {
        if (entry.memory_type == memory_type && entry.tiles >= tiles) {
            return Tile{.memory = *entry.memory, .offset = 0, .chunk = ~0U};
        }
    }
    const VkDeviceSize size = TileSize * tiles;
    const auto& dld = device.GetDispatchLoader();
    const VkDevice logical = *device.GetLogical();
    // Zero it on the GPU through a buffer over the same memory.
    const VkBufferCreateInfo buffer_ci{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .size = size,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    VkBuffer buffer{};
    if (dld.vkCreateBuffer(logical, &buffer_ci, nullptr, &buffer) != VK_SUCCESS) {
        return std::nullopt;
    }
    const VkMemoryRequirements requirements =
        device.GetLogical().GetBufferMemoryRequirements(buffer);
    if ((requirements.memoryTypeBits & (1U << memory_type)) == 0 || requirements.size > size) {
        vk::NoteDescriptorObjectDestroyed();
        dld.vkDestroyBuffer(logical, buffer, nullptr);
        return std::nullopt;
    }
    vk::DeviceMemory memory;
    try {
        memory = device.GetLogical().AllocateMemory(VkMemoryAllocateInfo{
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .pNext = nullptr,
            .allocationSize = size,
            .memoryTypeIndex = memory_type,
        });
    } catch (const vk::Exception&) {
        vk::NoteDescriptorObjectDestroyed();
        dld.vkDestroyBuffer(logical, buffer, nullptr);
        return std::nullopt;
    }
    vk::Check(dld.vkBindBufferMemory(logical, buffer, *memory, 0));
    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([buffer, size](vk::CommandBuffer cmdbuf) {
        cmdbuf.FillBuffer(buffer, 0, size, 0);
    });
    scheduler.Finish();
    vk::NoteDescriptorObjectDestroyed();
    dld.vkDestroyBuffer(logical, buffer, nullptr);
    const VkDeviceMemory handle = *memory;
    // Smaller regions stay alive: images created earlier are bound to them.
    zero_regions.push_back(ZeroRegionEntry{
        .memory_type = memory_type, .tiles = tiles, .memory = std::move(memory)});
    return Tile{.memory = handle, .offset = 0, .chunk = ~0U};
}

void SparseTilePool::Free(const Tile& tile, u64 tick) {
    std::scoped_lock lock{mutex};
    pending_free.emplace_back(tile, tick);
}

void SparseTilePool::RecordZeroFill(const Tile& tile, Scheduler& scheduler) {
    VkBuffer buffer{};
    {
        std::scoped_lock lock{mutex};
        buffer = tile.chunk < chunks.size() ? chunks[tile.chunk].buffer : VK_NULL_HANDLE;
    }
    if (!buffer) {
        return;
    }
    const VkMemoryBarrier barrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
    };
    scheduler.RecordWithUploadBuffer(
        [buffer, offset = tile.offset, barrier](vk::CommandBuffer, vk::CommandBuffer upload) {
            upload.FillBuffer(buffer, offset, TileSize, 0);
            upload.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, barrier);
        });
}

void SparseTilePool::Tick(u64 completed_tick) {
    std::scoped_lock lock{mutex};
    while (!pending_free.empty() && pending_free.front().second <= completed_tick) {
        const Tile& tile = pending_free.front().first;
        chunks[tile.chunk].free_slots.push_back(static_cast<u32>(tile.offset / TileSize));
        pending_free.pop_front();
    }
}

namespace {
// Sparse residency is decided per image. Each distinct outcome (reason, format, type, whether the
// image has mips or layers) is logged its 1st, 10th, 100th... time, so a tester's log shows where
// residency applies and how often, without a line per texture.
class SparseResidencyLog {
public:
    /// Returns how many times this outcome has happened when it should be logged now, else 0.
    u64 Count(const std::string& key) {
        std::scoped_lock lock{mutex};
        auto it = counts.find(key);
        if (it == counts.end()) {
            if (counts.size() >= MaxKeys) {
                return 0;
            }
            it = counts.emplace(key, 0).first;
        }
        const u64 count = ++it->second;
        u64 power = 1;
        while (power < count) {
            power *= 10;
        }
        return power == count ? count : 0;
    }

private:
    static constexpr size_t MaxKeys = 256;
    std::mutex mutex;
    std::unordered_map<std::string, u64> counts;
};

SparseResidencyLog& GetSparseResidencyLog() {
    static SparseResidencyLog log;
    return log;
}

template <typename DetailFn>
void ReportSparse(const ImageInfo& info, GPUVAddr gpu_addr, std::string_view outcome,
                  DetailFn&& detail) {
    const std::string key =
        std::format("{}|{}|{}|{}|{}", outcome, info.format, info.type, info.resources.levels > 1,
                    info.resources.layers > 1);
    const u64 count = GetSparseResidencyLog().Count(key);
    if (count == 0) {
        return;
    }
    // The detail can be costly (it may query the driver), so only the first occurrence has one.
    const std::string text = count == 1 ? detail() : std::string{};
    LOG_INFO(Render_Vulkan,
             "Sparse texture {} (x{}): {} {} {}x{}x{} levels={} layers={} block={},{},{} "
             "spacing={} at {:#x}{}{}",
             outcome, count, info.format, info.type, info.size.width, info.size.height,
             info.size.depth, info.resources.levels, info.resources.layers, info.block.width,
             info.block.height, info.block.depth, info.tile_width_spacing, gpu_addr,
             text.empty() ? "" : ": ", text);
}

/// Whether unbound sparse pages read as zero, as residencyNonResidentStrict promises. RADV makes
/// the promise but returned garbage from unbound pages of 3D block-compressed images on RDNA3
/// (specks, white fog, black reflections in Metroid Prime 4); its 2D images weren't checked, so
/// the promise isn't relied on there at all.
bool UnboundSparseReadsZero(const Device& device) {
    return device.IsSparseResidencyNonResidentStrict() &&
           device.GetDriverID() != VK_DRIVER_ID_MESA_RADV;
}

/// Logs once what the GPU supports for sparse residency, and why it can't be used if it can't.
void LogSparseDeviceOnce(const Device& device) {
    static std::once_flag once;
    std::call_once(once, [&device] {
        const auto& properties = device.GetSparseProperties();
        LOG_INFO(Render_Vulkan,
                 "Sparse residency support: binding={} image2D={} image3D={} aliased={} "
                 "nonResidentStrict={} standardShape2D={} standardShape3D={}",
                 device.IsSparseBindingSupported(), device.IsSparseResidencyImageSupported(false),
                 device.IsSparseResidencyImageSupported(true),
                 device.IsSparseResidencyAliasedSupported(),
                 device.IsSparseResidencyNonResidentStrict(),
                 properties.residencyStandard2DBlockShape != VK_FALSE,
                 properties.residencyStandard3DBlockShape != VK_FALSE);
        std::string problems;
        const auto add = [&problems](std::string_view problem) {
            problems += problems.empty() ? "" : "; ";
            problems += problem;
        };
        if (!device.IsSparseBindingSupported()) {
            add("no sparse binding on the graphics queue");
        } else {
            if (!device.IsSparseResidencyImageSupported(false)) {
                add("no sparse residency for 2D images");
            }
            if (!device.IsSparseResidencyImageSupported(true)) {
                add("no sparse residency for 3D images");
            }
        }
        if (!device.IsSparseResidencyAliasedSupported() && !UnboundSparseReadsZero(device)) {
            add(device.IsSparseResidencyNonResidentStrict()
                    ? "no aliased binding, and unbound regions don't reliably read zero (RADV)"
                    : "neither aliased binding nor zero reads from unbound regions");
        }
        if (properties.residencyStandard2DBlockShape == VK_FALSE) {
            add("non-standard 2D sparse tile shapes");
        }
        if (properties.residencyStandard3DBlockShape == VK_FALSE) {
            add("non-standard 3D sparse tile shapes");
        }
        if (!problems.empty()) {
            LOG_WARNING(Render_Vulkan,
                        "Sparse textures will use regular images where affected: {}", problems);
        }
    });
}

/// For a sparse image with mip levels or array layers: whether its guest pages would map onto
/// the host's sparse tiles, level by level, with the host's mip tail and the layer stride.
std::string AnalyzeSparseMipsLayers(const Device& device, const ImageInfo& info,
                                    const VkImageCreateInfo& image_ci) {
    constexpr u64 page_size = SparseTilePool::TileSize;
    const auto format_properties = device.GetPhysical().GetSparseImageFormatProperties(
        image_ci.format, image_ci.imageType, image_ci.samples, image_ci.usage, image_ci.tiling);
    if (format_properties.size() != 1) {
        return std::format("host lists {} sparse formats", format_properties.size());
    }
    const VkExtent3D granularity = format_properties[0].imageGranularity;
    const auto& dld = device.GetDispatchLoader();
    const VkDevice logical = *device.GetLogical();
    VkImage handle{};
    if (dld.vkCreateImage(logical, &image_ci, nullptr, &handle) != VK_SUCCESS) {
        return "host can't create it as a sparse image";
    }
    u32 num_requirements = 0;
    dld.vkGetImageSparseMemoryRequirements(logical, handle, &num_requirements, nullptr);
    std::vector<VkSparseImageMemoryRequirements> requirements(num_requirements);
    dld.vkGetImageSparseMemoryRequirements(logical, handle, &num_requirements,
                                           requirements.data());
    dld.vkDestroyImage(logical, handle, nullptr);
    if (requirements.size() != 1) {
        return std::format("host lists {} sparse memory requirements", requirements.size());
    }
    const VkSparseImageMemoryRequirements& host = requirements[0];
    const u32 levels = static_cast<u32>(info.resources.levels);
    const u32 tail_level = (std::min)(host.imageMipTailFirstLod, levels);
    bool fits = true;
    std::string guest;
    for (u32 level = 0; level < tail_level; ++level) {
        const auto layout = VideoCommon::ComputeSparseLevelLayout(info, level, page_size);
        const bool match = layout && layout->page_texels.width == granularity.width &&
                           layout->page_texels.height == granularity.height &&
                           layout->page_texels.depth == granularity.depth;
        fits = fits && match;
        if (match) {
            guest += std::format(" L{}:ok", level);
        } else if (layout) {
            guest += std::format(" L{}:{}x{}x{}", level, layout->page_texels.width,
                                 layout->page_texels.height, layout->page_texels.depth);
        } else {
            guest += std::format(" L{}:unaligned", level);
        }
    }
    if (tail_level < levels) {
        const u64 tail_offset = VideoCommon::CalculateMipLevelOffsets(info)[tail_level];
        const bool aligned = tail_offset % page_size == 0;
        fits = fits && aligned;
        guest += std::format(" tail@{:#x}{}", tail_offset, aligned ? "" : "(unaligned)");
    }
    if (info.resources.layers > 1) {
        const u64 stride = VideoCommon::CalculateLayerStride(info);
        const bool aligned = stride % page_size == 0;
        fits = fits && aligned;
        guest += std::format(" layer_stride={:#x}{}", stride, aligned ? "" : "(unaligned)");
    }
    return std::format("would {}fit; host tile {}x{}x{}{}, host tail from level {} ({:#x} "
                       "bytes, stride {:#x}{}); guest:{}",
                       fits ? "" : "not ", granularity.width, granularity.height,
                       granularity.depth,
                       (format_properties[0].flags &
                        VK_SPARSE_IMAGE_FORMAT_NONSTANDARD_BLOCK_SIZE_BIT) != 0
                           ? " (non-standard)"
                           : "",
                       host.imageMipTailFirstLod, host.imageMipTailSize,
                       host.imageMipTailStride,
                       (host.formatProperties.flags & VK_SPARSE_IMAGE_FORMAT_SINGLE_MIPTAIL_BIT) !=
                               0
                           ? ", single tail"
                           : "",
                       guest);
}
} // Anonymous namespace

namespace {
/// The binds of a whole sparse image to its zero region, in the largest boxes the region covers.
std::vector<VkSparseImageMemoryBind> MakeSparseZeroBinds(const VideoCommon::ImageInfo& info,
                                                         const VideoCommon::SparsePageLayout& layout,
                                                         u32 zero_box_pages, VkDeviceMemory memory,
                                                         VkImageAspectFlags aspect_mask) {
    const u32 width = info.size.width;
    const u32 height = info.size.height;
    const u32 depth = info.type == ImageType::e3D ? info.size.depth : 1U;
    const u32 box_w = zero_box_pages >= layout.pages_x ? width : layout.page_texels.width;
    const u32 box_h = zero_box_pages >= layout.pages_x * layout.pages_y ? height
                                                                        : layout.page_texels.height;
    const u32 box_d = layout.page_texels.depth;
    std::vector<VkSparseImageMemoryBind> binds;
    for (u32 z = 0; z < depth; z += box_d) {
        for (u32 y = 0; y < height; y += box_h) {
            for (u32 x = 0; x < width; x += box_w) {
                binds.push_back(VkSparseImageMemoryBind{
                    .subresource = {.aspectMask = aspect_mask, .mipLevel = 0, .arrayLayer = 0},
                    .offset = {static_cast<s32>(x), static_cast<s32>(y), static_cast<s32>(z)},
                    .extent = {(std::min)(box_w, width - x), (std::min)(box_h, height - y),
                               (std::min)(box_d, depth - z)},
                    .memory = memory,
                    .memoryOffset = 0,
                    .flags = 0,
                });
            }
        }
    }
    return binds;
}

/// Whether a kept sparse image can stand in for one with this guest and host description: the
/// same guest layout (so the same guest pages map to the same texel boxes) and the same host
/// image (equal host sizes alone don't make the page numbering the same).
bool SameSparseKind(const VideoCommon::ImageInfo& a, const VkImageCreateInfo& a_ci,
                    const VideoCommon::ImageInfo& b, const VkImageCreateInfo& b_ci) {
    return a.format == b.format && a.type == b.type && a.size == b.size && a.block == b.block &&
           a.tile_width_spacing == b.tile_width_spacing &&
           a.resources.levels == b.resources.levels && a.resources.layers == b.resources.layers &&
           a.layer_stride == b.layer_stride && a.num_samples == b.num_samples &&
           a_ci.flags == b_ci.flags && a_ci.imageType == b_ci.imageType &&
           a_ci.format == b_ci.format && a_ci.extent.width == b_ci.extent.width &&
           a_ci.extent.height == b_ci.extent.height && a_ci.extent.depth == b_ci.extent.depth &&
           a_ci.mipLevels == b_ci.mipLevels && a_ci.arrayLayers == b_ci.arrayLayers &&
           a_ci.samples == b_ci.samples && a_ci.tiling == b_ci.tiling && a_ci.usage == b_ci.usage;
}
} // Anonymous namespace

void TextureCacheRuntime::AddRecycledSparse(RecycledSparseImage&& image) {
    constexpr size_t MAX_RECYCLED_SPARSE = 32;
    if (recycled_sparse.size() >= MAX_RECYCLED_SPARSE &&
        scheduler.IsFree(recycled_sparse.front().ready_tick)) {
        recycled_sparse.erase(recycled_sparse.begin());
    }
    recycled_sparse.push_back(std::move(image));
}

void TextureCacheRuntime::RequestSparseSpare(SparseSpareRequest&& request) {
    // Enough for the images an area change replaces at once (MP4: 6 of 2 kinds).
    constexpr size_t MAX_SPARES_PER_KIND = 8;
    const auto same = [&](const VideoCommon::ImageInfo& info, const VkImageCreateInfo& ci) {
        return SameSparseKind(info, ci, request.info, request.create_info);
    };
    const size_t kept =
        std::ranges::count_if(recycled_sparse, [&](const auto& r) {
            return same(r.info, r.create_info);
        }) +
        std::ranges::count_if(sparse_spare_requests, [&](const auto& r) {
            return same(r.info, r.create_info);
        });
    if (kept < MAX_SPARES_PER_KIND) {
        sparse_spare_requests.push_back(std::move(request));
    }
}

void TextureCacheRuntime::MakeSparseSpare() {
    if (sparse_spare_requests.empty()) {
        return;
    }
    const SparseSpareRequest request = std::move(sparse_spare_requests.front());
    sparse_spare_requests.pop_front();
    // Created as Image::TryCreateSparseResident creates it.
    VkImageCreateInfo image_ci = request.create_info;
    const std::span<const VkFormat> formats = ViewFormats(request.info.format);
    const VkImageFormatListCreateInfo image_format_list{
        .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
        .pNext = nullptr,
        .viewFormatCount = static_cast<u32>(formats.size()),
        .pViewFormats = formats.data(),
    };
    if (formats.size() > 1 && device.IsKhrImageFormatListSupported()) {
        image_ci.pNext = &image_format_list;
    }
    const auto& dld = device.GetDispatchLoader();
    const VkDevice logical = *device.GetLogical();
    VkImage handle{};
    if (dld.vkCreateImage(logical, &image_ci, nullptr, &handle) != VK_SUCCESS) {
        return;
    }
    vk::Image image(handle, image_ci.usage, logical, memory_allocator.Handle(), VK_NULL_HANDLE,
                    dld);
    // Nothing uses it yet: the binds needn't wait for earlier work.
    const u64 tick = scheduler.BindSparseImage(
        handle,
        MakeSparseZeroBinds(request.info, request.layout, request.zero_box_pages,
                            request.zero_tile->memory, request.aspect_mask),
        false, 0);
    if (tick == 0) {
        sparse_spare_requests.clear(); // no timeline semaphore: spares would cost CPU waits
        return;
    }
    if (VideoCore::FrameDiag::Enabled()) {
        LOG_INFO(Render_Vulkan, "Spare sparse image {}x{}x{} bound to zeros",
                 request.info.size.width, request.info.size.height, request.info.size.depth);
    }
    AddRecycledSparse({
        .info = request.info,
        .create_info = request.create_info,
        .image = std::move(image),
        .memory_type = request.memory_type,
        .zero_tile = request.zero_tile,
        .zero_box_pages = request.zero_box_pages,
        .ready_tick = tick,
        .unused_frames = 0,
        .spare = true,
    });
}

bool Image::TryCreateSparseResident() {
    if (!info.is_sparse) {
        return false;
    }
    // For A/B tests: sparse textures as regular images, the whole guest range uploaded.
    static const bool disabled = std::getenv("EDEN_NO_SPARSE_RESIDENT") != nullptr;
    if (disabled) {
        return false;
    }
    const Device& device = runtime->device;
    LogSparseDeviceOnce(device);
    const auto no_detail = [] { return std::string{}; };
    const auto reject = [this](std::string_view reason, auto&& detail) {
        ReportSparse(info, gpu_addr, reason, detail);
        return false;
    };
    const bool is_3d = info.type == ImageType::e3D;
    // Compressed formats only: they can't be render targets, so the GPU writes them only through
    // copies and reinterpreting views, which PrepareSparseWrite guards.
    if (info.type != ImageType::e2D && !is_3d) {
        return reject("not resident: not 2D or 3D", no_detail);
    }
    if (info.rescaleable) {
        return reject("not resident: resolution-scaled", no_detail);
    }
    if (VideoCore::Surface::DefaultBlockWidth(info.format) == 1) {
        return reject("not resident: uncompressed", no_detail);
    }
    if (True(flags & (VideoCommon::ImageFlagBits::Converted |
                      VideoCommon::ImageFlagBits::AcceleratedUpload |
                      VideoCommon::ImageFlagBits::AsynchronousDecode))) {
        return reject("not resident: converted or decoded on upload", no_detail);
    }
    if (!device.IsSparseResidencyImageSupported(is_3d)) {
        return reject("not resident: GPU lacks residency for this type", no_detail);
    }
    // Pages without data must read as zero: left unbound where the device reliably reads those
    // as zero, otherwise bound to a shared zero tile (which needs aliased binding).
    const bool use_zero_tile = !UnboundSparseReadsZero(device);
    if (use_zero_tile && !device.IsSparseResidencyAliasedSupported()) {
        return reject("not resident: GPU can't make unbound pages read zero", no_detail);
    }
    // Sparse images keep storage usage: they aren't compressed and AddStorageUsage can't replace
    // them.
    VkImageCreateInfo image_ci = MakeImageCreateInfo(device, info, std::nullopt, true);
    // Sparse images can't be 2D-array or cube compatible.
    image_ci.flags &= ~(VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT |
                        VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT);
    image_ci.flags |= VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT;
    if (use_zero_tile) {
        image_ci.flags |= VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;
    }
    const auto layout = VideoCommon::ComputeSparsePageLayout(info, SparseTilePool::TileSize);
    if (!layout) {
        if (info.num_samples != 1) {
            return reject("not resident: multisampled", no_detail);
        }
        if (info.resources.levels > 1 || info.resources.layers > 1) {
            return reject("not resident: has mip levels or layers (unsupported yet)",
                          [&] { return AnalyzeSparseMipsLayers(device, info, image_ci); });
        }
        return reject("not resident: guest pages aren't whole texel boxes", no_detail);
    }
    const std::span<const VkFormat> view_formats = runtime->ViewFormats(info.format);
    const VkImageFormatListCreateInfo image_format_list{
        .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
        .pNext = nullptr,
        .viewFormatCount = static_cast<u32>(view_formats.size()),
        .pViewFormats = view_formats.data(),
    };
    if (view_formats.size() > 1) {
        image_ci.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
        if (device.IsKhrImageFormatListSupported()) {
            image_ci.pNext = &image_format_list;
        }
    }
    // The device's sparse block must be exactly the box one guest page covers.
    const auto format_properties = device.GetPhysical().GetSparseImageFormatProperties(
        image_ci.format, image_ci.imageType, image_ci.samples, image_ci.usage, image_ci.tiling);
    if (format_properties.size() != 1) {
        return reject("not resident: host has no single sparse format", [&] {
            return std::format("{} entries", format_properties.size());
        });
    }
    if (format_properties[0].imageGranularity.width != layout->page_texels.width ||
        format_properties[0].imageGranularity.height != layout->page_texels.height ||
        format_properties[0].imageGranularity.depth != layout->page_texels.depth) {
        return reject("not resident: host tile shape differs", [&] {
            const VkExtent3D host = format_properties[0].imageGranularity;
            return std::format("host {}x{}x{}{}, guest page {}x{}x{}", host.width, host.height,
                               host.depth,
                               (format_properties[0].flags &
                                VK_SPARSE_IMAGE_FORMAT_NONSTANDARD_BLOCK_SIZE_BIT) != 0
                                   ? " (non-standard)"
                                   : "",
                               layout->page_texels.width, layout->page_texels.height,
                               layout->page_texels.depth);
        });
    }
    VkImageCreateInfo stored_ci = image_ci;
    stored_ci.pNext = nullptr;
    if (use_zero_tile && TryReuseSparseImage(*layout, stored_ci)) {
        return true;
    }
    const auto& dld = device.GetDispatchLoader();
    const VkDevice logical = *device.GetLogical();
    VkImage handle{};
    if (dld.vkCreateImage(logical, &image_ci, nullptr, &handle) != VK_SUCCESS) {
        return reject("not resident: host can't create the sparse image", no_detail);
    }
    VkMemoryRequirements requirements{};
    dld.vkGetImageMemoryRequirements(logical, handle, &requirements);
    u32 num_sparse_requirements = 0;
    dld.vkGetImageSparseMemoryRequirements(logical, handle, &num_sparse_requirements, nullptr);
    std::vector<VkSparseImageMemoryRequirements> sparse_requirements(num_sparse_requirements);
    dld.vkGetImageSparseMemoryRequirements(logical, handle, &num_sparse_requirements,
                                           sparse_requirements.data());
    // Level 0 must not be part of a mip tail (which needs opaque binds).
    const bool level0_in_tail = std::ranges::any_of(
        sparse_requirements, [](const VkSparseImageMemoryRequirements& requirement) {
            return requirement.imageMipTailFirstLod == 0;
        });
    const auto memory_properties = device.GetPhysical().GetMemoryProperties().memoryProperties;
    std::optional<u32> memory_type;
    for (u32 type = 0; type < memory_properties.memoryTypeCount; ++type) {
        if ((requirements.memoryTypeBits & (1U << type)) != 0 &&
            (memory_properties.memoryTypes[type].propertyFlags &
             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) {
            memory_type = type;
            break;
        }
    }
    if (num_sparse_requirements == 0 || level0_in_tail || !memory_type ||
        SparseTilePool::TileSize % requirements.alignment != 0) {
        dld.vkDestroyImage(logical, handle, nullptr);
        return reject("not resident: host memory requirements don't fit", [&] {
            return std::format("sparse requirements={} level0_in_tail={} device_local={} "
                               "alignment={:#x}",
                               num_sparse_requirements, level0_in_tail, memory_type.has_value(),
                               requirements.alignment);
        });
    }
    original_image = vk::Image(handle, image_ci.usage, logical, runtime->memory_allocator.Handle(),
                               VK_NULL_HANDLE, dld);
    sparse = std::make_unique<SparseState>();
    sparse->created_tick = scheduler->CurrentTick();
    sparse->create_info = stored_ci;
    sparse->layout = *layout;
    sparse->memory_type = *memory_type;
    sparse->tiles.resize(layout->NumPages());
    if (use_zero_tile) {
        // Zeros are bound in the largest boxes a zero region of at most MaxZeroTiles covers.
        constexpr u32 MaxZeroTiles = 256; // 16 MiB
        const u32 slab_pages = layout->pages_x * layout->pages_y;
        sparse->zero_box_pages = slab_pages <= MaxZeroTiles      ? slab_pages
                                 : layout->pages_x <= MaxZeroTiles ? layout->pages_x
                                                                   : 1;
        sparse->zero_tile =
            runtime->sparse_tiles.ZeroRegion(*memory_type, sparse->zero_box_pages, *scheduler);
        if (!sparse->zero_tile) {
            // No zero tile, and unbound pages can't be trusted to read zero: a regular image.
            sparse.reset();
            original_image.reset();
            return reject("not resident: no zero tile memory", no_detail);
        }
    }
    if (sparse->zero_tile) {
        RequestSpare();
    }
    if (VideoCore::FrameDiag::Enabled()) {
        LOG_INFO(Render_Vulkan, "Sparse image at 0x{:x} {}x{}x{} ({} pages) created new; {} kept for "
                                "reuse",
                 gpu_addr, info.size.width, info.size.height, info.size.depth, layout->NumPages(),
                 runtime->recycled_sparse.size());
    }
    ReportSparse(info, gpu_addr, "resident", [&] {
        // The general per-level layout should agree with the one in use; a mismatch would need
        // fixing before mips and layers can rely on it.
        const auto level0 =
            VideoCommon::ComputeSparseLevelLayout(info, 0, SparseTilePool::TileSize);
        const bool agrees = level0 && level0->page_texels.width == layout->page_texels.width &&
                            level0->page_texels.height == layout->page_texels.height &&
                            level0->page_texels.depth == layout->page_texels.depth &&
                            level0->NumPages() == layout->NumPages();
        return std::format("{} pages of {}x{}x{} texels{}", layout->NumPages(),
                           layout->page_texels.width, layout->page_texels.height,
                           layout->page_texels.depth,
                           agrees ? "" : " (per-level layout disagrees)");
    });
    return true;
}

bool Image::TryReuseSparseImage(const VideoCommon::SparsePageLayout& layout,
                                const VkImageCreateInfo& create_info) {
    auto& pool = runtime->recycled_sparse;
    const auto it = std::ranges::find_if(pool, [&](const auto& recycled) {
        return SameSparseKind(recycled.info, recycled.create_info, info, create_info);
    });
    if (it == pool.end()) {
        return false;
    }
    original_image = std::move(it->image);
    sparse = std::make_unique<SparseState>();
    sparse->created_tick = scheduler->CurrentTick();
    sparse->create_info = create_info;
    sparse->layout = layout; // this image's own, computed from its info
    sparse->memory_type = it->memory_type;
    sparse->tiles.resize(layout.NumPages());
    sparse->zero_tile = it->zero_tile;
    sparse->zero_box_pages = it->zero_box_pages;
    sparse->zero_bound = true;
    sparse->recycled_after_tick = it->ready_tick;
    sparse->last_bind_tick = it->ready_tick;
    const bool spare = it->spare;
    pool.erase(it);
    if (VideoCore::FrameDiag::Enabled()) {
        LOG_INFO(Render_Vulkan, "Sparse image at 0x{:x} ({} pages) reuses a {} image", gpu_addr,
                 layout.NumPages(), spare ? "spare" : "recycled");
    }
    RequestSpare();
    ReportSparse(info, gpu_addr, "resident (recycled image)", [&] {
        return std::format("{} pages of {}x{}x{} texels", layout.NumPages(),
                           layout.page_texels.width, layout.page_texels.height,
                           layout.page_texels.depth);
    });
    return true;
}

void Image::RequestSpare() {
    runtime->RequestSparseSpare({
        .info = info,
        .create_info = sparse->create_info,
        .layout = sparse->layout,
        .memory_type = sparse->memory_type,
        .zero_tile = sparse->zero_tile,
        .zero_box_pages = sparse->zero_box_pages,
        .aspect_mask = aspect_mask,
    });
}

VkSparseImageMemoryBind Image::SparsePageBind(u32 page, VkDeviceMemory memory,
                                              VkDeviceSize offset) const {
    const auto& layout = sparse->layout;
    const VideoCommon::Offset3D origin = layout.PageOffset(page);
    return VkSparseImageMemoryBind{
        .subresource = {.aspectMask = aspect_mask, .mipLevel = 0, .arrayLayer = 0},
        .offset = {origin.x, origin.y, origin.z},
        .extent =
            {
                (std::min)(layout.page_texels.width, info.size.width - origin.x),
                (std::min)(layout.page_texels.height, info.size.height - origin.y),
                (std::min)(layout.page_texels.depth,
                           (info.type == ImageType::e3D ? info.size.depth : 1U) - origin.z),
            },
        .memory = memory,
        .memoryOffset = offset,
        .flags = 0,
    };
}

void Image::UpdateResidency(std::span<const u32> bind, std::span<const u32> unbind) {
    const auto& layout = sparse->layout;
    // The update made with the image, before any work used it: its binds needn't wait for the
    // work submitted before (on RADV that wait is a CPU wait that holds up the queue).
    const bool first_update =
        !sparse->updated && scheduler->CurrentTick() == sparse->created_tick;
    // Checked, not assumed: the image must not be used by any recorded command yet.
    const bool first_use = first_update && !used_by_commands;
    if (first_update && used_by_commands) {
        LOG_WARNING(Render_Vulkan, "Sparse image at 0x{:x} was used before its first binds: "
                                   "they wait for earlier work",
                    gpu_addr);
    }
    sparse->updated = true;
    const auto make_bind = [this](u32 page, VkDeviceMemory memory, VkDeviceSize offset) {
        return SparsePageBind(page, memory, offset);
    };
    const auto in_image = [&](u32 page) {
        const VideoCommon::Offset3D origin = layout.PageOffset(page);
        const u32 depth = info.type == ImageType::e3D ? info.size.depth : 1U;
        return page < sparse->tiles.size() && static_cast<u32>(origin.x) < info.size.width &&
               static_cast<u32>(origin.y) < info.size.height && static_cast<u32>(origin.z) < depth;
    };
    std::vector<VkSparseImageMemoryBind> binds;
    // Tiles taken from pages are only free once the bind that takes them away has run: it runs at
    // a tick of its own, after the work recorded so far (Scheduler::BindSparseImage), so they are
    // released at that tick below, not at the current one (another page could otherwise get a tile
    // this one still maps, and the two would show each other's data).
    std::vector<SparseTilePool::Tile> unbound_tiles;
    for (const u32 page : unbind) {
        if (!in_image(page) || !sparse->tiles[page]) {
            continue;
        }
        if (sparse->materialized) {
            // Keeps its tile, which reads as zero like an unmapped page.
            runtime->sparse_tiles.RecordZeroFill(*sparse->tiles[page], *scheduler);
            continue;
        }
        binds.push_back(sparse->zero_tile
                            ? make_bind(page, sparse->zero_tile->memory, 0)
                            : make_bind(page, VK_NULL_HANDLE, 0));
        unbound_tiles.push_back(*sparse->tiles[page]);
        sparse->tiles[page].reset();
    }
    if (sparse->zero_tile && !sparse->zero_bound) {
        // First update: zeros everywhere, in big boxes, before the tiles go over them.
        sparse->zero_bound = true;
        const std::vector<VkSparseImageMemoryBind> zero_binds =
            MakeSparseZeroBinds(info, layout, sparse->zero_box_pages, sparse->zero_tile->memory,
                                aspect_mask);
        sparse->last_bind_tick = (std::max)(
            sparse->last_bind_tick,
            SubmitSparseBinds(zero_binds, !first_use, sparse->recycled_after_tick));
    }
    // Pages next to each other along X whose tiles are next to each other in memory are bound
    // as one region: drivers bind a region's sparse blocks to consecutive memory along X (RADV
    // makes one kernel call per row of blocks in a region, ~20 us each, instead of one per page).
    std::optional<u32> merge_page; ///< the last page of binds.back(), when it may be extended
    for (const u32 page : bind) {
        if (!in_image(page) || sparse->tiles[page]) {
            continue;
        }
        const bool next_in_row = merge_page && page == *merge_page + 1 &&
                                 page % layout.pages_x != 0;
        const auto tile = runtime->sparse_tiles.Allocate(
            sparse->memory_type, next_in_row ? sparse->tiles[*merge_page] : std::nullopt);
        if (!tile) {
            break; // out of memory: the remaining pages read as zero
        }
        sparse->tiles[page] = tile;
        const VkSparseImageMemoryBind page_bind = make_bind(page, tile->memory, tile->offset);
        VkSparseImageMemoryBind* const last = binds.empty() ? nullptr : &binds.back();
        if (next_in_row && last->memory == page_bind.memory &&
            last->memoryOffset + VkDeviceSize{last->extent.width / layout.page_texels.width} *
                                     SparseTilePool::TileSize ==
                page_bind.memoryOffset) {
            last->extent.width += page_bind.extent.width;
        } else {
            binds.push_back(page_bind);
        }
        merge_page = page;
    }
    if (!binds.empty()) {
        sparse->last_bind_tick = (std::max)(
            sparse->last_bind_tick,
            SubmitSparseBinds(binds, !first_use, sparse->recycled_after_tick));
    }
    // The binds' tick (or, when the CPU waited for them, the current one: they're done).
    const u64 free_tick = (std::max)(sparse->last_bind_tick, scheduler->CurrentTick());
    for (const SparseTilePool::Tile& tile : unbound_tiles) {
        runtime->sparse_tiles.Free(tile, free_tick);
    }
}

u64 Image::ResidentBytes() const noexcept {
    if (!sparse) {
        return 0;
    }
    return SparseTilePool::TileSize *
           std::ranges::count_if(sparse->tiles, [](const auto& tile) { return tile.has_value(); });
}

void Image::UploadSparsePages(const StagingBufferRef& map,
                              std::span<const VideoCommon::BufferImageCopy> copies) {
    sparse->uploading_pages = true;
    UploadMemory(map, copies);
    sparse->uploading_pages = false;
}

void Image::PrepareSparseWrite() {
    if (!sparse || !sparse->zero_tile || sparse->materialized || sparse->uploading_pages) {
        return;
    }
    sparse->materialized = true;
    const auto& layout = sparse->layout;
    std::vector<VkSparseImageMemoryBind> binds;
    const u32 depth = info.type == ImageType::e3D ? info.size.depth : 1U;
    for (u32 page = 0; page < sparse->tiles.size(); ++page) {
        const VideoCommon::Offset3D origin = layout.PageOffset(page);
        if (sparse->tiles[page] || static_cast<u32>(origin.x) >= info.size.width ||
            static_cast<u32>(origin.y) >= info.size.height ||
            static_cast<u32>(origin.z) >= depth) {
            continue;
        }
        const auto tile = runtime->sparse_tiles.Allocate(sparse->memory_type);
        if (!tile) {
            LOG_ERROR(Render_Vulkan, "Out of memory for the tiles of a written sparse image");
            break;
        }
        runtime->sparse_tiles.RecordZeroFill(*tile, *scheduler);
        sparse->tiles[page] = tile;
        binds.push_back(VkSparseImageMemoryBind{
            .subresource = {.aspectMask = aspect_mask, .mipLevel = 0, .arrayLayer = 0},
            .offset = {origin.x, origin.y, origin.z},
            .extent = {(std::min)(layout.page_texels.width, info.size.width - origin.x),
                       (std::min)(layout.page_texels.height, info.size.height - origin.y),
                       (std::min)(layout.page_texels.depth, depth - origin.z)},
            .memory = tile->memory,
            .memoryOffset = tile->offset,
            .flags = 0,
        });
    }
    LOG_DEBUG(Render_Vulkan, "Sparse image {:#x} is written by the GPU: {} pages get own tiles",
              gpu_addr, binds.size());
    if (!binds.empty()) {
        SubmitSparseBinds(binds);
    }
}

u64 Image::SubmitSparseBinds(std::span<const VkSparseImageMemoryBind> binds,
                             bool after_earlier_work, u64 wait_tick) {
    // The work already submitted may still sample the image: an unbound tile would vanish under
    // it, and a newly bound one would show its old contents until the upload recorded next runs.
    // So the binds wait for that work, and the work recorded after them waits for the binds:
    // on the GPU, through the scheduler's timeline.
    if (const u64 tick = scheduler->BindSparseImage(*original_image, {binds.begin(), binds.end()},
                                                    after_earlier_work, wait_tick)) {
        return tick;
    }
    // Without a timeline semaphore the CPU waits instead, for both.
    const VkSemaphore timeline = scheduler->GetMasterSemaphore().TimelineHandle();
    if (timeline) {
        // Work recorded before the binds (uploads to the image's tiles, among others) must reach
        // the queue first, or the binds would overtake it. The worker thread submits command
        // buffers, so it is also waited for: a bind waiting for a value its own queue has not
        // been given a signal for yet would never run.
        scheduler->Flush();
        scheduler->WaitWorker();
    } else {
        scheduler->Finish();
    }
    const u64 last_submitted = scheduler->CurrentTick() - 1;
    const bool wait_timeline = timeline && last_submitted > 0;
    const VkTimelineSemaphoreSubmitInfo timeline_info{
        .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
        .pNext = nullptr,
        .waitSemaphoreValueCount = 1,
        .pWaitSemaphoreValues = &last_submitted,
        .signalSemaphoreValueCount = 0,
        .pSignalSemaphoreValues = nullptr,
    };
    const VkSparseImageMemoryBindInfo image_bind{
        .image = *original_image,
        .bindCount = static_cast<u32>(binds.size()),
        .pBinds = binds.data(),
    };
    const VkBindSparseInfo bind_info{
        .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
        .pNext = wait_timeline ? &timeline_info : nullptr,
        .waitSemaphoreCount = wait_timeline ? 1U : 0U,
        .pWaitSemaphores = wait_timeline ? &timeline : nullptr,
        .bufferBindCount = 0,
        .pBufferBinds = nullptr,
        .imageOpaqueBindCount = 0,
        .pImageOpaqueBinds = nullptr,
        .imageBindCount = 1,
        .pImageBinds = &image_bind,
        .signalSemaphoreCount = 0,
        .pSignalSemaphores = nullptr,
    };
    vk::Fence fence = runtime->device.GetLogical().CreateFence(VkFenceCreateInfo{
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
    });
    VkResult result = VK_ERROR_UNKNOWN;
    {
        std::scoped_lock lock{scheduler->submit_mutex};
        result = runtime->device.GetGraphicsQueue().BindSparse(bind_info, *fence);
    }
    if (result == VK_SUCCESS) {
        fence.Wait();
    } else {
        LOG_ERROR(Render_Vulkan, "vkQueueBindSparse failed: {}", static_cast<int>(result));
    }
    return 0;
}

Image::Image(const VideoCommon::NullImageParams& params) : VideoCommon::ImageBase{params} {}

Image::~Image() {
    if (sparse && runtime != nullptr) {
        // An image whose pages are all zeros or private tiles can be reused by one with the same
        // guest layout (TryCreateSparseResident): its tiles are bound back to the zero tile, after
        // the work that may still use them, and the bare image is kept. Not one the GPU wrote
        // (every page has a tile then: rebinding them all would cost what is saved).
        static const bool no_recycle = std::getenv("EDEN_NO_SPARSE_RECYCLE") != nullptr;
        const bool recycle = !no_recycle && !runtime->tearing_down && sparse->zero_tile &&
                             sparse->zero_bound && !sparse->materialized && original_image;
        u64 ready_tick = 0;
        if (recycle) {
            std::vector<VkSparseImageMemoryBind> binds;
            for (u32 page = 0; page < sparse->tiles.size(); ++page) {
                if (sparse->tiles[page]) {
                    binds.push_back(SparsePageBind(page, sparse->zero_tile->memory, 0));
                }
            }
            ready_tick = binds.empty() ? sparse->last_bind_tick : SubmitSparseBinds(binds);
        }
        // Nothing submitted after now can use the image: its tiles are free once the GPU gets
        // past the current tick.
        const u64 tick = scheduler->CurrentTick();
        for (const auto& tile : sparse->tiles) {
            if (tile) {
                runtime->sparse_tiles.Free(*tile, tick);
            }
        }
        if (VideoCore::FrameDiag::Enabled()) {
            LOG_INFO(Render_Vulkan, "Sparse image at 0x{:x} ({} pages, {} resident) destroyed: {}",
                     gpu_addr, sparse->tiles.size(),
                     std::ranges::count_if(sparse->tiles, [](const auto& t) { return t.has_value(); }),
                     recycle                     ? "kept for reuse"
                     : no_recycle                ? "not kept (disabled)"
                     : runtime->tearing_down     ? "not kept (shutting down)"
                     : sparse->materialized  ? "not kept (written by the GPU)"
                                             : "not kept (no zero tile)");
        }
        if (recycle) {
            runtime->AddRecycledSparse({
                .info = info,
                .create_info = sparse->create_info,
                .image = std::move(original_image),
                .memory_type = sparse->memory_type,
                .zero_tile = sparse->zero_tile,
                .zero_box_pages = sparse->zero_box_pages,
                .ready_tick = ready_tick,
                .unused_frames = 0,
            });
        }
    }
    if (ENABLE_MSAA_RESOLVE_CONSUME && runtime != nullptr) {
        if (original_image) {
            runtime->EraseResolveShadow(*original_image);
        }
        if (scaled_image) {
            runtime->EraseResolveShadow(*scaled_image);
        }
    }
}

void Image::AllocateComputeUnswizzleBuffer(u32 max_slices) {
    using VideoCore::Surface::BytesPerBlock;

    const u32 block_bytes  = BytesPerBlock(info.format); // 8 for BC1, 16 for BC6H
    const u32 block_width  = 4;
    const u32 block_height = 4;

    // BCn is 4x4x1 blocks
    const u32 blocks_x = (info.size.width  + block_width  - 1) / block_width;
    const u32 blocks_y = (info.size.height + block_height - 1) / block_height;
    const u32 blocks_z = (std::min)(max_slices, info.size.depth);

    const u64 block_count =
        static_cast<u64>(blocks_x) *
        static_cast<u64>(blocks_y) *
        static_cast<u64>(blocks_z);

    const VkDeviceSize required_size = block_count * block_bytes;
    if (has_compute_unswizzle_buffer && required_size <= compute_unswizzle_buffer_size) {
        return;
    }

    compute_unswizzle_buffer_size = required_size;

    VkBufferCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .size = compute_unswizzle_buffer_size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };

    compute_unswizzle_buffer =
        runtime->memory_allocator.CreateBuffer(ci, MemoryUsage::DeviceLocal);

    has_compute_unswizzle_buffer = true;
}

void Image::UploadMemory(VkBuffer buffer, VkDeviceSize offset,
                         std::span<const VideoCommon::BufferImageCopy> copies) {
    PrepareSparseWrite();
    // TODO: Move this to another API
    if (ENABLE_MSAA_RESOLVE_CONSUME && runtime != nullptr) {
        runtime->InvalidateResolveShadow(Handle());
    }
    const bool is_rescaled = True(flags & ImageFlagBits::Rescaled);
    if (is_rescaled) {
        ScaleDown(true);
    }

    const bool msaa_upload_is_depth = (aspect_mask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
    const bool wants_msaa_upload = info.num_samples > 1
        && ((aspect_mask & VK_IMAGE_ASPECT_COLOR_BIT) != 0 || msaa_upload_is_depth);

    if (wants_msaa_upload) {
        const bool msaa_upload_copies_stencil =
            msaa_upload_is_depth && (aspect_mask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0 &&
            runtime->device.IsExtShaderStencilExportSupported();
        VkImageAspectFlags upload_aspect_mask = aspect_mask;
        if (msaa_upload_is_depth) {
            upload_aspect_mask = VK_IMAGE_ASPECT_DEPTH_BIT;
            if (msaa_upload_copies_stencil) {
                upload_aspect_mask |= VK_IMAGE_ASPECT_STENCIL_BIT;
            }
        }
        const VkImageCreateInfo image_ci = MakeMsaaScratchImageCreateInfo(
            runtime->device, info, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        const VkImage temp_vk_image = runtime->AcquireMsaaScratchImage(image_ci);

        scheduler->RequestOutsideRenderPassOperationContext();
        auto vk_copies = TransformBufferImageCopies(copies, offset, upload_aspect_mask);
        const VkBuffer src_buffer = buffer;
        const VkImageAspectFlags vk_aspect_mask = upload_aspect_mask;

        scheduler->Record([src_buffer, temp_vk_image, vk_aspect_mask,
                           vk_copies](vk::CommandBuffer cmdbuf) {
            CopyBufferToImage(cmdbuf, src_buffer, temp_vk_image, vk_aspect_mask, false, vk_copies);
        });

        const auto [samples_x, samples_y] = VideoCommon::SamplesLog2(info.num_samples);
        boost::container::small_vector<VideoCommon::ImageCopy, 16> image_copies;
        image_copies.reserve(copies.size());
        for (const auto& copy : copies) {
            VideoCommon::ImageCopy image_copy{};
            image_copy.src_offset = {0, 0, 0};
            image_copy.dst_offset = {copy.image_offset.x >> samples_x,
                                     copy.image_offset.y >> samples_y, copy.image_offset.z};
            image_copy.src_subresource = copy.image_subresource;
            image_copy.dst_subresource = copy.image_subresource;
            image_copy.extent = {copy.image_extent.width >> samples_x,
                                 copy.image_extent.height >> samples_y, copy.image_extent.depth};
            image_copies.push_back(image_copy);
        }

        if (msaa_upload_is_depth) {
            runtime->blit_image_helper.CopyMSAADepth(runtime->render_pass_cache, Handle(),
                                                     info.format, temp_vk_image, info.format,
                                                     info.num_samples,
                                                     {image_copies.data(), image_copies.size()},
                                                     msaa_upload_copies_stencil, false);
        } else {
            runtime->blit_image_helper.CopyMSAA(runtime->render_pass_cache, Handle(), info.format,
                                                temp_vk_image, info.format, info.num_samples,
                                                {image_copies.data(), image_copies.size()}, false);
        }
        initialized = true;
        runtime->ReleaseMsaaScratchImage(temp_vk_image);

        if (is_rescaled) {
            ScaleUp();
        }
        return;
    }

    if (info.num_samples > 1) {
        if (is_rescaled) {
            ScaleUp();
        }
        return;
    }

    scheduler->RequestOutsideRenderPassOperationContext();
    auto vk_copies = TransformBufferImageCopies(copies, offset, aspect_mask);
    const VkBuffer src_buffer = buffer;
    const VkImage vk_image = *original_image;
    const VkImageAspectFlags vk_aspect_mask = aspect_mask;
    const bool was_initialized = std::exchange(initialized, true);

    scheduler->Record([src_buffer, vk_image, vk_aspect_mask, was_initialized,
                       vk_copies](vk::CommandBuffer cmdbuf) {
        CopyBufferToImage(cmdbuf, src_buffer, vk_image, vk_aspect_mask, was_initialized, vk_copies);
    });

    if (is_rescaled) {
        ScaleUp();
    }
}

bool Image::CanUnswizzleOnGpu() const {
    return runtime != nullptr && runtime->bl2d_buffer_unswizzle_pass &&
           guest_size_bytes <= runtime->device.GetMaxStorageBufferRange() &&
           BlockLinearUnswizzle2DBufferPass::IsSupported(*this);
}

bool Image::UploadSwizzledFromBuffer(VkBuffer buffer, VkDeviceSize offset) {
    if (offset % 4 != 0 || !CanUnswizzleOnGpu()) {
        return false;
    }
    if (ENABLE_MSAA_RESOLVE_CONSUME) {
        runtime->InvalidateResolveShadow(Handle());
    }
    auto [linear_buffer, copies] =
        runtime->bl2d_buffer_unswizzle_pass->Unswizzle(*this, buffer, offset);
    const VkImage vk_image = *original_image;
    const VkImageAspectFlags vk_aspect_mask = aspect_mask;
    const bool was_initialized = std::exchange(initialized, true);
    scheduler->Record([linear_buffer, vk_image, vk_aspect_mask, was_initialized,
                       copies = std::move(copies)](vk::CommandBuffer cmdbuf) {
        CopyBufferToImage(cmdbuf, linear_buffer, vk_image, vk_aspect_mask, was_initialized, copies);
    });
    return true;
}

void Image::UploadMemory(const StagingBufferRef& map, std::span<const BufferImageCopy> copies) {
    UploadMemory(map.buffer, map.offset, copies);
}

void Image::DownloadMemory(VkBuffer buffer, size_t offset,
                           std::span<const VideoCommon::BufferImageCopy> copies) {
    std::array buffer_handles{
        buffer,
    };
    std::array buffer_offsets{
        offset,
    };
    DownloadMemory(buffer_handles, buffer_offsets, copies);
}

namespace {

/// The commands of a color image readback (Image::DownloadMemory, Image::DownloadApart): the
/// image goes to TRANSFER_SRC, is copied into the buffers, and returns to GENERAL.
void RecordImageDownload(vk::CommandBuffer cmdbuf, VkImage image, VkImageAspectFlags aspect_mask,
                         std::span<const VkBuffer> buffers,
                         std::span<const boost::container::small_vector<VkBufferImageCopy, 16>>
                             vk_copies) {
    const VkImageMemoryBarrier read_barrier{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image,
        .subresourceRange{
            .aspectMask = aspect_mask,
            .baseMipLevel = 0,
            .levelCount = VK_REMAINING_MIP_LEVELS,
            .baseArrayLayer = 0,
            .layerCount = VK_REMAINING_ARRAY_LAYERS,
        },
    };
    cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           0, read_barrier);

    for (size_t index = 0; index < buffers.size(); index++) {
        cmdbuf.CopyImageToBuffer(image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffers[index],
                                 vk_copies[index]);
    }

    const VkMemoryBarrier memory_write_barrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
    };
    const VkImageMemoryBarrier image_write_barrier{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image,
        .subresourceRange{
            .aspectMask = aspect_mask,
            .baseMipLevel = 0,
            .levelCount = VK_REMAINING_MIP_LEVELS,
            .baseArrayLayer = 0,
            .layerCount = VK_REMAINING_ARRAY_LAYERS,
        },
    };
    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, vk::PIPELINE_STAGE_GRAPHICS_COMPUTE,
                           0, memory_write_barrier, nullptr, image_write_barrier);
}
} // Anonymous namespace

void Image::DownloadMemory(std::span<VkBuffer> buffers_span, std::span<size_t> offsets_span,
                            std::span<const VideoCommon::BufferImageCopy> copies) {
    const bool is_rescaled = True(flags & ImageFlagBits::Rescaled);
    // Split depth/stencil readbacks of a rescaled image copy straight from the scaled image (the
    // caller passes scaled coordinates and downsamples on the CPU). Scaling down first goes
    // through a helper blit on GPUs that can't blit depth-stencil (e.g. AMD with D32S8), and
    // that blit can drop the stencil, which holds the object IDs.
    const bool from_scaled = is_rescaled && copy_from_scaled && stencil_split_offset != 0 &&
                             info.num_samples == 1;
    if (is_rescaled && !from_scaled) {
        ScaleDown();
    }

    if (info.num_samples > 1) {
        if (runtime->CanDownloadMsaa(info)) {
            const bool msaa_download_is_depth =
                (aspect_mask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
            const bool msaa_download_copies_stencil =
                msaa_download_is_depth && (aspect_mask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0 &&
                runtime->device.IsExtShaderStencilExportSupported();
            VkImageUsageFlags scratch_usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            if (msaa_download_is_depth) {
                scratch_usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
            } else {
                scratch_usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
            }
            const VkImageCreateInfo image_ci =
                MakeMsaaScratchImageCreateInfo(runtime->device, info, scratch_usage);
            const VkImage temp_vk_image = runtime->AcquireMsaaScratchImage(image_ci);

            const VkImageAspectFlags temp_aspect_mask = aspect_mask;
            const VkAccessFlags attachment_access =
                msaa_download_is_depth ? (VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                          VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)
                                       : (VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                          VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
            const VkPipelineStageFlags attachment_stage =
                msaa_download_is_depth ? (VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                          VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT)
                                       : VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;

            scheduler->RequestOutsideRenderPassOperationContext();
            scheduler->Record([temp_vk_image, temp_aspect_mask, attachment_access,
                               attachment_stage](vk::CommandBuffer cmdbuf) {
                const VkImageMemoryBarrier init_barrier{
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = 0,
                    .dstAccessMask = attachment_access,
                    .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                    .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = temp_vk_image,
                    .subresourceRange{
                        .aspectMask = temp_aspect_mask,
                        .baseMipLevel = 0,
                        .levelCount = VK_REMAINING_MIP_LEVELS,
                        .baseArrayLayer = 0,
                        .layerCount = VK_REMAINING_ARRAY_LAYERS,
                    },
                };
                cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, attachment_stage, 0,
                                       init_barrier);
            });

            boost::container::small_vector<VideoCommon::ImageCopy, 16> image_copies;
            image_copies.reserve(copies.size());
            for (const auto& copy : copies) {
                VideoCommon::ImageCopy image_copy;
                image_copy.src_offset = copy.image_offset;
                image_copy.dst_offset = copy.image_offset;
                image_copy.src_subresource = copy.image_subresource;
                image_copy.dst_subresource = copy.image_subresource;
                image_copy.extent = copy.image_extent;
                image_copies.push_back(image_copy);
            }

            if (msaa_download_is_depth) {
                runtime->blit_image_helper.CopyMSAADepth(
                    runtime->render_pass_cache, temp_vk_image, info.format, Handle(), info.format,
                    info.num_samples, {image_copies.data(), image_copies.size()},
                    msaa_download_copies_stencil, true);
            } else {
                runtime->blit_image_helper.CopyMSAA(runtime->render_pass_cache, temp_vk_image,
                                                    info.format, Handle(), info.format,
                                                    info.num_samples,
                                                    {image_copies.data(), image_copies.size()},
                                                    true);
            }

            boost::container::small_vector<VkBuffer, 8> buffers_vector{};
            boost::container::small_vector<boost::container::small_vector<VkBufferImageCopy, 16>, 8>
                vk_copies;
            for (size_t index = 0; index < buffers_span.size(); index++) {
                buffers_vector.emplace_back(buffers_span[index]);
                vk_copies.emplace_back(
                    TransformBufferImageCopies(copies, offsets_span[index], aspect_mask));
            }

            scheduler->RequestOutsideRenderPassOperationContext();
            scheduler->Record([buffers = std::move(buffers_vector), image = temp_vk_image,
                               aspect_mask_ = aspect_mask, vk_copies](vk::CommandBuffer cmdbuf) {
                const VkImageMemoryBarrier read_barrier{
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                    .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = image,
                    .subresourceRange{
                        .aspectMask = aspect_mask_,
                        .baseMipLevel = 0,
                        .levelCount = VK_REMAINING_MIP_LEVELS,
                        .baseArrayLayer = 0,
                        .layerCount = VK_REMAINING_ARRAY_LAYERS,
                    },
                };
                cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       0, read_barrier);

                for (size_t index = 0; index < buffers.size(); index++) {
                    cmdbuf.CopyImageToBuffer(image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffers[index],
                                             vk_copies[index]);
                }

                const VkMemoryBarrier memory_write_barrier{
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                };
                const VkImageMemoryBarrier image_write_barrier{
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = 0,
                    .dstAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = image,
                    .subresourceRange{
                        .aspectMask = aspect_mask_,
                        .baseMipLevel = 0,
                        .levelCount = VK_REMAINING_MIP_LEVELS,
                        .baseArrayLayer = 0,
                        .layerCount = VK_REMAINING_ARRAY_LAYERS,
                    },
                };
                cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, vk::PIPELINE_STAGE_GRAPHICS_COMPUTE,
                                       0, memory_write_barrier, nullptr, image_write_barrier);
            });
            runtime->ReleaseMsaaScratchImage(temp_vk_image);
        }
        if (is_rescaled) {
            ScaleUp(true);
        }
        return;
    } else {
        boost::container::small_vector<VkBuffer, 8> buffers_vector{};
        boost::container::small_vector<boost::container::small_vector<VkBufferImageCopy, 16>, 8>
            vk_copies;
        const bool split_depth_stencil =
            stencil_split_offset != 0 &&
            aspect_mask == (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
        for (size_t index = 0; index < buffers_span.size(); index++) {
            buffers_vector.emplace_back(buffers_span[index]);
            if (split_depth_stencil) {
                // Copying both aspects to the same buffer offset makes the regions overlap,
                // which is undefined in Vulkan. Give the stencil its own region instead.
                auto depth_copies = TransformBufferImageCopies(copies, offsets_span[index],
                                                               VK_IMAGE_ASPECT_DEPTH_BIT);
                auto stencil_copies = TransformBufferImageCopies(copies, offsets_span[index],
                                                                 VK_IMAGE_ASPECT_STENCIL_BIT);
                for (size_t i = 0; i < copies.size(); ++i) {
                    stencil_copies[i].bufferOffset =
                        offsets_span[index] + stencil_split_offset + copies[i].buffer_offset / 4;
                }
                for (const auto& copy : stencil_copies) {
                    depth_copies.push_back(copy);
                }
                vk_copies.emplace_back(std::move(depth_copies));
            } else {
                vk_copies.emplace_back(
                    TransformBufferImageCopies(copies, offsets_span[index], aspect_mask));
            }
        }
        scheduler->RequestOutsideRenderPassOperationContext();
        const VkImage src_image = from_scaled ? *scaled_image : *original_image;
        scheduler->Record([buffers = std::move(buffers_vector), image = src_image,
                           aspect_mask_ = aspect_mask, vk_copies](vk::CommandBuffer cmdbuf) {
            RecordImageDownload(cmdbuf, image, aspect_mask_, buffers, vk_copies);
        });
    }

    if (is_rescaled && !from_scaled) {
        ScaleUp(true);
    }
}

bool Image::DownloadApart(const StagingBufferRef& map,
                          std::span<const VideoCommon::BufferImageCopy> copies) {
    // Only readbacks that record nothing but the copy (DownloadMemory's last branch).
    if (True(flags & ImageFlagBits::Rescaled) || info.num_samples != 1 || IsSparseResident() ||
        (stencil_split_offset != 0 &&
         aspect_mask == (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT))) {
        return false;
    }
    const std::array buffers{map.buffer};
    const std::array vk_copies{TransformBufferImageCopies(copies, map.offset, aspect_mask)};
    const VkImage image = *original_image;
    const VkImageAspectFlags aspect = aspect_mask;
    scheduler->RunApart([&](vk::CommandBuffer cmdbuf) {
        RecordImageDownload(cmdbuf, image, aspect, buffers, vk_copies);
    });
    return true;
}

bool Image::CanSplitDepthStencil() const {
    if (info.num_samples != 1) {
        return false;
    }
    if (info.format != PixelFormat::S8_UINT_D24_UNORM &&
        info.format != PixelFormat::D24_UNORM_S8_UINT) {
        return false;
    }
    if (aspect_mask != (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) {
        return false;
    }
    const auto host =
        MaxwellToVK::SurfaceFormat(runtime->device, FormatType::Optimal, false, info.format);
    // Hosts without D24S8 support (e.g. AMD) get D32_SFLOAT_S8_UINT instead
    return host.format == VK_FORMAT_D24_UNORM_S8_UINT ||
           host.format == VK_FORMAT_D32_SFLOAT_S8_UINT;
}

bool Image::IsDepthFloat() const {
    const auto host =
        MaxwellToVK::SurfaceFormat(runtime->device, FormatType::Optimal, false, info.format);
    return host.format == VK_FORMAT_D32_SFLOAT_S8_UINT;
}

void Image::DownloadMemory(const StagingBufferRef& map, std::span<const BufferImageCopy> copies) {
    std::array buffers{
        map.buffer,
    };
    std::array offsets{
        static_cast<size_t>(map.offset),
    };
    DownloadMemory(buffers, offsets, copies);
}

VkImageView Image::StorageImageView(s32 level) noexcept {
    PrepareSparseWrite();
    auto& view = storage_image_views[level];
    if (!view) {
        auto format_info =
            MaxwellToVK::SurfaceFormat(runtime->device, FormatType::Optimal, true, info.format);
        if (WillUseAcceleratedAstcDecode(runtime->device, info)) {
            format_info.format = VK_FORMAT_A8B8G8R8_UNORM_PACK32;
        }
        view = MakeStorageView(runtime->device.GetLogical(), level, *original_image,
                               format_info.format);
    }
    return *view;
}

VkImageView Image::VicStorageImageView() noexcept {
    if (!vic_storage_view) {
        // Store the CPU's encoded bytes without an sRGB transfer function. Sampling
        // through the original sRGB view still performs the guest's requested decode.
        const auto format = MaxwellToVK::SurfaceFormat(runtime->device, FormatType::Optimal, true,
                                                       VicStoragePixelFormat(info.format));
        vic_storage_view = MakeStorageView(runtime->device.GetLogical(), 0, *original_image,
                                           format.format);
    }
    return *vic_storage_view;
}

bool Image::IsRescaled() const noexcept {
    return True(flags & ImageFlagBits::Rescaled);
}

bool Image::ScaleUp(bool ignore) {
    const auto& resolution = runtime->resolution;
    if (!resolution.active) {
        return false;
    }
    if (True(flags & ImageFlagBits::Rescaled)) {
        return false;
    }
    ASSERT(info.type != ImageType::Linear);
    flags |= ImageFlagBits::Rescaled;
    has_scaled = true;
    if (!scaled_image) {
        const bool is_2d = info.type == ImageType::e2D;
        const u32 scaled_width = resolution.ScaleUp(info.size.width);
        const u32 scaled_height = is_2d ? resolution.ScaleUp(info.size.height) : info.size.height;
        auto scaled_info = info;
        scaled_info.size.width = scaled_width;
        scaled_info.size.height = scaled_height;
        scaled_image = MakeImage(runtime->device, runtime->memory_allocator, scaled_info,
                                 runtime->ViewFormats(info.format), std::nullopt,
                                 storage_forced, extra_usage);
        InitializeImageLayout(*scheduler, *scaled_image, ImageAspectMask(info.format));
        ignore = false;
    }
    current_image = &Image::scaled_image;
    if (ignore) {
        return true;
    }
    VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::RescaleUps);
    if (aspect_mask == 0) {
        aspect_mask = ImageAspectMask(info.format);
    }
    if (NeedsScaleHelper()) {
        if (!BlitScaleHelper(true)) {
            current_image = &Image::original_image;
            return false;
        }
    } else {
        BlitScale(*scheduler, *original_image, *scaled_image, info, aspect_mask, resolution);
    }
    return true;
}

bool Image::AddStorageUsage() {
    if (storage_forced || !original_image || sparse) {
        return false;
    }
    storage_forced = true;
    if ((original_image.UsageFlags() & VK_IMAGE_USAGE_STORAGE_BIT) != 0) {
        return false;
    }
    return ReplaceHostImages(VK_IMAGE_USAGE_STORAGE_BIT);
}

bool Image::KeepReadableWhileBound() {
    if (!runtime->device.IsAttachmentFeedbackLoopSupported()) {
        return AddStorageUsage(); // no compression, as before storage usage on demand
    }
    constexpr VkImageUsageFlags usage = VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;
    if ((extra_usage & usage) != 0 || !original_image || sparse) {
        return false;
    }
    extra_usage |= usage;
    if ((original_image.UsageFlags() & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) == 0) {
        return false;
    }
    return ReplaceHostImages(usage);
}

bool Image::HasFeedbackLoopUsage() const noexcept {
    return original_image &&
           (original_image.UsageFlags() & VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT) != 0;
}

bool Image::ReplaceHostImages(VkImageUsageFlags required_usage) {
    const std::span<const VkFormat> view_formats = runtime->ViewFormats(info.format);
    vk::Image storage_original = MakeImage(runtime->device, runtime->memory_allocator, info,
                                           view_formats, std::nullopt, storage_forced,
                                           extra_usage);
    if ((storage_original.UsageFlags() & required_usage) == 0) {
        return false; // e.g. no format of the image can be a storage image
    }
    vk::Image storage_scaled;
    if (scaled_image) {
        const auto& resolution = runtime->resolution;
        auto scaled_info = info;
        scaled_info.size.width = resolution.ScaleUp(info.size.width);
        if (info.type == ImageType::e2D) {
            scaled_info.size.height = resolution.ScaleUp(info.size.height);
        }
        storage_scaled = MakeImage(runtime->device, runtime->memory_allocator, scaled_info,
                                   view_formats, std::nullopt, storage_forced, extra_usage);
        CopyWholeImage(*scheduler, *scaled_image, *storage_scaled, scaled_info);
    }
    CopyWholeImage(*scheduler, *original_image, *storage_original, info);
    if (required_usage == VK_IMAGE_USAGE_STORAGE_BIT) {
        VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::StorageUsageAdded);
    }
    runtime->EraseResolveShadow(*original_image);
    std::vector<vk::ImageView> views;
    for (vk::ImageView& view : storage_image_views) {
        if (view) {
            views.push_back(std::move(view));
        }
    }
    storage_image_views.clear();
    storage_image_views.resize(info.resources.levels);
    if (vic_storage_view) {
        views.push_back(std::move(vic_storage_view));
    }
    runtime->RetireImage(std::move(original_image), std::move(views));
    original_image = std::move(storage_original);
    if (scaled_image) {
        runtime->RetireImage(std::move(scaled_image), {});
        scaled_image = std::move(storage_scaled);
    }
    if (runtime->device.HasDebuggingToolAttached()) {
        original_image.SetObjectNameEXT(VideoCommon::Name(*this).c_str());
    }
    return true;
}

bool Image::ScaleDown(bool ignore) {
    const auto& resolution = runtime->resolution;
    if (!resolution.active) {
        return false;
    }
    if (False(flags & ImageFlagBits::Rescaled)) {
        return false;
    }
    ASSERT(info.type != ImageType::Linear);
    flags &= ~ImageFlagBits::Rescaled;
    current_image = &Image::original_image;
    if (ignore) {
        return true;
    }
    VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::RescaleDowns);
    if (aspect_mask == 0) {
        aspect_mask = ImageAspectMask(info.format);
    }
    if (NeedsScaleHelper()) {
        if (!BlitScaleHelper(false)) {
            current_image = &Image::scaled_image;
            flags |= ImageFlagBits::Rescaled;
            return false;
        }
    } else {
        BlitScale(*scheduler, *scaled_image, *original_image, info, aspect_mask, resolution, false);
    }
    return true;
}

bool Image::BlitScaleHelper(bool scale_up) {
    using namespace VideoCommon;
    static constexpr auto BLIT_OPERATION = Tegra::Engines::Fermi2D::Operation::SrcCopy;
    const bool is_color{aspect_mask == VK_IMAGE_ASPECT_COLOR_BIT};
    const bool is_bilinear{is_color && !IsPixelFormatInteger(info.format)};
    const auto operation = is_bilinear ? Tegra::Engines::Fermi2D::Filter::Bilinear
                                       : Tegra::Engines::Fermi2D::Filter::Point;

    const bool is_2d = info.type == ImageType::e2D;
    const auto& resolution = runtime->resolution;
    const u32 scaled_width = resolution.ScaleUp(info.size.width);
    const u32 scaled_height = is_2d ? resolution.ScaleUp(info.size.height) : info.size.height;
    std::unique_ptr<ImageView>& blit_view = scale_up ? scale_view : normal_view;
    std::optional<Framebuffer>& blit_framebuffer = scale_up ? scale_framebuffer : normal_framebuffer;
    if (!blit_view) {
        const auto view_info = ImageViewInfo(ImageViewType::e2D, info.format);
        blit_view = std::make_unique<ImageView>(*runtime, view_info, NULL_IMAGE_ID, *this);
    }

    const auto [samples_x, samples_y] = VideoCommon::SamplesLog2(info.num_samples);
    const u32 src_width = (scale_up ? info.size.width : scaled_width) >> samples_x;
    const u32 src_height = (scale_up ? info.size.height : scaled_height) >> samples_y;
    const u32 dst_width = (scale_up ? scaled_width : info.size.width) >> samples_x;
    const u32 dst_height = (scale_up ? scaled_height : info.size.height) >> samples_y;
    const Region2D src_region{
        .start = {0, 0},
        .end = {s32(src_width), s32(src_height)},
    };
    const Region2D dst_region{
        .start = {0, 0},
        .end = {s32(dst_width), s32(dst_height)},
    };
    const VkExtent2D extent{
        .width = (std::max)(scaled_width, info.size.width) >> samples_x,
        .height = (std::max)(scaled_height, info.size.height) >> samples_y,
    };

    auto* view_ptr = blit_view.get();
    if (aspect_mask == VK_IMAGE_ASPECT_COLOR_BIT) {
        if (!blit_framebuffer)
            blit_framebuffer.emplace(*runtime, view_ptr, nullptr, extent, scale_up);
        if (info.num_samples > 1) {
            runtime->blit_image_helper.BlitColorMSAA(&*blit_framebuffer, *blit_view,
                dst_region, src_region);
        } else {
            runtime->blit_image_helper.BlitColor(&*blit_framebuffer, *blit_view,
                dst_region, src_region, operation, BLIT_OPERATION);
        }
    } else if ((aspect_mask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0) {
        if (!blit_framebuffer)
            blit_framebuffer.emplace(*runtime, nullptr, view_ptr, extent, scale_up);
        const bool has_stencil = (aspect_mask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
        const bool can_blit_stencil =
            has_stencil && runtime->device.IsExtShaderStencilExportSupported();
        if (info.num_samples > 1) {
            runtime->blit_image_helper.BlitDepthStencilMSAA(&*blit_framebuffer, *blit_view,
                dst_region, src_region);
        } else if (can_blit_stencil) {
            runtime->blit_image_helper.BlitDepthStencil(&*blit_framebuffer, *blit_view,
                dst_region, src_region, operation, BLIT_OPERATION);
        } else {
            runtime->blit_image_helper.BlitDepth(&*blit_framebuffer, *blit_view, dst_region,
                                                 src_region);
        }
    } else {
        // TODO: Use helper blits where applicable
        flags &= ~ImageFlagBits::Rescaled;
        LOG_ERROR(Render_Vulkan, "Device does not support scaling format {}", info.format);
        return false;
    }
    return true;
}

bool Image::NeedsScaleHelper() const {
    const auto& device = runtime->device;
    if (info.num_samples > 1) {
        return true;
    }
    static constexpr auto OPTIMAL_FORMAT = FormatType::Optimal;
    const auto vk_format =
        MaxwellToVK::SurfaceFormat(device, OPTIMAL_FORMAT, false, info.format).format;
    const auto blit_usage = VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
    const bool needs_blit_helper = !device.IsFormatSupported(vk_format, blit_usage, OPTIMAL_FORMAT);
    return needs_blit_helper;
}

ImageView::ImageView(TextureCacheRuntime& runtime, const VideoCommon::ImageViewInfo& info,
                     ImageId image_id_, Image& image)
    : VideoCommon::ImageViewBase{info, image.info, image_id_, image.gpu_addr},
      device{&runtime.device}, image_handle{image.Handle()},
      samples(ConvertSampleCount(image.info.num_samples)) {
    using Shader::TextureType;

    if (image.IsSparseResident() && image.info.type == VideoCommon::ImageType::e3D &&
        info.type != VideoCommon::ImageViewType::e3D) {
        // Sparse images can't be 2D-array compatible, so 2D views of a 3D one are invalid.
        LOG_WARNING(Render_Vulkan, "2D view of a sparse resident 3D image at {:#x}",
                    image.gpu_addr);
    }

    const VkImageAspectFlags aspect_mask = ImageViewAspectMask(info);
    sampled_aspect_mask = aspect_mask;
    std::array<SwizzleSource, 4> swizzle{
        SwizzleSource::R,
        SwizzleSource::G,
        SwizzleSource::B,
        SwizzleSource::A,
    };
    if (!info.IsRenderTarget()) {
        swizzle = info.Swizzle();
        TryTransformSwizzleIfNeeded(format, swizzle,
                        device->MustEmulateBGR565(),
                        !device->IsExt4444FormatsSupported());
        if ((aspect_mask & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0) {
            std::ranges::transform(swizzle, swizzle.begin(), ConvertGreenRed);
            SanitizeDepthStencilSwizzle(swizzle, device->SupportsDepthStencilSwizzleOne());
        }
    }
    auto format_info = MaxwellToVK::SurfaceFormat(*device, FormatType::Optimal, true, format);
    if (image.bcn) {
        // Sample the cache's block-compressed copy; entries record how their channels map back
        // to RGBA (R001 and RG01 are BC4's and BC5's own mapping).
        format_info.format = BcnVkFormat(image.bcn->format,
                                         VideoCore::Surface::IsPixelFormatSRGB(format));
        const VideoCommon::BcnSwizzle mapping = image.bcn->swizzle;
        for (SwizzleSource& source : swizzle) {
            if (mapping == VideoCommon::BcnSwizzle::RRR1 &&
                (source == SwizzleSource::G || source == SwizzleSource::B)) {
                source = SwizzleSource::R;
            } else if (mapping == VideoCommon::BcnSwizzle::RG11 && source == SwizzleSource::B) {
                source = SwizzleSource::OneFloat;
            } else if (mapping == VideoCommon::BcnSwizzle::RGB1 && source == SwizzleSource::A) {
                source = SwizzleSource::OneFloat;
            }
        }
    }
    if (device->ApiVersion() >= VK_API_VERSION_1_3) {
        const VkFormatProperties3 properties3 =
            device->GetPhysical().GetFormatProperties3(format_info.format);
        supports_depth_comparison =
            (properties3.optimalTilingFeatures &
             VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT) != 0;
        supports_minmax_filter = (properties3.optimalTilingFeatures &
                                  VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_MINMAX_BIT) != 0;
    } else {
        supports_depth_comparison = true;
        supports_minmax_filter =
            (device->GetPhysical().GetFormatProperties(format_info.format).optimalTilingFeatures &
             VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT) != 0;
    }
    requires_border_color_format = NeedsExplicitBorderColorFormat(format_info.format);
    swizzle_mapping = VkComponentMapping{
        .r = ComponentSwizzle(swizzle[0]),
        .g = ComponentSwizzle(swizzle[1]),
        .b = ComponentSwizzle(swizzle[2]),
        .a = ComponentSwizzle(swizzle[3]),
    };
    has_identity_swizzle = swizzle[0] == SwizzleSource::R && swizzle[1] == SwizzleSource::G &&
                           swizzle[2] == SwizzleSource::B && swizzle[3] == SwizzleSource::A;
    // Attachments of feedback loops need the usage on their views too.
    const VkImageUsageFlags requested_view_usage =
        ImageUsageFlags(format_info, format) | VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;
    const VkImageUsageFlags image_usage = image.UsageFlags();
    const VkImageUsageFlags clamped_view_usage = requested_view_usage & image_usage;
    const VkImageViewUsageCreateInfo image_view_usage{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
        .pNext = nullptr,
        .usage = clamped_view_usage,
    };
    const VkImageViewASTCDecodeModeEXT astc_decode_mode{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_ASTC_DECODE_MODE_EXT,
        .pNext = &image_view_usage,
        .decodeMode = VK_FORMAT_R8G8B8A8_UNORM,
    };
    const void* view_next = &image_view_usage;
    if (device->IsExtAstcDecodeModeSupported() && IsLdrAstcFormat(format_info.format)) {
        view_next = &astc_decode_mode;
    }
    const VkImageViewCreateInfo create_info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .pNext = view_next,
        .flags = 0,
        .image = image.Handle(),
        .viewType = VkImageViewType{},
        .format = format_info.format,
        .components = swizzle_mapping,
        .subresourceRange = MakeSubresourceRange(aspect_mask, info.range),
    };
    const auto create = [&](TextureType tex_type, std::optional<u32> num_layers) {
        VkImageViewCreateInfo ci{create_info};
        ci.viewType = ImageViewType(tex_type);
        if (num_layers) {
            ci.subresourceRange.layerCount = *num_layers;
        }
        vk::ImageView handle = device->GetLogical().CreateImageView(ci);
        if (device->HasDebuggingToolAttached()) {
            handle.SetObjectNameEXT(VideoCommon::Name(*this, gpu_addr).c_str());
        }
        image_views[static_cast<size_t>(tex_type)] = std::move(handle);
    };
    switch (info.type) {
    case VideoCommon::ImageViewType::e1D:
    case VideoCommon::ImageViewType::e1DArray:
        create(TextureType::Color1D, 1);
        create(TextureType::ColorArray1D, std::nullopt);
        render_target = Handle(TextureType::ColorArray1D);
        break;
    case VideoCommon::ImageViewType::e2D:
    case VideoCommon::ImageViewType::e2DArray:
    case VideoCommon::ImageViewType::Rect:
        create(TextureType::Color2D, 1);
        create(TextureType::ColorArray2D, std::nullopt);
        render_target = Handle(Shader::TextureType::ColorArray2D);
        break;
    case VideoCommon::ImageViewType::e3D:
        create(TextureType::Color3D, std::nullopt);
        render_target = Handle(Shader::TextureType::Color3D);
        break;
    case VideoCommon::ImageViewType::Cube:
    case VideoCommon::ImageViewType::CubeArray:
        create(TextureType::ColorCube, 6);
        create(TextureType::ColorArrayCube, std::nullopt);
        break;
    case VideoCommon::ImageViewType::Buffer:
        ASSERT(false);
        break;
    }
}

ImageView::ImageView(TextureCacheRuntime& runtime, const VideoCommon::ImageViewInfo& info, ImageId image_id_, Image& image, const SlotVector<Image>& slot_imgs)
    : ImageView{runtime, info, image_id_, image}
{
    slot_images = &slot_imgs;
}

ImageView::ImageView(TextureCacheRuntime& runtime, const VideoCommon::ImageInfo& info,
                     const VideoCommon::ImageViewInfo& view_info, GPUVAddr gpu_addr_)
    : VideoCommon::ImageViewBase{info, view_info, gpu_addr_},
      buffer_size{VideoCommon::CalculateGuestSizeInBytes(info)} {}

ImageView::ImageView(TextureCacheRuntime& runtime, const VideoCommon::NullImageViewParams& params)
    : VideoCommon::ImageViewBase{params}, device{&runtime.device} {
    if (device->HasNullDescriptor()) {
        return;
    }

    // Handle fallback for devices without nullDescriptor
    ImageInfo info{};
    info.format = PixelFormat::A8B8G8R8_UNORM;

    null_image = MakeImage(*device, runtime.memory_allocator, info, {});
    image_handle = *null_image;
    for (u32 i = 0; i < Shader::NUM_TEXTURE_TYPES; i++) {
        image_views[i] = MakeView(VK_FORMAT_A8B8G8R8_UNORM_PACK32, VK_IMAGE_ASPECT_COLOR_BIT);
    }
}

ImageView::~ImageView() = default;

VkImageView ImageView::DepthView() {
    if (!image_handle) {
        return VK_NULL_HANDLE;
    }
    if (depth_view) {
        return *depth_view;
    }
    const auto& info = MaxwellToVK::SurfaceFormat(*device, FormatType::Optimal, true, format);
    depth_view = MakeView(info.format, VK_IMAGE_ASPECT_DEPTH_BIT);
    return *depth_view;
}

VkImageView ImageView::StencilView() {
    if (!image_handle) {
        return VK_NULL_HANDLE;
    }
    if (stencil_view) {
        return *stencil_view;
    }
    const auto& info = MaxwellToVK::SurfaceFormat(*device, FormatType::Optimal, true, format);
    stencil_view = MakeView(info.format, VK_IMAGE_ASPECT_STENCIL_BIT);
    return *stencil_view;
}

VkImageView ImageView::ColorView() {
    if (!image_handle) {
        return VK_NULL_HANDLE;
    }
    if (color_view) {
        return *color_view;
    }
    color_view = MakeView(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT);
    return *color_view;
}

VkImageView ImageView::StorageView(Shader::TextureType texture_type,
                                   Shader::ImageFormat image_format) {
    if (image_handle) {
        if (image_format == Shader::ImageFormat::Typeless) {
            if (!typeless_storage_view) {
                auto info = MaxwellToVK::SurfaceFormat(*device, FormatType::Optimal, true, format);
                typeless_storage_view = MakeView(info.format, VK_IMAGE_ASPECT_COLOR_BIT, texture_type);
            }
            return *typeless_storage_view;
        }
        const bool is_signed = image_format == Shader::ImageFormat::R8_SINT
            || image_format == Shader::ImageFormat::R16_SINT;
        if (!storage_views)
            storage_views.emplace();
        auto& views{is_signed ? storage_views->signeds : storage_views->unsigneds};
        auto& view{views[size_t(texture_type)]};
        if (!view)
            view = MakeView(Format(image_format), VK_IMAGE_ASPECT_COLOR_BIT, texture_type);
        return *view;
    }
    return VK_NULL_HANDLE;
}

bool ImageView::IsRescaled() const noexcept {
    return (*slot_images)[image_id].IsRescaled();
}

vk::ImageView ImageView::MakeView(VkFormat vk_format, VkImageAspectFlags aspect_mask,
                                  std::optional<Shader::TextureType> texture_type) {
    VkImageViewType view_type = ImageViewType(type);
    VkImageSubresourceRange subresource_range = MakeSubresourceRange(aspect_mask, range);
    if (texture_type) {
        view_type = ImageViewType(*texture_type);
        switch (view_type) {
        case VK_IMAGE_VIEW_TYPE_1D_ARRAY:
        case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
        case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY:
            break;
        default:
            subresource_range.layerCount = 1;
            break;
        }
    }
    return device->GetLogical().CreateImageView({
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .image = image_handle,
        .viewType = view_type,
        .format = vk_format,
        .components{
            .r = VK_COMPONENT_SWIZZLE_IDENTITY,
            .g = VK_COMPONENT_SWIZZLE_IDENTITY,
            .b = VK_COMPONENT_SWIZZLE_IDENTITY,
            .a = VK_COMPONENT_SWIZZLE_IDENTITY,
        },
        .subresourceRange = subresource_range,
    });
}

CustomBorderColorBudget::~CustomBorderColorBudget() {
    Release();
}

CustomBorderColorBudget::CustomBorderColorBudget(CustomBorderColorBudget&& rhs) noexcept
    : device_ptr{std::exchange(rhs.device_ptr, nullptr)}, held{std::exchange(rhs.held, 0)} {}

CustomBorderColorBudget& CustomBorderColorBudget::operator=(
    CustomBorderColorBudget&& rhs) noexcept {
    if (this != &rhs) {
        Release();
        device_ptr = std::exchange(rhs.device_ptr, nullptr);
        held = std::exchange(rhs.held, 0);
    }
    return *this;
}

bool CustomBorderColorBudget::TryAcquire(const Device& device, size_t count) {
    if (!device.TryReserveCustomBorderColorSamplers(count)) {
        return false;
    }
    device_ptr = &device;
    held += count;
    return true;
}

void CustomBorderColorBudget::Release() noexcept {
    if (device_ptr != nullptr) {
        device_ptr->ReleaseCustomBorderColorSamplers(held);
    }
    device_ptr = nullptr;
    held = 0;
}

Sampler::Sampler(TextureCacheRuntime& runtime, const Tegra::Texture::TSCEntry& tsc) {
    const auto& device = runtime.device;
    device_ptr = &device;
    border_color = tsc.BorderColor();
    srgb_border_color = tsc.SrgbBorderColor();

    const f32 max_anisotropy = std::clamp(tsc.MaxAnisotropy(), 1.0f, 16.0f);
    default_anisotropy = static_cast<f32>(1U << tsc.max_anisotropy);

    const VkFilter mag_filter{MaxwellToVK::Sampler::Filter(tsc.mag_filter)};
    const VkFilter min_filter{MaxwellToVK::Sampler::Filter(tsc.min_filter)};
    const VkSamplerMipmapMode mipmap_mode{MaxwellToVK::Sampler::MipmapMode(tsc.mipmap_filter)};

    const VkSamplerAddressMode wrap_u{
        MaxwellToVK::Sampler::WrapMode(device, tsc.wrap_u, tsc.mag_filter)};
    const VkSamplerAddressMode wrap_v{
        MaxwellToVK::Sampler::WrapMode(device, tsc.wrap_v, tsc.mag_filter)};
    const VkSamplerAddressMode wrap_p{
        MaxwellToVK::Sampler::WrapMode(device, tsc.wrap_p, tsc.mag_filter)};
    // Surface model: reading part of a larger image clamps coordinates at its logical edges,
    // which is this addressing and no other.
    clamps_to_edge = wrap_u == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE &&
                     wrap_v == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    const bool samples_border = wrap_u == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
                                wrap_v == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
                                wrap_p == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;

    reduction_mode = MaxwellToVK::SamplerReduction(tsc.reduction_filter);

    has_added_anisotropy = max_anisotropy > default_anisotropy;
    has_linear_filtering = mag_filter == VK_FILTER_LINEAR || min_filter == VK_FILTER_LINEAR ||
                           mipmap_mode == VK_SAMPLER_MIPMAP_MODE_LINEAR;
    has_depth_comparison = tsc.depth_compare_enabled != 0;
    has_minmax_reduction = reduction_mode != VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE_EXT;
    has_srgb_border_color = tsc.srgb_conversion != 0 && srgb_border_color != border_color;
    if (has_minmax_reduction && !device.IsExtSamplerFilterMinmaxSupported()) {
        LOG_WARNING(Render_Vulkan, "VK_EXT_sampler_filter_minmax is required");
        has_minmax_reduction = false;
    }
    has_custom_border_colors = samples_border && device.IsCustomBorderColorUsable();
    needs_swizzle_mapping = has_custom_border_colors && device.NeedsBorderColorSwizzleMapping();

    if (has_custom_border_colors && GPU::Logging::IsActive()) {
        GPU::Logging::GPULogger::GetInstance().LogExtensionUsage(
            "VK_EXT_custom_border_color", "Sampler::Sampler");
    }
    if (device.IsExtBorderColorSwizzleSupported() && GPU::Logging::IsActive()) {
        GPU::Logging::GPULogger::GetInstance().LogExtensionUsage(
            "VK_EXT_border_color_swizzle", "Sampler::Sampler");
    }

    f32 min_lod = 0.0f;
    f32 max_lod = 0.25f;
    if (tsc.mipmap_filter != TextureMipmapFilter::None) {
        min_lod = tsc.MinLod();
        max_lod = tsc.MaxLod();
    }
    base_ci = VkSamplerCreateInfo{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .magFilter = mag_filter,
        .minFilter = min_filter,
        .mipmapMode = mipmap_mode,
        .addressModeU = wrap_u,
        .addressModeV = wrap_v,
        .addressModeW = wrap_p,
        .mipLodBias = tsc.LodBias(),
        .anisotropyEnable = static_cast<VkBool32>(max_anisotropy > 1.0f),
        .maxAnisotropy = max_anisotropy,
        .compareEnable = static_cast<VkBool32>(tsc.depth_compare_enabled),
        .compareOp = MaxwellToVK::Sampler::DepthCompareFunction(tsc.depth_compare_func),
        .minLod = min_lod,
        .maxLod = max_lod,
        .borderColor = VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
        .unnormalizedCoordinates = VK_FALSE,
    };
    variants.reserve(1);
    Emplace(VariantKey{});
}

Sampler::ViewTraits Sampler::TraitsOf(const Device& device,
                                      const ImageView& image_view) noexcept {
    ViewTraits traits{};
    traits.supports_anisotropy = image_view.SupportsAnisotropy();
    traits.is_integer = IsPixelFormatInteger(image_view.format);
    traits.supports_minmax = image_view.SupportsMinmaxFilter();
    traits.requires_border_format = image_view.RequiresBorderColorFormat();
    traits.is_srgb = IsPixelFormatSRGB(image_view.format);
    if (device.NeedsBorderColorSwizzleMapping() && !image_view.HasIdentitySwizzle()) {
        const VkComponentMapping& mapping = image_view.Swizzle();
        traits.swizzle = {mapping.r, mapping.g, mapping.b, mapping.a};
    }
    return traits;
}

Sampler::VariantKey Sampler::MakeKey(const ViewTraits& traits) const noexcept {
    VariantKey key{};
    key.reduce_anisotropy = has_added_anisotropy && !traits.supports_anisotropy;
    key.force_nearest = has_linear_filtering && traits.is_integer;
    key.drop_reduction = has_minmax_reduction && !traits.supports_minmax;
    key.drop_custom_border = has_custom_border_colors && traits.requires_border_format;
    key.srgb_border = has_srgb_border_color && traits.is_srgb;
    if (needs_swizzle_mapping && !key.drop_custom_border) {
        key.swizzle = traits.swizzle;
    }
    return key;
}

VkSampler Sampler::Find(const VariantKey& key) const noexcept {
    const auto it = std::ranges::find(variants, key, &Variant::key);
    if (it == variants.end()) {
        return VK_NULL_HANDLE;
    }
    return *it->sampler;
}

VkSampler Sampler::Emplace(VariantKey key) {
    bool custom_border = has_custom_border_colors && !key.drop_custom_border;
    if (custom_border && !custom_border_color_budget.TryAcquire(*device_ptr, 1)) {
        static bool warned_budget = false;
        if (!warned_budget) {
            warned_budget = true;
        }
        custom_border = false;
        key.drop_custom_border = true;
        key.swizzle = {};
        if (const VkSampler existing = Find(key); existing != VK_NULL_HANDLE) {
            return existing;
        }
    }

    std::array<float, 4> color = border_color;
    if (key.srgb_border) {
        color = srgb_border_color;
    }
    const VkSamplerCustomBorderColorCreateInfoEXT border_ci{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT,
        .pNext = nullptr,
        .customBorderColor = std::bit_cast<VkClearColorValue>(color),
        .format = VK_FORMAT_UNDEFINED,
    };
    const VkSamplerBorderColorComponentMappingCreateInfoEXT mapping_ci{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_BORDER_COLOR_COMPONENT_MAPPING_CREATE_INFO_EXT,
        .pNext = &border_ci,
        .components{key.swizzle[0], key.swizzle[1], key.swizzle[2], key.swizzle[3]},
        .srgb = VK_FALSE,
    };
    const void* chain = nullptr;
    if (custom_border) {
        chain = &border_ci;
        if (key.HasSwizzle()) {
            chain = &mapping_ci;
        }
    }
    const VkSamplerReductionModeCreateInfoEXT reduction_ci{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO_EXT,
        .pNext = chain,
        .reductionMode = reduction_mode,
    };
    if (has_minmax_reduction && !key.drop_reduction) {
        chain = &reduction_ci;
    }

    VkSamplerCreateInfo create_info = base_ci;
    create_info.pNext = chain;
    if (key.force_nearest) {
        create_info.magFilter = VK_FILTER_NEAREST;
        create_info.minFilter = VK_FILTER_NEAREST;
        create_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        create_info.anisotropyEnable = VK_FALSE;
        create_info.maxAnisotropy = 1.0f;
    } else if (key.reduce_anisotropy) {
        create_info.anisotropyEnable = static_cast<VkBool32>(default_anisotropy > 1.0f);
        create_info.maxAnisotropy = default_anisotropy;
    }
    if (!custom_border) {
        create_info.borderColor = ConvertBorderColor(color);
    }
    variants.push_back(Variant{
        .key = key,
        .sampler = device_ptr->GetLogical().CreateSampler(create_info),
    });
    return *variants.back().sampler;
}

namespace {
/// EDEN_BINDLESS_COST: the sampler variant keys in use (a GPU table needs one sampler slot per
/// sampler header and key).
struct SamplerVariantDiag {
    std::mutex mutex;
    std::unordered_set<u64> keys;
    u64 calls = 0;
};
SamplerVariantDiag& GetSamplerVariantDiag() {
    static SamplerVariantDiag diag;
    return diag;
}
bool SamplerVariantDiagEnabled() {
    static const bool enabled = std::getenv("EDEN_BINDLESS_COST") != nullptr;
    return enabled;
}
} // Anonymous namespace

std::pair<size_t, u64> TakeSamplerVariantDiag() {
    SamplerVariantDiag& diag = GetSamplerVariantDiag();
    std::scoped_lock lock{diag.mutex};
    const std::pair<size_t, u64> result{diag.keys.size(), diag.calls};
    diag.keys.clear();
    diag.calls = 0;
    return result;
}

u32 TextureCacheRuntime::TableAssignView(VideoCommon::ImageViewId id, ImageView& view,
                                         ImageView& null_view) {
    if (table_view_slots.size() <= id.index) {
        table_view_slots.resize(id.index + 1, GpuTextureTable::NO_SLOT);
    }
    u32& slot = table_view_slots[id.index];
    if (slot == GpuTextureTable::NO_SLOT) {
        slot = gpu_table->AllocateImageSlot();
        if (slot == GpuTextureTable::NO_SLOT) {
            ++table_no_slot;
            return slot;
        }
    }
    // Written once per kind in use; a kind that appears later is written by TableAddKind.
    for (const u32 kind : gpu_table->UsedKinds()) {
        if (!gpu_table->IsImageWritten(slot, kind)) {
            TableWriteView(slot, kind, view, null_view);
        }
    }
    return slot;
}

void TextureCacheRuntime::TableWriteView(u32 slot, u32 kind, ImageView& view,
                                         ImageView& null_view) {
    // As the draw path writes it: the view of the kind's type, else the null view's. Where the
    // device has null descriptors the null view has no handles, and VK_NULL_HANDLE is written.
    const Shader::TextureType type = GpuTextureTable::KindType(kind);
    VkImageView handle = view.Handle(type);
    if (handle == VK_NULL_HANDLE) {
        handle = null_view.Handle(type);
    }
    gpu_table->WriteImage(slot, kind, handle);
}

void TextureCacheRuntime::TableAddKind(u32 kind, const TableViewLookup& views) {
    if (!gpu_table->AddUsedKind(kind)) {
        return;
    }
    ImageView& null_view = views(VideoCommon::NULL_IMAGE_VIEW_ID);
    for (u32 index = 0; index < table_view_slots.size(); ++index) {
        const u32 slot = table_view_slots[index];
        if (slot == GpuTextureTable::NO_SLOT) {
            continue;
        }
        TableWriteView(slot, kind, views(VideoCommon::ImageViewId{index}), null_view);
        ++table_backfill_writes;
    }
}

void TextureCacheRuntime::TableReleaseView(VideoCommon::ImageViewId id) {
    if (id.index >= table_view_slots.size()) {
        return;
    }
    u32& slot = table_view_slots[id.index];
    if (slot != GpuTextureTable::NO_SLOT) {
        // Work recorded so far may use it.
        gpu_table->FreeImageSlot(slot, scheduler.CurrentTick());
        slot = GpuTextureTable::NO_SLOT;
    }
}

u32 TextureCacheRuntime::TableSamplerClass(const ImageView& view,
                                           const TableSamplerLookup& samplers) {
    const Sampler::ViewTraits traits = Sampler::TraitsOf(device, view);
    const auto class_it = std::ranges::find(table_sampler_classes, traits);
    if (class_it != table_sampler_classes.end()) {
        return static_cast<u32>(class_it - table_sampler_classes.begin());
    }
    if (table_sampler_classes.size() == GpuTextureTable::NUM_SAMPLER_CLASSES) {
        ++table_no_slot;
        return GpuTextureTable::NO_SLOT;
    }
    // A new class: written for every live sampler before any draw can read it.
    const u32 new_class = static_cast<u32>(table_sampler_classes.size());
    table_sampler_classes.push_back(traits);
    LOG_INFO(Render_Vulkan,
             "GPU texture table: sampler class {}: anisotropy {}, integer {}, minmax {}, "
             "border format {}, sRGB {}, swizzle {}",
             new_class, traits.supports_anisotropy, traits.is_integer, traits.supports_minmax,
             traits.requires_border_format, traits.is_srgb,
             traits.swizzle != std::array<VkComponentSwizzle, 4>{});
    for (const auto& [index, base] : table_sampler_bases) {
        gpu_table->WriteSampler(base + new_class,
                                samplers(VideoCommon::SamplerId{index}).HandleFor(traits));
        ++table_backfill_writes;
    }
    return new_class;
}

u32 TextureCacheRuntime::TableSamplerBase(VideoCommon::SamplerId id, Sampler& sampler) {
    auto [it, inserted] = table_sampler_bases.try_emplace(id.index, GpuTextureTable::NO_SLOT);
    if (inserted) {
        it->second = gpu_table->AllocateSamplerSlots();
        if (it->second == GpuTextureTable::NO_SLOT) {
            table_sampler_bases.erase(it);
            ++table_no_slot;
            return GpuTextureTable::NO_SLOT;
        }
        // Written once, for every class known so far.
        for (u32 c = 0; c < table_sampler_classes.size(); ++c) {
            gpu_table->WriteSampler(it->second + c, sampler.HandleFor(table_sampler_classes[c]));
        }
    }
    return it->second;
}

u32 TextureCacheRuntime::TableSamplerSlot(VideoCommon::SamplerId id, Sampler& sampler,
                                          const ImageView& view,
                                          const TableSamplerLookup& samplers) {
    const u32 sampler_class = TableSamplerClass(view, samplers);
    if (sampler_class == GpuTextureTable::NO_SLOT) {
        return GpuTextureTable::NO_SLOT;
    }
    const u32 base = TableSamplerBase(id, sampler);
    return base == GpuTextureTable::NO_SLOT ? base : base + sampler_class;
}

u32 TextureCacheRuntime::TableTextureEntry(VideoCommon::ImageViewId id, ImageView& view,
                                           ImageView& null_view, bool rescaled,
                                           const TableSamplerLookup& samplers) {
    using namespace Shader::Backend::SPIRV;
    u32 slot = TableAssignView(id, view, null_view);
    u32 sampler_class = TableSamplerClass(view, samplers);
    if (slot == GpuTextureTable::NO_SLOT || sampler_class == GpuTextureTable::NO_SLOT) {
        // Out of slots or classes: the null view's (counted in table_no_slot).
        slot = TableAssignView(VideoCommon::NULL_IMAGE_VIEW_ID, null_view, null_view);
        sampler_class = 0;
        rescaled = false;
    } else if (view.logical_size != 0) {
        // The top-left part of a larger image (surface model): its size, as the shader compares it
        // with the image's (scaled when the image is).
        u32 width = view.logical_size & 0xffff;
        u32 height = view.logical_size >> 16;
        if (rescaled) {
            width = resolution.ScaleUp(width);
            // A 3D image is scaled in width only (Image::ScaleUp).
            if (view.type != VideoCommon::ImageViewType::e3D) {
                height = resolution.ScaleUp(height);
            }
        }
        gpu_table->SetSlotLogicalSize(slot, width | (height << 16));
    }
    return (slot & TEXTURE_TABLE_ENTRY_SLOT_MASK) |
           (sampler_class << TEXTURE_TABLE_ENTRY_CLASS_SHIFT) |
           (rescaled ? TEXTURE_TABLE_ENTRY_RESCALED : 0U);
}

bool TextureCacheRuntime::TableSnapshot(size_t channel, u32 index, ImageView& view, Image& image,
                                        std::span<const u32> kinds, u64 render_targets_serial) {
    std::array<VkImageView, GpuTextureTable::NUM_KINDS> handles{};
    for (const u32 kind : kinds) {
        const AttachmentSample sample{
            .descriptor = nullptr,
            .image_id = view.image_id,
            .range = view.range,
            .swizzle = view.Swizzle(),
            .aspect = view.SampledAspectMask(),
            .type = GpuTextureTable::KindType(kind),
        };
        handles[kind] = SnapshotAttachment(image, sample, render_targets_serial);
        if (handles[kind] == VK_NULL_HANDLE) {
            return false;
        }
    }
    const u32 slot = gpu_table->AllocateImageSlot();
    if (slot == GpuTextureTable::NO_SLOT) {
        return false;
    }
    for (const u32 kind : kinds) {
        gpu_table->WriteImage(slot, kind, handles[kind]);
    }
    // Only this draw reads it.
    gpu_table->FreeImageSlot(slot, scheduler.CurrentTick());
    const u32 entry = gpu_table->TextureEntry(channel, index);
    gpu_table->SetTextureEntry(channel, index,
                               (entry & ~0xffffU) | GpuTextureTable::EntrySlot(slot));
    return true;
}

bool TextureCacheRuntime::TableFeedbackLayout(size_t channel, u32 index, ImageView& view,
                                              std::span<const u32> kinds) {
    u32 slot = gpu_table->AllocateImageSlot();
    // Temporary slots (these, for one draw each) come back once the GPU is past their draws:
    // reclaim those first, then wait for the GPU, before leaving the entry in its other layout.
    if (slot == GpuTextureTable::NO_SLOT) {
        CollectTable(false);
        slot = gpu_table->AllocateImageSlot();
    }
    if (slot == GpuTextureTable::NO_SLOT) {
        CollectTable(true);
        slot = gpu_table->AllocateImageSlot();
    }
    if (slot == GpuTextureTable::NO_SLOT) {
        LOG_WARNING(Render_Vulkan, "GPU texture table: no slot for a feedback loop read, the draw "
                                   "reads the image in its other layout");
        return false;
    }
    for (const u32 kind : kinds) {
        gpu_table->WriteImage(slot, kind, view.Handle(GpuTextureTable::KindType(kind)),
                              VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT);
    }
    // Only this draw reads it.
    gpu_table->FreeImageSlot(slot, scheduler.CurrentTick());
    const u32 entry = gpu_table->TextureEntry(channel, index);
    gpu_table->SetTextureEntry(channel, index,
                               (entry & ~0xffffU) | GpuTextureTable::EntrySlot(slot));
    return true;
}

void TextureCacheRuntime::CollectTable(bool wait) {
    if (wait) {
        scheduler.Finish();
    }
    gpu_table->Collect(scheduler.GetMasterSemaphore().KnownGpuTick());
}

u64 TextureCacheRuntime::CurrentTick() const noexcept {
    return scheduler.CurrentTick();
}

u64 TextureCacheRuntime::RenderPassEnds() const noexcept {
    return scheduler.RenderPassEnds();
}

bool TextureCacheRuntime::IsTickFree(u64 tick) const noexcept {
    return scheduler.IsFree(tick);
}

void TextureCacheRuntime::TableReleaseSampler(VideoCommon::SamplerId id) {
    const auto it = table_sampler_bases.find(id.index);
    if (it != table_sampler_bases.end() && it->second != GpuTextureTable::NO_SLOT) {
        gpu_table->FreeSamplerSlots(it->second, scheduler.CurrentTick());
        table_sampler_bases.erase(it);
    }
}

void TextureCacheRuntime::TableVerify(u32 slot, std::optional<u32> kind, VkImageView image_view,
                                      u32 sampler_slot, VkSampler sampler) {
    ++table_checks;
    bool match = true;
    if (kind && slot != GpuTextureTable::NO_SLOT) {
        if (!gpu_table->IsImageWritten(slot, *kind)) {
            ++table_unwritten;
            match = false;
        } else {
            match = gpu_table->WrittenImage(slot, *kind) == image_view;
        }
    }
    if (sampler_slot != GpuTextureTable::NO_SLOT) {
        if (!gpu_table->IsSamplerWritten(sampler_slot)) {
            ++table_unwritten;
            match = false;
        } else {
            match = match && gpu_table->WrittenSampler(sampler_slot) == sampler;
        }
    }
    if (!match) {
        ++table_mismatches;
        static u32 logged = 0;
        if (logged++ < 50) {
            LOG_WARNING(Render_Vulkan,
                        "GPU texture table: slot {} kind {} holds image view {} sampler {}, the "
                        "draw writes {} and {}",
                        slot, kind.value_or(~0U),
                        kind ? static_cast<const void*>(gpu_table->WrittenImage(slot, *kind))
                             : nullptr,
                        sampler_slot != GpuTextureTable::NO_SLOT
                            ? static_cast<const void*>(gpu_table->WrittenSampler(sampler_slot))
                            : nullptr,
                        static_cast<const void*>(image_view), static_cast<const void*>(sampler));
        }
    }
}

VkSampler Sampler::HandleFor(const ImageView& image_view, bool) {
    return HandleFor(TraitsOf(*device_ptr, image_view));
}

VkSampler Sampler::HandleFor(const ViewTraits& traits) {
    VariantKey key = MakeKey(traits);
    if (SamplerVariantDiagEnabled()) {
        u64 packed = u64{key.reduce_anisotropy} | u64{key.force_nearest} << 1 |
                     u64{key.drop_reduction} << 2 | u64{key.drop_custom_border} << 3 |
                     u64{key.srgb_border} << 4;
        for (size_t i = 0; i < key.swizzle.size(); ++i) {
            packed |= u64(key.swizzle[i]) << (8 + 8 * i);
        }
        SamplerVariantDiag& diag = GetSamplerVariantDiag();
        std::scoped_lock lock{diag.mutex};
        diag.keys.insert(packed);
        ++diag.calls;
    }
    if (variants.size() >= MAX_VARIANTS) {
        key.srgb_border = false;
        key.swizzle = {};
    }
    if (const VkSampler existing = Find(key); existing != VK_NULL_HANDLE) {
        return existing;
    }
    return Emplace(key);
}

Framebuffer::Framebuffer(TextureCacheRuntime& runtime, std::span<ImageView*, NUM_RT> color_buffers,
                         ImageView* depth_buffer, const VideoCommon::RenderTargets& key)
    : render_area{VkExtent2D{
          .width = key.size.width,
          .height = key.size.height,
      }} {
    CreateFramebuffer(runtime, color_buffers, depth_buffer, key.is_rescaled);
    if (runtime.device.HasDebuggingToolAttached()) {
        framebuffer.SetObjectNameEXT(VideoCommon::Name(key).c_str());
    }
}

Framebuffer::Framebuffer(TextureCacheRuntime& runtime, ImageView* color_buffer,
                         ImageView* depth_buffer, VkExtent2D extent, bool is_rescaled_)
    : render_area{extent} {
    std::array<ImageView*, NUM_RT> color_buffers{color_buffer};
    CreateFramebuffer(runtime, color_buffers, depth_buffer, is_rescaled_);
}

Framebuffer::~Framebuffer() = default;

/// Single-sampled color targets with a multisampled depth buffer, as used by target-independent
/// rasterization. Vulkan requires matching sample counts for these attachments.
static bool IsMixedSamplesTarget(std::span<ImageView*, NUM_RT> color_buffers,
                                 const ImageView* depth_buffer) {
    if (depth_buffer == nullptr || depth_buffer->Samples() == VK_SAMPLE_COUNT_1_BIT) {
        return false;
    }
    bool has_color = false;
    for (const ImageView* const color_buffer : color_buffers) {
        if (color_buffer == nullptr) {
            continue;
        }
        if (color_buffer->Samples() != VK_SAMPLE_COUNT_1_BIT) {
            return false;
        }
        has_color = true;
    }
    return has_color;
}

void Framebuffer::CreateFramebuffer(TextureCacheRuntime& runtime,
                                    std::span<ImageView*, NUM_RT> color_buffers,
                                    ImageView* depth_buffer, bool is_rescaled_) {
    boost::container::small_vector<VkImageView, NUM_RT * 2 + 2> attachments;
    RenderPassKey renderpass_key{};
    s32 num_layers = 1;

    is_rescaled = is_rescaled_;
    const auto& resolution = runtime.resolution;

    u32 width = (std::numeric_limits<u32>::max)();
    u32 height = (std::numeric_limits<u32>::max)();
    for (size_t index = 0; index < NUM_RT; ++index) {
        const ImageView* const color_buffer = color_buffers[index];
        if (!color_buffer) {
            renderpass_key.color_formats[index] = PixelFormat::Invalid;
            continue;
        }
        width = (std::min)(width, is_rescaled ? resolution.ScaleUp(color_buffer->size.width)
                                            : color_buffer->size.width);
        height = (std::min)(height, is_rescaled ? resolution.ScaleUp(color_buffer->size.height)
                                              : color_buffer->size.height);
        attachments.push_back(color_buffer->RenderTarget());
        renderpass_key.color_formats[index] = color_buffer->format;
        num_layers = (std::max)(num_layers, color_buffer->range.extent.layers);
        images[num_images] = color_buffer->ImageHandle();
        image_ranges[num_images] = MakeSubresourceRange(color_buffer);
        rt_map[index] = num_images;
        samples = color_buffer->Samples();
        ++num_images;
    }
    const size_t num_colors = attachments.size();
    VkImage depth_image = VK_NULL_HANDLE;
    VkImageAspectFlags depth_aspect_mask = 0;
    if (depth_buffer) {
        width = (std::min)(width, is_rescaled ? resolution.ScaleUp(depth_buffer->size.width)
                                            : depth_buffer->size.width);
        height = (std::min)(height, is_rescaled ? resolution.ScaleUp(depth_buffer->size.height)
                                              : depth_buffer->size.height);
        attachments.push_back(depth_buffer->RenderTarget());
        renderpass_key.depth_format = depth_buffer->format;
        num_layers = (std::max)(num_layers, depth_buffer->range.extent.layers);
        images[num_images] = depth_buffer->ImageHandle();
        const VkImageSubresourceRange subresource_range = MakeSubresourceRange(depth_buffer);
        image_ranges[num_images] = subresource_range;
        samples = depth_buffer->Samples();
        ++num_images;
        has_depth = (subresource_range.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
        has_stencil = (subresource_range.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
        depth_image = depth_buffer->ImageHandle();
        depth_aspect_mask = subresource_range.aspectMask;
    } else {
        renderpass_key.depth_format = PixelFormat::Invalid;
    }
    if (IsMixedSamplesTarget(color_buffers, depth_buffer)) {
        const VkExtent2D extent{(std::min)(render_area.width, width),
                                (std::min)(render_area.height, height)};
        CreateMixedSamplesFramebuffer(runtime, color_buffers, attachments, renderpass_key,
                                      static_cast<u32>((std::max)(num_layers, 1)), extent);
        return;
    }
    renderpass_key.samples = samples;
    const bool do_resolve_color = ENABLE_MSAA_TILER_RESOLVE &&
        samples != VK_SAMPLE_COUNT_1_BIT && num_colors > 0 && runtime.device.IsTiler();
    renderpass_key.resolve_color = do_resolve_color;

    const bool do_resolve_depth_stencil = ENABLE_MSAA_TILER_RESOLVE &&
        samples != VK_SAMPLE_COUNT_1_BIT && depth_image != VK_NULL_HANDLE &&
        runtime.device.IsTiler() &&
        SupportsDepthStencilResolve(runtime.device, renderpass_key.depth_format);
    renderpass_key.resolve_depth_stencil = do_resolve_depth_stencil;

    discard_msaa_color =
        ENABLE_MSAA_RESOLVE_CONSUME && ENABLE_MSAA_COLOR_DISCARD && do_resolve_color;
    discard_msaa_depth_stencil = ENABLE_MSAA_RESOLVE_CONSUME &&
                                 ENABLE_MSAA_DEPTH_STENCIL_DISCARD && do_resolve_depth_stencil;

    UseRenderPass(runtime, renderpass_key);
    render_area.width = (std::min)(render_area.width, width);
    render_area.height = (std::min)(render_area.height, height);

    if (do_resolve_color) {
        const u32 layers = static_cast<u32>((std::max)(num_layers, 1));
        for (size_t index = 0; index < NUM_RT; ++index) {
            const PixelFormat format = renderpass_key.color_formats[index];
            if (format == PixelFormat::Invalid) {
                continue;
            }
            const VkFormat vk_format =
                MaxwellToVK::SurfaceFormat(runtime.device, FormatType::Optimal, true, format).format;
            const VkImage msaa_image = images[rt_map[index]];
            attachments.push_back(runtime.GetOrCreateResolveShadow(
                msaa_image, vk_format, render_area, layers, VK_IMAGE_ASPECT_COLOR_BIT));
            resolve_shadow_images[num_resolve_shadows++] = msaa_image;
        }
    }

    if (do_resolve_depth_stencil) {
        const u32 layers = static_cast<u32>((std::max)(num_layers, 1));
        const VkFormat vk_format =
            MaxwellToVK::SurfaceFormat(runtime.device, FormatType::Optimal, true,
                                       renderpass_key.depth_format)
                .format;
        attachments.push_back(runtime.GetOrCreateResolveShadow(depth_image, vk_format, render_area,
                                                               layers, depth_aspect_mask));
        resolve_shadow_images[num_resolve_shadows++] = depth_image;
    }

    num_color_buffers = static_cast<u32>(num_colors);
    CreateVkFramebuffer(runtime, attachments, static_cast<u32>((std::max)(num_layers, 1)));
}

void Framebuffer::CreateMixedSamplesFramebuffer(TextureCacheRuntime& runtime,
                                                std::span<ImageView*, NUM_RT> color_buffers,
                                                std::span<const VkImageView> attachments,
                                                RenderPassKey renderpass_key, u32 layers,
                                                VkExtent2D extent) {
    // attachments holds the real color targets followed by the depth buffer
    const size_t num_colors = attachments.size() - 1;
    boost::container::small_vector<VkImageView, NUM_RT * 2 + 2> mixed_attachments;
    for (const ImageView* const color_buffer : color_buffers) {
        if (!color_buffer) {
            continue;
        }
        const VkFormat vk_format = MaxwellToVK::SurfaceFormat(runtime.device, FormatType::Optimal,
                                                              true, color_buffer->format)
                                       .format;
        mixed_attachments.push_back(runtime.GetOrCreateTirColorScratch(
            color_buffer->ImageHandle(), vk_format, extent, layers, samples));
    }
    mixed_attachments.push_back(attachments[num_colors]);
    for (size_t index = 0; index < num_colors; ++index) {
        mixed_attachments.push_back(attachments[index]);
    }
    // Multisampled scratch color + depth, resolving color into the real single-sampled targets
    renderpass_key.samples = samples;
    renderpass_key.resolve_color = true;
    renderpass_key.resolve_depth_stencil = false;
    discard_msaa_color = false;
    discard_msaa_depth_stencil = false;
    UseRenderPass(runtime, renderpass_key);
    render_area = extent;
    num_color_buffers = static_cast<u32>(num_colors);
    CreateVkFramebuffer(runtime, mixed_attachments, layers);
}

void Framebuffer::UseRenderPass(TextureCacheRuntime& runtime,
                                const RenderPassKey& renderpass_key) {
    renderpass = runtime.render_pass_cache.Get(renderpass_key);
    render_pass_key = renderpass_key;
    render_pass_cache = &runtime.render_pass_cache;
    runtime_ptr = &runtime;
}

void Framebuffer::CreateVkFramebuffer(TextureCacheRuntime& runtime,
                                      std::span<const VkImageView> attachments, u32 layers) {
    framebuffer = runtime.device.GetLogical().CreateFramebuffer({
        .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .renderPass = renderpass,
        .attachmentCount = static_cast<u32>(attachments.size()),
        .pAttachments = attachments.data(),
        .width = render_area.width,
        .height = render_area.height,
        .layers = layers,
    });
}

void Framebuffer::MarkResolveShadowsUpToDate() const {
    if (runtime_ptr == nullptr) {
        return;
    }
    for (u32 index = 0; index < num_resolve_shadows; ++index) {
        runtime_ptr->MarkResolveShadowUpToDate(resolve_shadow_images[index]);
    }
}

VkRenderPass Framebuffer::RenderPassVariant(u32 color_clear_mask, bool depth_stencil_clear,
                                            u32 color_discard_mask,
                                            bool depth_stencil_discard,
                                            u32 color_feedback_mask) const {
    if (color_clear_mask == 0 && !depth_stencil_clear && color_discard_mask == 0 &&
        !depth_stencil_discard && color_feedback_mask == 0) {
        return renderpass;
    }
    static_assert(NUM_RT <= 8);
    const u32 variant_key = color_clear_mask | (color_discard_mask << 8) |
                            (static_cast<u32>(depth_stencil_clear) << 16) |
                            (static_cast<u32>(depth_stencil_discard) << 17) |
                            (color_feedback_mask << 18);
    for (u32 index = 0; index < num_memoized_variants; ++index) {
        if (variant_keys[index] == variant_key) {
            return variant_render_passes[index];
        }
    }
    RenderPassKey key = render_pass_key;
    key.color_clear_mask = color_clear_mask;
    key.depth_stencil_clear = depth_stencil_clear;
    key.color_discard_mask = color_discard_mask;
    key.depth_stencil_discard = depth_stencil_discard;
    key.color_feedback_mask = color_feedback_mask;
    const VkRenderPass variant = render_pass_cache->Get(key);
    if (num_memoized_variants < variant_keys.size()) {
        variant_keys[num_memoized_variants] = variant_key;
        variant_render_passes[num_memoized_variants] = variant;
        ++num_memoized_variants;
    }
    return variant;
}

void TextureCacheRuntime::AccelerateImageUpload(
    Image& image, const StagingBufferRef& map,
    std::span<const VideoCommon::SwizzleParameters> swizzles,
    u32 z_start, u32 z_count) {

    if (IsPixelFormatASTC(image.info.format)) {
        return astc_decoder_pass->Assemble(image, map, swizzles);
    }

    if (!Settings::values.gpu_unswizzle_enabled.GetValue() || !bl3d_unswizzle_pass) {
        if (IsPixelFormatBCn(image.info.format) && image.info.type == ImageType::e3D) {
            ASSERT(false && "GPU unswizzle is disabled for BCn 3D texture");
        }
        ASSERT(false);
        return;
    }

    if (bl3d_unswizzle_pass && IsPixelFormatBCn(image.info.format) && image.info.type == ImageType::e3D && image.info.resources.levels == 1 && image.info.resources.layers == 1) {
        return bl3d_unswizzle_pass->Unswizzle(image, map, swizzles, z_start, z_count);
    }

    ASSERT(false);
}

bool TextureCacheRuntime::SupportsBcnFormat(VideoCommon::BcnFormat format) const {
    if (!device.IsOptimalBcnSupported()) {
        return false;
    }
    // Entry images are viewed as UNORM and sRGB (see MakeBcnImage).
    constexpr VkFormatFeatureFlags usage =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    return device.IsFormatSupported(BcnVkFormat(format, false), usage, FormatType::Optimal) &&
           device.IsFormatSupported(BcnVkFormat(format, true), usage, FormatType::Optimal);
}

bool TextureCacheRuntime::UploadBcn(Image& image, const VideoCommon::BcnCacheEntry& entry,
                                    VideoCommon::BcnPayload* payload,
                                    std::span<const u8> sources) {
    VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::BcnUploads);
    const size_t block_bytes = VideoCommon::BcnBlockBytes(entry.format);
    struct Piece {
        u32 pack;
        size_t payload_offset;
        u64 checksum;
        size_t size;
        bool zeros;
        VideoCommon::BufferImageCopy copy;
    };
    std::vector<Piece> pieces;
    size_t staging_size = 0;
    for (u32 layer = 0; layer < entry.layers; ++layer) {
        for (u32 level = 0; level < entry.levels; ++level) {
            const u32 width = (std::max)(1U, entry.width >> level);
            const u32 height = (std::max)(1U, entry.height >> level);
            const size_t size = size_t{(width + 3) / 4} * ((height + 3) / 4) * block_bytes;
            const u8 source = level < sources.size() ? sources[level] : 2;
            if (source != 2) {
                // A level a packed texture doesn't hold is zeros, like one the guest hasn't
                // streamed.
                const bool held = entry.HasLevel(level);
                const VideoCommon::BcnBlobRef blob =
                    held ? entry.blobs[level][layer] : VideoCommon::BcnBlobRef{};
                pieces.push_back(Piece{
                    .pack = blob.pack,
                    .payload_offset = blob.offset,
                    .checksum = blob.checksum,
                    .size = size,
                    .zeros = source == 0 || !held,
                    .copy = VideoCommon::BufferImageCopy{
                        .buffer_offset = staging_size,
                        .buffer_size = size,
                        .buffer_row_length = Common::AlignUp(width, 4U),
                        .buffer_image_height = Common::AlignUp(height, 4U),
                        .image_subresource = {.base_level = static_cast<s32>(level),
                                              .base_layer = static_cast<s32>(layer),
                                              .num_layers = 1},
                        .image_offset = {0, 0, 0},
                        .image_extent = {width, height, 1},
                    },
                });
                staging_size += size;
            }
        }
    }
    if (pieces.empty()) {
        return true;
    }
    const bool needs_payload = std::ranges::any_of(pieces, [](const Piece& p) { return !p.zeros; });
    if (needs_payload && payload == nullptr) {
        return false;
    }
    // Cached memory where it's coherent: the fill workers read the files straight into it, and
    // CPU writes to write-combined memory are slow.
    std::optional<VideoCore::FrameDiag::ScopedTimer> staging_timer;
    staging_timer.emplace(VideoCore::FrameDiag::Counter::BcnStagingUs);
    std::optional<StagingBufferRef> cached;
    if (bcn_cached_staging) {
        cached = staging_buffer_pool.RequestCachedUpload(staging_size);
    }
    // Files are read straight into cached memory only: the fill workers read the bytes back for
    // their checksums, and reads of write-combined memory are slow (~200 MB/s).
    const bool direct_reads = cached.has_value();
    auto staging = cached ? *cached : UploadStagingBuffer(staging_size);
    staging_timer.reset();
    std::vector<VideoCommon::BufferImageCopy> copies;
    std::vector<VideoCommon::BcnFillWorkers::Piece> reads;
    for (const Piece& piece : pieces) {
        u8* const dst = staging.mapped_span.data() + piece.copy.buffer_offset;
        if (piece.zeros) {
            VideoCore::FrameDiag::ScopedTimer zero_timer{VideoCore::FrameDiag::Counter::BcnZeroUs};
            std::memset(dst, 0, piece.size);
        } else {
            reads.push_back({piece.pack, piece.payload_offset, dst, piece.size, piece.checksum});
        }
        copies.push_back(piece.copy);
    }
    // The copies are recorded now; the reads that fill the staging memory run on the fill
    // workers and finish before these commands are submitted.
    if (!reads.empty()) {
        if (!bcn_fill) {
            bcn_fill = std::make_unique<VideoCommon::BcnFillWorkers>(8);
        }
        image.bcn_fill_failed = std::make_shared<std::atomic<bool>>(false);
        bcn_fill->Enqueue(std::move(*payload), std::move(reads), direct_reads,
                          std::format("texture {:016x}", entry.key),
                          image.bcn_fill_failed);
    }
    image.UploadMemory(staging, copies);
    return true;
}

u64 TextureCacheRuntime::CurrentSubmission() const noexcept {
    return scheduler.CurrentTick();
}

bool TextureCacheRuntime::DownloadApart(Image& image, const StagingBufferRef& map,
                                        std::span<const VideoCommon::BufferImageCopy> copies) {
    return image.DownloadApart(map, copies);
}

void TextureCacheRuntime::TransitionImageLayout(Image& image) {
    if (!image.ExchangeInitialization()) {
        VkImageMemoryBarrier barrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_NONE,
            .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image.Handle(),
            .subresourceRange{
                .aspectMask = image.AspectMask(),
                .baseMipLevel = 0,
                .levelCount = VK_REMAINING_MIP_LEVELS,
                .baseArrayLayer = 0,
                .layerCount = VK_REMAINING_ARRAY_LAYERS,
            },
        };
        scheduler.RequestOutsideRenderPassOperationContext();
        scheduler.Record([barrier](vk::CommandBuffer cmdbuf) {
            cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE,
                                   vk::PIPELINE_STAGE_GRAPHICS_COMPUTE, 0, barrier);
        });
    }
}

} // namespace Vulkan
