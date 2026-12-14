// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-FileCopyrightText: Ryujinx Team and Contributors
// SPDX-License-Identifier: GPL-2.0-or-later AND MIT

// This files contains code from Ryujinx
// A copy of the code can be obtained from https://github.com/Ryujinx/Ryujinx
// The sections using code from Ryujinx are marked with a link to the original version

#include <algorithm>
#include <cmath>
#include <deque>
#include <condition_variable>
#include <unordered_set>
#include <thread>
#include <mutex>
#include <format>
#include <functional>
#include <fstream>
#include <filesystem>
#include <array>
#include <atomic>
#include <numeric>
#include <optional>
#include <span>
#include <vector>

#include "common/alignment.h"
#define XXH_INLINE_ALL
#include <xxhash.h>
#include "common/assert.h"
#include "common/bit_util.h"
#include "common/common_types.h"
#include "common/div_ceil.h"
#include "common/scratch_buffer.h"
#include "common/settings.h"
#include "video_core/compatible_formats.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/guest_memory.h"
#include "video_core/memory_manager.h"
#include "video_core/surface.h"
#include "video_core/texture_cache/decode_bc.h"
#include "video_core/texture_cache/format_lookup_table.h"
#include "video_core/texture_cache/formatter.h"
#include "video_core/texture_cache/samples_helper.h"
#include "video_core/texture_cache/bcn_cache.h"
#include "video_core/texture_cache/util.h"
#include "video_core/textures/astc.h"
#include "video_core/textures/bcn.h"
#include "video_core/textures/decoders.h"

namespace VideoCommon {

namespace {

using Tegra::Texture::GOB_SIZE;
using Tegra::Texture::GOB_SIZE_SHIFT;
using Tegra::Texture::GOB_SIZE_X;
using Tegra::Texture::GOB_SIZE_X_SHIFT;
using Tegra::Texture::GOB_SIZE_Y;
using Tegra::Texture::GOB_SIZE_Y_SHIFT;
using Tegra::Texture::GOB_SIZE_Z;
using Tegra::Texture::GOB_SIZE_Z_SHIFT;
using Tegra::Texture::MsaaMode;
using Tegra::Texture::SwizzleTexture;
using Tegra::Texture::TextureFormat;
using Tegra::Texture::TextureType;
using Tegra::Texture::TICEntry;
using Tegra::Texture::UnswizzleTexture;
using VideoCore::Surface::BytesPerBlock;
using VideoCore::Surface::DefaultBlockHeight;
using VideoCore::Surface::DefaultBlockWidth;
using VideoCore::Surface::IsCopyCompatible;
using VideoCore::Surface::IsPixelFormatASTC;
using VideoCore::Surface::IsViewCompatible;
using VideoCore::Surface::PixelFormatFromDepthFormat;
using VideoCore::Surface::PixelFormatFromRenderTargetFormat;
using VideoCore::Surface::SurfaceType;

struct LevelInfo {
    Extent3D size;
    Extent3D block;
    Extent2D tile_size;
    u32 bpp_log2;
    u32 tile_width_spacing;
    u32 num_levels;
};

[[nodiscard]] constexpr u32 AdjustTileSize(u32 shift, u32 unit_factor, u32 dimension) {
    if (shift == 0) {
        return 0;
    }
    u32 x = unit_factor << (shift - 1);
    if (x >= dimension) {
        while (--shift) {
            x >>= 1;
            if (x < dimension) {
                break;
            }
        }
    }
    return shift;
}

[[nodiscard]] constexpr u32 AdjustMipSize(u32 size, u32 level) {
    return std::max<u32>(size >> level, 1);
}

[[nodiscard]] constexpr Extent3D AdjustMipSize(Extent3D size, s32 level) {
    return Extent3D{
        .width = AdjustMipSize(size.width, level),
        .height = AdjustMipSize(size.height, level),
        .depth = AdjustMipSize(size.depth, level),
    };
}

[[nodiscard]] Extent3D AdjustSamplesSize(Extent3D size, s32 num_samples) {
    const auto [samples_x, samples_y] = SamplesLog2(num_samples);
    return Extent3D{
        .width = size.width >> samples_x,
        .height = size.height >> samples_y,
        .depth = size.depth,
    };
}

template <u32 GOB_EXTENT>
[[nodiscard]] constexpr u32 AdjustMipBlockSize(u32 num_tiles, u32 block_size, u32 level) {
    do {
        while (block_size > 0 && num_tiles <= (1U << (block_size - 1)) * GOB_EXTENT) {
            --block_size;
        }
    } while (level--);
    return block_size;
}

[[nodiscard]] constexpr Extent3D AdjustMipBlockSize(Extent3D num_tiles, Extent3D block_size,
                                                    u32 level, u32 num_levels) {
    return {
        .width = AdjustMipBlockSize<GOB_SIZE_X>(num_tiles.width, block_size.width, level),
        .height = AdjustMipBlockSize<GOB_SIZE_Y>(num_tiles.height, block_size.height, level),
        .depth = level == 0 && num_levels == 1
                     ? block_size.depth
                     : AdjustMipBlockSize<GOB_SIZE_Z>(num_tiles.depth, block_size.depth, level),
    };
}

[[nodiscard]] constexpr Extent3D AdjustTileSize(Extent3D size, Extent2D tile_size) {
    return {
        .width = Common::DivCeil(size.width, tile_size.width),
        .height = Common::DivCeil(size.height, tile_size.height),
        .depth = size.depth,
    };
}

[[nodiscard]] constexpr u32 BytesPerBlockLog2(u32 bytes_per_block) {
    return std::countl_zero(bytes_per_block) ^ 0x1F;
}

[[nodiscard]] constexpr u32 BytesPerBlockLog2(PixelFormat format) {
    return BytesPerBlockLog2(BytesPerBlock(format));
}

[[nodiscard]] constexpr u32 NumBlocks(Extent3D size, Extent2D tile_size) {
    const Extent3D num_blocks = AdjustTileSize(size, tile_size);
    return num_blocks.width * num_blocks.height * num_blocks.depth;
}

[[nodiscard]] constexpr u32 AdjustSize(u32 size, u32 level, u32 block_size) {
    return Common::DivCeil(AdjustMipSize(size, level), block_size);
}

[[nodiscard]] constexpr Extent2D DefaultBlockSize(PixelFormat format) {
    return {DefaultBlockWidth(format), DefaultBlockHeight(format)};
}

[[nodiscard]] constexpr Extent3D NumLevelBlocks(const LevelInfo& info, u32 level) {
    return Extent3D{
        .width = AdjustSize(info.size.width, level, info.tile_size.width) << info.bpp_log2,
        .height = AdjustSize(info.size.height, level, info.tile_size.height),
        .depth = AdjustMipSize(info.size.depth, level),
    };
}

[[nodiscard]] constexpr Extent3D TileShift(const LevelInfo& info, u32 level) {
    if (level == 0 && info.num_levels == 1) {
        return Extent3D{
            .width = info.block.width,
            .height = info.block.height,
            .depth = info.block.depth,
        };
    }
    const Extent3D blocks = NumLevelBlocks(info, level);
    return Extent3D{
        .width = AdjustTileSize(info.block.width, GOB_SIZE_X, blocks.width),
        .height = AdjustTileSize(info.block.height, GOB_SIZE_Y, blocks.height),
        .depth = AdjustTileSize(info.block.depth, GOB_SIZE_Z, blocks.depth),
    };
}

[[nodiscard]] constexpr Extent2D GobSize(u32 bpp_log2, u32 block_height, u32 tile_width_spacing) {
    return Extent2D{
        .width = GOB_SIZE_X_SHIFT - bpp_log2 + tile_width_spacing,
        .height = GOB_SIZE_Y_SHIFT + block_height,
    };
}

[[nodiscard]] constexpr bool IsSmallerThanGobSize(Extent3D num_tiles, Extent2D gob,
                                                  u32 block_depth) {
    return num_tiles.width <= (1U << gob.width) || num_tiles.height <= (1U << gob.height) ||
           num_tiles.depth < (1U << block_depth);
}

[[nodiscard]] constexpr u32 StrideAlignment(Extent3D num_tiles, Extent3D block, Extent2D gob,
                                            u32 bpp_log2) {
    if (IsSmallerThanGobSize(num_tiles, gob, block.depth)) {
        return GOB_SIZE_X_SHIFT - bpp_log2;
    } else {
        return gob.width;
    }
}

[[nodiscard]] constexpr u32 StrideAlignment(Extent3D num_tiles, Extent3D block, u32 bpp_log2,
                                            u32 tile_width_spacing) {
    const Extent2D gob = GobSize(bpp_log2, block.height, tile_width_spacing);
    return StrideAlignment(num_tiles, block, gob, bpp_log2);
}

[[nodiscard]] constexpr Extent2D NumGobs(const LevelInfo& info, u32 level) {
    const Extent3D blocks = NumLevelBlocks(info, level);
    const Extent2D gobs{
        .width = Common::DivCeilLog2(blocks.width, GOB_SIZE_X_SHIFT),
        .height = Common::DivCeilLog2(blocks.height, GOB_SIZE_Y_SHIFT),
    };
    const Extent2D gob = GobSize(info.bpp_log2, info.block.height, info.tile_width_spacing);
    const bool is_small = IsSmallerThanGobSize(blocks, gob, info.block.depth);
    const u32 alignment = is_small ? 0 : info.tile_width_spacing;
    return Extent2D{
        .width = Common::AlignUpLog2(gobs.width, alignment),
        .height = gobs.height,
    };
}

[[nodiscard]] constexpr Extent3D LevelTiles(const LevelInfo& info, u32 level) {
    const Extent3D blocks = NumLevelBlocks(info, level);
    const Extent3D tile_shift = TileShift(info, level);
    const Extent2D gobs = NumGobs(info, level);
    return Extent3D{
        .width = Common::DivCeilLog2(gobs.width, tile_shift.width),
        .height = Common::DivCeilLog2(gobs.height, tile_shift.height),
        .depth = Common::DivCeilLog2(blocks.depth, tile_shift.depth),
    };
}

[[nodiscard]] constexpr u32 CalculateLevelSize(const LevelInfo& info, u32 level) {
    const Extent3D tile_shift = TileShift(info, level);
    const Extent3D tiles = LevelTiles(info, level);
    const u32 num_tiles = tiles.width * tiles.height * tiles.depth;
    const u32 shift = GOB_SIZE_SHIFT + tile_shift.width + tile_shift.height + tile_shift.depth;
    return num_tiles << shift;
}

[[nodiscard]] constexpr LevelArray CalculateLevelSizes(const LevelInfo& info, u32 num_levels) {
    ASSERT(num_levels <= MAX_MIP_LEVELS);
    LevelArray sizes{};
    for (u32 level = 0; level < num_levels; ++level) {
        sizes[level] = CalculateLevelSize(info, level);
    }
    return sizes;
}

[[nodiscard]] u32 CalculateLevelBytes(const LevelArray& sizes, u32 num_levels) {
    return std::reduce(sizes.begin(), sizes.begin() + num_levels, 0U);
}

[[nodiscard]] constexpr LevelInfo MakeLevelInfo(PixelFormat format, Extent3D size, Extent3D block,
                                                u32 tile_width_spacing, u32 num_levels) {
    const u32 bytes_per_block = BytesPerBlock(format);
    return {
        .size =
            {
                .width = size.width,
                .height = size.height,
                .depth = size.depth,
            },
        .block = block,
        .tile_size = DefaultBlockSize(format),
        .bpp_log2 = BytesPerBlockLog2(bytes_per_block),
        .tile_width_spacing = tile_width_spacing,
        .num_levels = num_levels,
    };
}

[[nodiscard]] constexpr LevelInfo MakeLevelInfo(const ImageInfo& info) {
    return MakeLevelInfo(info.format, info.size, info.block, info.tile_width_spacing,
                         info.resources.levels);
}

[[nodiscard]] constexpr u32 CalculateLevelOffset(PixelFormat format, Extent3D size, Extent3D block,
                                                 u32 tile_width_spacing, u32 level) {
    const LevelInfo info = MakeLevelInfo(format, size, block, tile_width_spacing, level);
    u32 offset = 0;
    for (u32 current_level = 0; current_level < level; ++current_level) {
        offset += CalculateLevelSize(info, current_level);
    }
    return offset;
}

[[nodiscard]] constexpr u32 AlignLayerSize(u32 size_bytes, Extent3D size, Extent3D block,
                                           u32 tile_size_y, u32 tile_width_spacing) {
    // https://github.com/Ryujinx/Ryujinx/blob/1c9aba6de1520aea5480c032e0ff5664ac1bb36f/Ryujinx.Graphics.Texture/SizeCalculator.cs#L134
    if (tile_width_spacing > 0) {
        const u32 alignment_log2 = GOB_SIZE_SHIFT + tile_width_spacing + block.height + block.depth;
        return Common::AlignUpLog2(size_bytes, alignment_log2);
    }
    const u32 aligned_height = Common::AlignUp(size.height, tile_size_y);
    while (block.height != 0 && aligned_height <= (1U << (block.height - 1)) * GOB_SIZE_Y) {
        --block.height;
    }
    while (block.depth != 0 && size.depth <= (1U << (block.depth - 1))) {
        --block.depth;
    }
    const u32 block_shift = GOB_SIZE_SHIFT + block.height + block.depth;
    const u32 num_blocks = size_bytes >> block_shift;
    if (size_bytes != num_blocks << block_shift) {
        return (num_blocks + 1) << block_shift;
    }
    return size_bytes;
}

[[nodiscard]] std::optional<SubresourceExtent> ResolveOverlapEqualAddress(const ImageInfo& new_info,
                                                                          const ImageBase& overlap,
                                                                          bool strict_size) {
    const ImageInfo& info = overlap.info;
    if (!IsBlockLinearSizeCompatible(new_info, info, 0, 0, strict_size)) {
        return std::nullopt;
    }
    if (new_info.block != info.block) {
        return std::nullopt;
    }
    const SubresourceExtent resources = new_info.resources;
    return SubresourceExtent{
        .levels = (std::max)(resources.levels, info.resources.levels),
        .layers = (std::max)(resources.layers, info.resources.layers),
    };
}

[[nodiscard]] std::optional<SubresourceExtent> ResolveOverlapRightAddress3D(
    const ImageInfo& new_info, GPUVAddr gpu_addr, const ImageBase& overlap, bool strict_size) {
    const auto slice_offsets = CalculateSliceOffsets(new_info);
    const u32 diff = static_cast<u32>(overlap.gpu_addr - gpu_addr);
    const auto it = std::ranges::find(slice_offsets, diff);
    if (it == slice_offsets.end()) {
        return std::nullopt;
    }
    const auto subresources = CalculateSliceSubresources(new_info);
    const SubresourceBase base = subresources[std::distance(slice_offsets.begin(), it)];
    const ImageInfo& info = overlap.info;
    if (!IsBlockLinearSizeCompatible(new_info, info, base.level, 0, strict_size)) {
        return std::nullopt;
    }
    const u32 mip_depth = AdjustMipSize(new_info.size.depth, base.level);
    if (mip_depth < info.size.depth + base.layer) {
        return std::nullopt;
    }
    if (MipBlockSize(new_info, base.level) != info.block) {
        return std::nullopt;
    }
    return SubresourceExtent{
        .levels = (std::max)(new_info.resources.levels, info.resources.levels + base.level),
        .layers = 1,
    };
}

[[nodiscard]] std::optional<SubresourceExtent> ResolveOverlapRightAddress2D(
    const ImageInfo& new_info, GPUVAddr gpu_addr, const ImageBase& overlap, bool strict_size) {
    const u64 layer_stride = new_info.layer_stride;
    const u64 new_size = layer_stride * new_info.resources.layers;
    const u64 diff = overlap.gpu_addr - gpu_addr;
    if (diff > new_size) {
        return std::nullopt;
    }
    const s32 base_layer = static_cast<s32>(diff / layer_stride);
    const s32 mip_offset = static_cast<s32>(diff % layer_stride);
    const std::array offsets = CalculateMipLevelOffsets(new_info);
    const auto end = offsets.begin() + new_info.resources.levels;
    const auto it = std::find(offsets.begin(), end, static_cast<u32>(mip_offset));
    if (it == end) {
        // Mipmap is not aligned to any valid size
        return std::nullopt;
    }
    const SubresourceBase base{
        .level = static_cast<s32>(std::distance(offsets.begin(), it)),
        .layer = base_layer,
    };
    const ImageInfo& info = overlap.info;
    if (!IsBlockLinearSizeCompatible(new_info, info, base.level, 0, strict_size)) {
        return std::nullopt;
    }
    if (MipBlockSize(new_info, base.level) != info.block) {
        return std::nullopt;
    }
    return SubresourceExtent{
        .levels = (std::max)(new_info.resources.levels, info.resources.levels + base.level),
        .layers = (std::max)(new_info.resources.layers, info.resources.layers + base.layer),
    };
}

[[nodiscard]] std::optional<OverlapResult> ResolveOverlapRightAddress(const ImageInfo& new_info,
                                                                      GPUVAddr gpu_addr,
                                                                      VAddr cpu_addr,
                                                                      const ImageBase& overlap,
                                                                      bool strict_size) {
    std::optional<SubresourceExtent> resources;
    if (new_info.type != ImageType::e3D) {
        resources = ResolveOverlapRightAddress2D(new_info, gpu_addr, overlap, strict_size);
    } else {
        resources = ResolveOverlapRightAddress3D(new_info, gpu_addr, overlap, strict_size);
    }
    if (!resources) {
        return std::nullopt;
    }
    return OverlapResult{
        .gpu_addr = gpu_addr,
        .cpu_addr = cpu_addr,
        .resources = *resources,
    };
}

[[nodiscard]] std::optional<OverlapResult> ResolveOverlapLeftAddress(const ImageInfo& new_info,
                                                                     GPUVAddr gpu_addr,
                                                                     VAddr cpu_addr,
                                                                     const ImageBase& overlap,
                                                                     bool strict_size) {
    const std::optional<SubresourceBase> base = overlap.TryFindBase(gpu_addr);
    if (!base) {
        return std::nullopt;
    }
    const ImageInfo& info = overlap.info;
    if (!IsBlockLinearSizeCompatible(new_info, info, base->level, 0, strict_size)) {
        return std::nullopt;
    }
    if (new_info.block != MipBlockSize(info, base->level)) {
        return std::nullopt;
    }
    const SubresourceExtent resources = new_info.resources;
    s32 layers;
    if (info.type == ImageType::e3D) {
        const u32 mip_depth = AdjustMipSize(info.size.depth, base->level);
        if (mip_depth < new_info.size.depth + base->layer) {
            return std::nullopt;
        }
        layers = 1;
    } else {
        layers = (std::max)(resources.layers, info.resources.layers + base->layer);
    }
    return OverlapResult{
        .gpu_addr = overlap.gpu_addr,
        .cpu_addr = overlap.cpu_addr,
        .resources =
            {
                .levels = (std::max)(resources.levels + base->level, info.resources.levels),
                .layers = layers,
            },
    };
}

[[nodiscard]] Extent2D PitchLinearAlignedSize(const ImageInfo& info) {
    // https://github.com/Ryujinx/Ryujinx/blob/1c9aba6de1520aea5480c032e0ff5664ac1bb36f/Ryujinx.Graphics.Texture/SizeCalculator.cs#L212
    static constexpr u32 STRIDE_ALIGNMENT = 32;
    ASSERT(info.type == ImageType::Linear);
    const Extent2D num_tiles{
        .width = Common::DivCeil(info.size.width, DefaultBlockWidth(info.format)),
        .height = Common::DivCeil(info.size.height, DefaultBlockHeight(info.format)),
    };
    const u32 width_alignment = STRIDE_ALIGNMENT / BytesPerBlock(info.format);
    return Extent2D{
        .width = Common::AlignUp(num_tiles.width, width_alignment),
        .height = num_tiles.height,
    };
}

[[nodiscard]] Extent3D BlockLinearAlignedSize(const ImageInfo& info, u32 level) {
    // https://github.com/Ryujinx/Ryujinx/blob/1c9aba6de1520aea5480c032e0ff5664ac1bb36f/Ryujinx.Graphics.Texture/SizeCalculator.cs#L176
    ASSERT(info.type != ImageType::Linear);
    const Extent3D size = AdjustMipSize(info.size, level);
    const Extent3D num_tiles{
        .width = Common::DivCeil(size.width, DefaultBlockWidth(info.format)),
        .height = Common::DivCeil(size.height, DefaultBlockHeight(info.format)),
        .depth = size.depth,
    };
    const u32 bpp_log2 = BytesPerBlockLog2(info.format);
    const u32 alignment = StrideAlignment(num_tiles, info.block, bpp_log2, info.tile_width_spacing);
    const Extent3D mip_block = AdjustMipBlockSize(num_tiles, info.block, 0, info.resources.levels);
    return Extent3D{
        .width = Common::AlignUpLog2(num_tiles.width, alignment),
        .height = Common::AlignUpLog2(num_tiles.height, GOB_SIZE_Y_SHIFT + mip_block.height),
        .depth = Common::AlignUpLog2(num_tiles.depth, GOB_SIZE_Z_SHIFT + mip_block.depth),
    };
}

[[nodiscard]] constexpr u32 NumBlocksPerLayer(const ImageInfo& info, Extent2D tile_size) noexcept {
    u32 num_blocks = 0;
    for (s32 level = 0; level < info.resources.levels; ++level) {
        const Extent3D mip_size = AdjustMipSize(info.size, level);
        num_blocks += NumBlocks(mip_size, tile_size);
    }
    return num_blocks;
}

[[nodiscard]] u32 NumSlices(const ImageInfo& info) noexcept {
    ASSERT(info.type == ImageType::e3D);
    u32 num_slices = 0;
    for (s32 level = 0; level < info.resources.levels; ++level) {
        num_slices += AdjustMipSize(info.size.depth, level);
    }
    return num_slices;
}

void SwizzlePitchLinearImage(Tegra::MemoryManager& gpu_memory, GPUVAddr gpu_addr,
                             const ImageInfo& info, const BufferImageCopy& copy,
                             std::span<const u8> memory) {
    ASSERT(copy.image_offset.z == 0);
    ASSERT(copy.image_extent.depth == 1);
    ASSERT(copy.image_subresource.base_level == 0);
    ASSERT(copy.image_subresource.base_layer == 0);
    ASSERT(copy.image_subresource.num_layers == 1);

    const u32 bytes_per_block = BytesPerBlock(info.format);
    const u32 row_length = copy.image_extent.width * bytes_per_block;
    const u32 guest_offset_x = copy.image_offset.x * bytes_per_block;

    for (u32 line = 0; line < copy.image_extent.height; ++line) {
        const u32 host_offset_y = line * info.pitch;
        const u32 guest_offset_y = (copy.image_offset.y + line) * info.pitch;
        const u32 guest_offset = guest_offset_x + guest_offset_y;
        gpu_memory.WriteBlockUnsafe(gpu_addr + guest_offset, memory.data() + host_offset_y,
                                    row_length);
    }
}

void SwizzleBlockLinearImage(Tegra::MemoryManager& gpu_memory, GPUVAddr gpu_addr,
                             const ImageInfo& info, const BufferImageCopy& copy,
                             std::span<const u8> input, Common::ScratchBuffer<u8>& tmp_buffer) {
    const Extent3D size = info.size;
    const LevelInfo level_info = MakeLevelInfo(info);
    const Extent2D tile_size = DefaultBlockSize(info.format);
    const u32 bytes_per_block = BytesPerBlock(info.format);

    const s32 level = copy.image_subresource.base_level;
    const Extent3D level_size = AdjustMipSize(size, level);
    const u32 num_blocks_per_layer = NumBlocks(level_size, tile_size);
    const u32 host_bytes_per_layer = num_blocks_per_layer * bytes_per_block;

    UNIMPLEMENTED_IF(copy.image_offset.x != 0);
    UNIMPLEMENTED_IF(copy.image_offset.y != 0);
    UNIMPLEMENTED_IF(copy.image_offset.z != 0);
    UNIMPLEMENTED_IF(copy.image_extent != level_size);

    const Extent3D num_tiles = AdjustTileSize(level_size, tile_size);
    const Extent3D block =
        AdjustMipBlockSize(num_tiles, level_info.block, level, level_info.num_levels);

    size_t host_offset = copy.buffer_offset;

    const u32 num_levels = info.resources.levels;
    const std::array sizes = CalculateLevelSizes(level_info, num_levels);
    size_t guest_offset = CalculateLevelBytes(sizes, level);
    const size_t layer_stride =
        AlignLayerSize(CalculateLevelBytes(sizes, num_levels), size, level_info.block,
                       tile_size.height, info.tile_width_spacing);
    const size_t subresource_size = sizes[level];

    for (s32 layer = 0; layer < info.resources.layers; ++layer) {
        const std::span<const u8> src = input.subspan(host_offset);
        {
            Tegra::Memory::GpuGuestMemoryScoped<u8,
                                                Tegra::Memory::GuestMemoryFlags::UnsafeReadWrite>
                dst(gpu_memory, gpu_addr + guest_offset, subresource_size, &tmp_buffer);

            SwizzleTexture(dst, src, bytes_per_block, num_tiles.width, num_tiles.height,
                           num_tiles.depth, block.height, block.depth);
        }

        host_offset += host_bytes_per_layer;
        guest_offset += layer_stride;
    }
    ASSERT(host_offset - copy.buffer_offset == copy.buffer_size);
}

} // Anonymous namespace

u32 CalculateGuestSizeInBytes(const ImageInfo& info) noexcept {
    if (info.type == ImageType::Buffer) {
        return info.size.width * BytesPerBlock(info.format);
    }
    if (info.type == ImageType::Linear) {
        return info.pitch * Common::DivCeil(info.size.height, DefaultBlockHeight(info.format));
    }
    if (info.resources.layers > 1) {
        ASSERT(info.layer_stride != 0);
        return info.layer_stride * info.resources.layers;
    } else {
        return CalculateLayerSize(info);
    }
}

u32 CalculateUnswizzledSizeBytes(const ImageInfo& info) noexcept {
    if (info.type == ImageType::Buffer) {
        return info.size.width * BytesPerBlock(info.format);
    }
    if (info.type == ImageType::Linear) {
        return info.pitch * Common::DivCeil(info.size.height, DefaultBlockHeight(info.format));
    }
    const Extent2D tile_size = DefaultBlockSize(info.format);
    return NumBlocksPerLayer(info, tile_size) * info.resources.layers * BytesPerBlock(info.format);
}

u32 CalculateConvertedSizeBytes(const ImageInfo& info) noexcept {
    if (info.type == ImageType::Buffer) {
        return info.size.width * BytesPerBlock(info.format);
    }
    static constexpr Extent2D TILE_SIZE{1, 1};
    if (IsPixelFormatASTC(info.format) && Settings::values.astc_recompression.GetValue() !=
                                              Settings::AstcRecompression::Uncompressed) {
        const u32 bpp_div =
            Settings::values.astc_recompression.GetValue() == Settings::AstcRecompression::Bc1 ? 2
                                                                                               : 1;
        // NumBlocksPerLayer doesn't account for this correctly, so we have to do it manually.
        u32 output_size = 0;
        for (s32 i = 0; i < info.resources.levels; i++) {
            const auto mip_size = AdjustMipSize(info.size, i);
            const u32 plane_dim =
                Common::AlignUp(mip_size.width, 4U) * Common::AlignUp(mip_size.height, 4U);
            output_size += (plane_dim * info.size.depth * info.resources.layers) / bpp_div;
        }
        return output_size;
    }
    return NumBlocksPerLayer(info, TILE_SIZE) * info.resources.layers *
           ConvertedBytesPerBlock(info.format);
}

u32 CalculateLayerStride(const ImageInfo& info) noexcept {
    ASSERT(info.type != ImageType::Linear);
    const u32 layer_size = CalculateLayerSize(info);
    const Extent3D size = info.size;
    const Extent3D block = info.block;
    const u32 tile_size_y = DefaultBlockHeight(info.format);
    return AlignLayerSize(layer_size, size, block, tile_size_y, info.tile_width_spacing);
}

u32 CalculateLayerSize(const ImageInfo& info) noexcept {
    ASSERT(info.type != ImageType::Linear);
    return CalculateLevelOffset(info.format, info.size, info.block, info.tile_width_spacing,
                                info.resources.levels);
}

LevelArray CalculateMipLevelOffsets(const ImageInfo& info) noexcept {
    if (info.type == ImageType::Linear) {
        return {};
    }
    if (info.resources.levels > static_cast<s32>(MAX_MIP_LEVELS)) {
        LOG_ERROR(HW_GPU, "Image has too many mip levels={}, maximum supported is={}", info.resources.levels, MAX_MIP_LEVELS);
        return {};
    }
    const LevelInfo level_info = MakeLevelInfo(info);
    LevelArray offsets{};
    u32 offset = 0;
    for (s32 level = 0; level < info.resources.levels; ++level) {
        offsets[level] = offset;
        offset += CalculateLevelSize(level_info, level);
    }
    return offsets;
}

LevelArray CalculateMipLevelSizes(const ImageInfo& info) noexcept {
    const u32 num_levels = info.resources.levels;
    const LevelInfo level_info = MakeLevelInfo(info);
    LevelArray sizes{};
    for (u32 level = 0; level < num_levels; ++level) {
        sizes[level] = CalculateLevelSize(level_info, level);
    }
    return sizes;
}

boost::container::small_vector<u32, 16> CalculateSliceOffsets(const ImageInfo& info) {
    ASSERT(info.type == ImageType::e3D);
    boost::container::small_vector<u32, 16> offsets;
    offsets.reserve(NumSlices(info));

    const LevelInfo level_info = MakeLevelInfo(info);
    u32 mip_offset = 0;
    for (s32 level = 0; level < info.resources.levels; ++level) {
        const Extent3D tile_shift = TileShift(level_info, level);
        const Extent3D tiles = LevelTiles(level_info, level);
        const u32 gob_size_shift = tile_shift.height + GOB_SIZE_SHIFT;
        const u32 slice_size = (tiles.width * tiles.height) << gob_size_shift;
        const u32 z_mask = (1U << tile_shift.depth) - 1;
        const u32 depth = AdjustMipSize(info.size.depth, level);
        for (u32 slice = 0; slice < depth; ++slice) {
            const u32 z_low = slice & z_mask;
            const u32 z_high = slice & ~z_mask;
            offsets.push_back(mip_offset + (z_low << gob_size_shift) + (z_high * slice_size));
        }
        mip_offset += CalculateLevelSize(level_info, level);
    }
    return offsets;
}

boost::container::small_vector<SubresourceBase, 16> CalculateSliceSubresources(
    const ImageInfo& info) {
    ASSERT(info.type == ImageType::e3D);
    boost::container::small_vector<SubresourceBase, 16> subresources;
    subresources.reserve(NumSlices(info));
    for (s32 level = 0; level < info.resources.levels; ++level) {
        const s32 depth = AdjustMipSize(info.size.depth, level);
        for (s32 slice = 0; slice < depth; ++slice) {
            subresources.emplace_back(SubresourceBase{
                .level = level,
                .layer = slice,
            });
        }
    }
    return subresources;
}

u32 CalculateLevelStrideAlignment(const ImageInfo& info, u32 level) {
    const Extent2D tile_size = DefaultBlockSize(info.format);
    const Extent3D level_size = AdjustMipSize(info.size, level);
    const Extent3D num_tiles = AdjustTileSize(level_size, tile_size);
    const Extent3D block = AdjustMipBlockSize(num_tiles, info.block, level, info.resources.levels);
    const u32 bpp_log2 = BytesPerBlockLog2(info.format);
    return StrideAlignment(num_tiles, block, bpp_log2, info.tile_width_spacing);
}

PixelFormat PixelFormatFromTIC(const TICEntry& config) noexcept {
    return PixelFormatFromTextureInfo(config.format, config.r_type, config.g_type, config.b_type,
                                      config.a_type, config.srgb_conversion);
}

ImageViewType RenderTargetImageViewType(const ImageInfo& info) noexcept {
    switch (info.type) {
    case ImageType::e2D:
        return info.resources.layers > 1 ? ImageViewType::e2DArray : ImageViewType::e2D;
    case ImageType::e3D:
        return ImageViewType::e2DArray;
    case ImageType::Linear:
        return ImageViewType::e2D;
    default:
        UNIMPLEMENTED_MSG("Unimplemented image type={}", static_cast<int>(info.type));
        return ImageViewType{};
    }
}

boost::container::small_vector<ImageCopy, 16> MakeShrinkImageCopies(const ImageInfo& dst,
                                                                    const ImageInfo& src,
                                                                    SubresourceBase base,
                                                                    u32 up_scale, u32 down_shift) {
    ASSERT(dst.resources.levels >= src.resources.levels);

    const bool is_dst_3d = dst.type == ImageType::e3D;
    if (is_dst_3d) {
        ASSERT(src.type == ImageType::e3D);
        ASSERT(src.resources.levels == 1);
    }
    const bool both_2d{src.type == ImageType::e2D && dst.type == ImageType::e2D};
    boost::container::small_vector<ImageCopy, 16> copies;
    copies.reserve(src.resources.levels);
    for (s32 level = 0; level < src.resources.levels; ++level) {
        ImageCopy& copy = copies.emplace_back();
        copy.src_subresource = SubresourceLayers{
            .base_level = level,
            .base_layer = 0,
            .num_layers = src.resources.layers,
        };
        copy.dst_subresource = SubresourceLayers{
            .base_level = base.level + level,
            .base_layer = is_dst_3d ? 0 : base.layer,
            .num_layers = is_dst_3d ? 1 : src.resources.layers,
        };
        copy.src_offset = Offset3D{
            .x = 0,
            .y = 0,
            .z = 0,
        };
        copy.dst_offset = Offset3D{
            .x = 0,
            .y = 0,
            .z = is_dst_3d ? base.layer : 0,
        };
        const Extent3D mip_size = AdjustMipSize(dst.size, base.level + level);
        copy.extent = AdjustSamplesSize(mip_size, dst.num_samples);
        if (is_dst_3d) {
            copy.extent.depth = src.size.depth;
        }
        copy.extent.width = std::max<u32>((copy.extent.width * up_scale) >> down_shift, 1);
        if (both_2d) {
            copy.extent.height = std::max<u32>((copy.extent.height * up_scale) >> down_shift, 1);
        }
    }
    return copies;
}

boost::container::small_vector<ImageCopy, 16> MakeReinterpretImageCopies(const ImageInfo& src,
                                                                         u32 up_scale,
                                                                         u32 down_shift) {
    boost::container::small_vector<ImageCopy, 16> copies;
    copies.reserve(src.resources.levels);
    const bool is_3d = src.type == ImageType::e3D;
    for (s32 level = 0; level < src.resources.levels; ++level) {
        ImageCopy& copy = copies.emplace_back();
        copy.src_subresource = SubresourceLayers{
            .base_level = level,
            .base_layer = 0,
            .num_layers = src.resources.layers,
        };
        copy.dst_subresource = SubresourceLayers{
            .base_level = level,
            .base_layer = 0,
            .num_layers = src.resources.layers,
        };
        copy.src_offset = Offset3D{
            .x = 0,
            .y = 0,
            .z = 0,
        };
        copy.dst_offset = Offset3D{
            .x = 0,
            .y = 0,
            .z = 0,
        };
        const Extent3D mip_size = AdjustMipSize(src.size, level);
        copy.extent = AdjustSamplesSize(mip_size, src.num_samples);
        if (is_3d) {
            copy.extent.depth = src.size.depth;
        }
        copy.extent.width = std::max<u32>((copy.extent.width * up_scale) >> down_shift, 1);
        copy.extent.height = std::max<u32>((copy.extent.height * up_scale) >> down_shift, 1);
    }
    return copies;
}

bool IsValidEntry(const Tegra::MemoryManager& gpu_memory, const TICEntry& config) {
    const GPUVAddr address = config.Address();
    if (address == 0) {
        return false;
    }
    if (address >= (1ULL << 40)) {
        return false;
    }
    if (gpu_memory.GpuToCpuAddress(address).has_value()) {
        return true;
    }
    const ImageInfo info{config};
    const size_t guest_size_bytes = CalculateGuestSizeInBytes(info);
    return gpu_memory.GpuToCpuAddress(address, guest_size_bytes).has_value();
}

namespace {
struct UnswizzleJob {
    std::span<u8> output;
    std::span<const u8> input;
    u32 width;
    u32 height;
    u32 depth;
    u32 block_height;
    u32 block_depth;
    u32 bytes_per_pixel;
    u32 stride_alignment;
};

/// Unswizzling threads: half the host's, at most 8.
u32 UnswizzleThreads() {
    static const u32 threads = (std::clamp)(std::thread::hardware_concurrency() / 2, 1U, 8U);
    return threads;
}

/// Helper threads for unswizzling, started once: a texture's slabs are spread over them and the
/// calling thread, which waits until all are done. Creating threads per texture cost more than a
/// medium texture's unswizzle, so only large ones could be split before.
class UnswizzlePool {
public:
    static UnswizzlePool& Get() {
        static UnswizzlePool pool;
        return pool;
    }

    /// Runs work(i) for every i below count, here and on the helpers, and returns when all are
    /// done and every helper is idle again. A second caller while one runs (another thread)
    /// does its share alone instead of waiting.
    void Run(size_t count, const std::function<void(size_t)>& work) {
        std::unique_lock busy{run_mutex, std::try_to_lock};
        if (!busy || helpers.empty() || count <= 1) {
            for (size_t i = 0; i < count; ++i) {
                work(i);
            }
            return;
        }
        {
            std::scoped_lock lk{mutex};
            task = &work;
            task_count = count;
            next.store(0, std::memory_order_relaxed);
            active_helpers = helpers.size();
            ++generation;
        }
        cv.notify_all();
        Drain(work, count);
        // The helpers may still be running their last item; this round's task and counter
        // must outlive every one of them.
        std::unique_lock lk{mutex};
        done_cv.wait(lk, [this] { return active_helpers == 0; });
        task = nullptr;
    }

private:
    UnswizzlePool() {
        const u32 threads = UnswizzleThreads();
        for (u32 i = 1; i < threads; ++i) {
            helpers.emplace_back([this](std::stop_token stop) { Helper(stop); });
        }
    }

    void Drain(const std::function<void(size_t)>& work, size_t count) {
        for (size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < count;) {
            work(i);
        }
    }

    void Helper(std::stop_token stop) {
        u64 seen = 0;
        while (true) {
            const std::function<void(size_t)>* work;
            size_t count;
            {
                std::unique_lock lk{mutex};
                cv.wait(lk, stop, [&] { return generation != seen; });
                if (stop.stop_requested()) {
                    return;
                }
                seen = generation;
                work = task;
                count = task_count;
            }
            Drain(*work, count);
            std::scoped_lock lk{mutex};
            if (--active_helpers == 0) {
                done_cv.notify_one();
            }
        }
    }

    std::mutex run_mutex; ///< One Run at a time.
    std::mutex mutex;
    std::condition_variable_any cv;
    std::condition_variable done_cv;
    const std::function<void(size_t)>* task = nullptr;
    size_t task_count = 0;
    std::atomic<size_t> next{0};
    size_t active_helpers = 0;
    u64 generation = 0;
    std::vector<std::jthread> helpers;
};

/// Queues one UnswizzleTexture call, split into independent slabs of at least 256 KiB when it is
/// large enough. A slab is a whole number of swizzle block rows (2D) or block slices (3D), which are
/// contiguous in both layouts, so the result is the same as one call.
void AddUnswizzleJobs(std::vector<UnswizzleJob>& jobs, std::span<u8> output,
                      std::span<const u8> input, u32 bytes_per_pixel, u32 width, u32 height,
                      u32 depth, u32 block_height, u32 block_depth, u32 stride_alignment) {
    constexpr u64 MIN_SLAB_BYTES = 256ULL << 10;
    const u64 host_row = u64{width} * bytes_per_pixel;
    const bool is_3d = depth > 1;
    if (host_row * height * depth < 2 * MIN_SLAB_BYTES || (!is_3d && block_depth != 0)) {
        jobs.push_back({output, input, width, height, depth, block_height, block_depth,
                        bytes_per_pixel, stride_alignment});
        return;
    }
    const u32 stride = Common::AlignUpLog2(width, stride_alignment) * bytes_per_pixel;
    const u64 gobs_in_x = Common::DivCeilLog2(stride, GOB_SIZE_X_SHIFT);
    const u64 row_block_bytes = gobs_in_x << (GOB_SIZE_SHIFT + block_height + block_depth);
    const u32 rows_per_block = GOB_SIZE_Y << block_height;
    const u32 unit_extent = is_3d ? 1U << block_depth : rows_per_block;
    const u32 total_extent = is_3d ? depth : height;
    const u32 units = Common::DivCeil(total_extent, unit_extent);
    const u64 guest_unit =
        is_3d ? u64{Common::DivCeil(height, rows_per_block)} * row_block_bytes : row_block_bytes;
    const u64 host_unit = host_row * (is_3d ? u64{height} * unit_extent : unit_extent);
    const u32 units_per_slab =
        static_cast<u32>((std::max<u64>)(1, Common::DivCeil(MIN_SLAB_BYTES, host_unit)));
    for (u32 first = 0; first < units; first += units_per_slab) {
        const u64 guest_offset = first * guest_unit;
        if (guest_offset >= input.size()) {
            break;
        }
        const u32 extent_begin = first * unit_extent;
        const u32 extent = (std::min)((first + units_per_slab) * unit_extent, total_extent) -
                           extent_begin;
        const u64 host_size = host_row * (is_3d ? u64{height} * extent : extent);
        jobs.push_back({output.subspan(first * host_unit, host_size), input.subspan(guest_offset),
                        width, is_3d ? height : extent, is_3d ? extent : 1, block_height,
                        block_depth, bytes_per_pixel, stride_alignment});
    }
}

void RunUnswizzleJobs(std::span<const UnswizzleJob> jobs, u64 total_bytes) {
    const auto run = [](const UnswizzleJob& job) {
        UnswizzleTexture(job.output, job.input, job.bytes_per_pixel, job.width, job.height,
                         job.depth, job.block_height, job.block_depth, job.stride_alignment);
    };
    // Below this, handing the slabs to the helpers costs about what it saves.
    constexpr u64 MIN_PARALLEL_BYTES = 512ULL << 10;
    if (jobs.size() <= 1 || total_bytes < MIN_PARALLEL_BYTES) {
        for (const UnswizzleJob& job : jobs) {
            run(job);
        }
        return;
    }
    UnswizzlePool::Get().Run(jobs.size(), [&](size_t i) { run(jobs[i]); });
}
} // Anonymous namespace

boost::container::small_vector<BufferImageCopy, 16> UnswizzleImage(Tegra::MemoryManager& gpu_memory,
                                                                   GPUVAddr gpu_addr,
                                                                   const ImageInfo& info,
                                                                   std::span<const u8> input,
                                                                   std::span<u8> output) {
    const size_t guest_size_bytes = input.size_bytes();
    const u32 bpp_log2 = BytesPerBlockLog2(info.format);
    const Extent2D tile_size = DefaultBlockSize(info.format);
    const Extent3D size = info.size;

    if (info.type == ImageType::Linear) {
        ASSERT(output.size_bytes() >= guest_size_bytes);
        gpu_memory.ReadBlockUnsafe(gpu_addr, output.data(), guest_size_bytes);

        ASSERT((info.pitch >> bpp_log2) << bpp_log2 == info.pitch);
        return {{
            .buffer_offset = 0,
            .buffer_size = guest_size_bytes,
            .buffer_row_length = info.pitch * tile_size.width >> bpp_log2,
            .buffer_image_height = size.height,
            .image_subresource =
                {
                    .base_level = 0,
                    .base_layer = 0,
                    .num_layers = 1,
                },
            .image_offset = {0, 0, 0},
            .image_extent = size,
        }};
    }
    return UnswizzleBlockLinearImage(info, input, output);
}

boost::container::small_vector<BufferImageCopy, 16> UnswizzleBlockLinearImage(
    const ImageInfo& info, std::span<const u8> input, std::span<u8> output,
    std::optional<s32> only_level) {
    const u32 bpp_log2 = BytesPerBlockLog2(info.format);
    const Extent2D tile_size = DefaultBlockSize(info.format);
    const Extent3D size = info.size;
    const LevelInfo level_info = MakeLevelInfo(info);
    const s32 num_layers = info.resources.layers;
    const s32 num_levels = info.resources.levels;
    const std::array level_sizes = CalculateLevelSizes(level_info, num_levels);
    const Extent2D gob = GobSize(bpp_log2, info.block.height, info.tile_width_spacing);
    const u32 layer_size = CalculateLevelBytes(level_sizes, num_levels);
    const u32 layer_stride = AlignLayerSize(layer_size, size, level_info.block, tile_size.height,
                                            info.tile_width_spacing);
    size_t guest_offset = 0;
    u32 host_offset = 0;
    boost::container::small_vector<BufferImageCopy, 16> copies(num_levels);
    std::vector<UnswizzleJob> jobs;
    u64 total_bytes = 0;

    for (s32 level = 0; level < num_levels; ++level) {
        const Extent3D level_size = AdjustMipSize(size, level);
        const u32 num_blocks_per_layer = NumBlocks(level_size, tile_size);
        const u32 host_bytes_per_layer = num_blocks_per_layer << bpp_log2;
        copies[level] = BufferImageCopy{
            .buffer_offset = host_offset,
            .buffer_size = static_cast<size_t>(host_bytes_per_layer) * num_layers,
            .buffer_row_length = Common::AlignUp(level_size.width, tile_size.width),
            .buffer_image_height = Common::AlignUp(level_size.height, tile_size.height),
            .image_subresource =
                {
                    .base_level = level,
                    .base_layer = 0,
                    .num_layers = info.resources.layers,
                },
            .image_offset = {0, 0, 0},
            .image_extent = level_size,
        };
        const Extent3D num_tiles = AdjustTileSize(level_size, tile_size);
        const Extent3D block =
            AdjustMipBlockSize(num_tiles, level_info.block, level, level_info.num_levels);
        const u32 stride_alignment = StrideAlignment(num_tiles, info.block, gob, bpp_log2);
        size_t guest_layer_offset = 0;

        for (s32 layer = 0; layer < info.resources.layers; ++layer) {
            const std::span<u8> dst = output.subspan(host_offset);
            const std::span<const u8> src = input.subspan(guest_offset + guest_layer_offset);
            if (!only_level || *only_level == level) {
                AddUnswizzleJobs(jobs, dst, src, 1U << bpp_log2, num_tiles.width,
                                 num_tiles.height, num_tiles.depth, block.height, block.depth,
                                 stride_alignment);
                total_bytes += host_bytes_per_layer;
            }
            guest_layer_offset += layer_stride;
            host_offset += host_bytes_per_layer;
        }
        guest_offset += level_sizes[level];
    }
    RunUnswizzleJobs(jobs, total_bytes);
    return copies;
}

std::optional<boost::container::small_vector<BufferImageCopy, 16>> UnswizzleImageRanges(
    Tegra::MemoryManager& gpu_memory, GPUVAddr gpu_addr, const ImageInfo& info,
    u64 guest_size_bytes, std::span<const std::pair<u64, u64>> ranges,
    const std::function<std::span<u8>(size_t)>& allocate_output) {
    if (info.type == ImageType::Linear || info.type == ImageType::Buffer ||
        info.resources.levels != 1 || info.resources.layers != 1 || info.num_samples != 1) {
        return std::nullopt;
    }
    const u32 bpp_log2 = BytesPerBlockLog2(info.format);
    const Extent2D tile_size = DefaultBlockSize(info.format);
    const LevelInfo level_info = MakeLevelInfo(info);
    const Extent3D num_tiles = AdjustTileSize(info.size, tile_size);
    const Extent3D block = AdjustMipBlockSize(num_tiles, level_info.block, 0, 1);
    // The run decode uses GOB-exact strides; the image's own rows of blocks are padded to
    // 1 << tile_width_spacing GOBs (as NumGobs does), which only changes blocks_x below.
    const Extent2D gob = GobSize(bpp_log2, block.height, 0);
    const Extent2D spaced_gob = GobSize(bpp_log2, block.height, info.tile_width_spacing);
    if (IsSmallerThanGobSize(num_tiles, spaced_gob, block.depth)) {
        return std::nullopt;
    }
    // A swizzle block: one GOB (64 bytes) wide, 8 << block.height rows, 1 << block.depth slices.
    const u32 elems_per_block_x = GOB_SIZE_X >> bpp_log2;
    const u32 rows_per_block = GOB_SIZE_Y << block.height;
    const u32 slices_per_block = 1U << block.depth;
    const u64 block_bytes = u64{GOB_SIZE} << (block.height + block.depth);
    const u64 blocks_x = Common::AlignUpLog2(
        Common::DivCeil(u64{num_tiles.width} << bpp_log2, u64{GOB_SIZE_X}),
        info.tile_width_spacing);
    const u64 blocks_y = Common::DivCeil(u64{num_tiles.height}, u64{rows_per_block});
    const u64 blocks_z = Common::DivCeil(u64{num_tiles.depth}, u64{slices_per_block});
    const u64 level_bytes = blocks_x * blocks_y * blocks_z * block_bytes;
    // The guest size can add padding after the level (layer alignment), never inside it.
    if (level_bytes != CalculateLevelSizes(level_info, 1)[0] || level_bytes > guest_size_bytes) {
        return std::nullopt;
    }

    std::vector<u64> indices;
    for (const auto& [begin, end] : ranges) {
        if (begin >= end || begin >= level_bytes) {
            continue;
        }
        const u64 last = (std::min)(end, level_bytes) - 1;
        for (u64 index = begin / block_bytes; index <= last / block_bytes; ++index) {
            indices.push_back(index);
        }
    }
    std::ranges::sort(indices);
    indices.erase(std::unique(indices.begin(), indices.end()), indices.end());

    // Runs: consecutive block indices on one row of blocks, each decoded as its own small block
    // linear texture. Runs are independent, so they are decoded in parallel, straight into the
    // caller's buffer.
    struct Run {
        u64 guest_offset;
        size_t guest_size;
        size_t host_offset;
        size_t host_size;
        u32 width;
    };
    std::vector<Run> runs;
    boost::container::small_vector<BufferImageCopy, 16> copies;
    size_t total_host = 0;
    for (size_t i = 0; i < indices.size();) {
        const u64 first = indices[i];
        const u64 row = first / blocks_x;
        size_t j = i + 1;
        while (j < indices.size() && indices[j] == indices[j - 1] + 1 &&
               indices[j] / blocks_x == row) {
            ++j;
        }
        const u32 count = static_cast<u32>(j - i);
        i = j;

        const u32 bx = static_cast<u32>(first % blocks_x);
        const u32 by = static_cast<u32>(row % blocks_y);
        const u32 bz = static_cast<u32>(row / blocks_y);
        const u32 run_width = count * elems_per_block_x;
        // Texels this run covers, clipped to the image (the last row or slice of blocks can
        // extend past it; a run starting outside it has nothing to upload).
        const u32 x = bx * elems_per_block_x * tile_size.width;
        const u32 y = by * rows_per_block * tile_size.height;
        const u32 z = bz * slices_per_block;
        if (x >= info.size.width || y >= info.size.height || z >= info.size.depth) {
            continue;
        }
        const size_t run_host =
            (static_cast<size_t>(run_width) * rows_per_block * slices_per_block) << bpp_log2;
        runs.push_back(Run{
            .guest_offset = first * block_bytes,
            .guest_size = static_cast<size_t>(count * block_bytes),
            .host_offset = total_host,
            .host_size = run_host,
            .width = run_width,
        });
        copies.push_back(BufferImageCopy{
            .buffer_offset = total_host,
            .buffer_size = run_host,
            .buffer_row_length = run_width * tile_size.width,
            .buffer_image_height = rows_per_block * tile_size.height,
            .image_subresource =
                {
                    .base_level = 0,
                    .base_layer = 0,
                    .num_layers = 1,
                },
            .image_offset = {static_cast<s32>(x), static_cast<s32>(y), static_cast<s32>(z)},
            .image_extent =
                {
                    (std::min)(run_width * tile_size.width, info.size.width - x),
                    (std::min)(rows_per_block * tile_size.height, info.size.height - y),
                    (std::min)(slices_per_block, info.size.depth - z),
                },
        });
        total_host += run_host;
    }
    if (runs.empty()) {
        return copies;
    }
    const std::span<u8> output = allocate_output(total_host);
    const auto decode = [&](size_t index) {
        const Run& run = runs[index];
        thread_local std::vector<u8> scratch;
        scratch.resize(run.guest_size);
        gpu_memory.ReadBlockUnsafe(gpu_addr + run.guest_offset, scratch.data(), run.guest_size);
        UnswizzleTexture(output.subspan(run.host_offset, run.host_size), scratch, 1U << bpp_log2,
                         run.width, rows_per_block, slices_per_block, block.height, block.depth,
                         gob.width);
    };
    // Below this, handing the runs to the helpers costs about what it saves.
    constexpr size_t MIN_PARALLEL_BYTES = 512ULL << 10;
    if (runs.size() <= 1 || total_host < MIN_PARALLEL_BYTES) {
        for (size_t i = 0; i < runs.size(); ++i) {
            decode(i);
        }
    } else {
        UnswizzlePool::Get().Run(runs.size(), decode);
    }
    return copies;
}

std::optional<SparsePageLayout> ComputeSparsePageLayout(const ImageInfo& info, u64 page_size) {
    if (info.type == ImageType::Linear || info.type == ImageType::Buffer ||
        info.resources.levels != 1 || info.resources.layers != 1 || info.num_samples != 1) {
        return std::nullopt;
    }
    const u32 bpp_log2 = BytesPerBlockLog2(info.format);
    const Extent2D tile_size = DefaultBlockSize(info.format);
    const LevelInfo level_info = MakeLevelInfo(info);
    const Extent3D num_tiles = AdjustTileSize(info.size, tile_size);
    const Extent3D block = AdjustMipBlockSize(num_tiles, level_info.block, 0, 1);
    const Extent2D spaced_gob = GobSize(bpp_log2, block.height, info.tile_width_spacing);
    if (IsSmallerThanGobSize(num_tiles, spaced_gob, block.depth)) {
        return std::nullopt;
    }
    const u32 elems_per_block_x = GOB_SIZE_X >> bpp_log2;
    const u32 rows_per_block = GOB_SIZE_Y << block.height;
    const u32 slices_per_block = 1U << block.depth;
    const u64 block_bytes = u64{GOB_SIZE} << (block.height + block.depth);
    const u64 blocks_x = Common::AlignUpLog2(
        Common::DivCeil(u64{num_tiles.width} << bpp_log2, u64{GOB_SIZE_X}),
        info.tile_width_spacing);
    const u64 blocks_y = Common::DivCeil(u64{num_tiles.height}, u64{rows_per_block});
    const u64 blocks_z = Common::DivCeil(u64{num_tiles.depth}, u64{slices_per_block});
    const u64 level_bytes = blocks_x * blocks_y * blocks_z * block_bytes;
    if (level_bytes != CalculateLevelSizes(level_info, 1)[0] || page_size % block_bytes != 0 ||
        (blocks_x * block_bytes) % page_size != 0) {
        return std::nullopt;
    }
    const u64 blocks_per_page = page_size / block_bytes;
    return SparsePageLayout{
        .page_texels =
            {
                .width = static_cast<u32>(blocks_per_page * elems_per_block_x * tile_size.width),
                .height = rows_per_block * tile_size.height,
                .depth = slices_per_block,
            },
        .pages_x = static_cast<u32>(blocks_x / blocks_per_page),
        .pages_y = static_cast<u32>(blocks_y),
        .pages_z = static_cast<u32>(blocks_z),
        .level_bytes = level_bytes,
    };
}

std::optional<SparsePageLayout> ComputeSparseLevelLayout(const ImageInfo& info, u32 level,
                                                        u64 page_size) {
    if (info.type == ImageType::Linear || info.type == ImageType::Buffer ||
        info.num_samples != 1 || level >= static_cast<u32>(info.resources.levels) ||
        level >= MAX_MIP_LEVELS) {
        return std::nullopt;
    }
    const LevelInfo level_info = MakeLevelInfo(info);
    const Extent3D shift = TileShift(level_info, level);
    const Extent2D gobs = NumGobs(level_info, level);
    const Extent3D blocks = NumLevelBlocks(level_info, level);
    const u64 block_bytes = u64{GOB_SIZE} << (shift.width + shift.height + shift.depth);
    const u64 blocks_x = Common::DivCeilLog2(gobs.width, shift.width);
    const u64 blocks_y = Common::DivCeilLog2(gobs.height, shift.height);
    const u64 blocks_z = Common::DivCeilLog2(blocks.depth, shift.depth);
    const u64 level_bytes = blocks_x * blocks_y * blocks_z * block_bytes;
    const u64 level_offset = CalculateMipLevelOffsets(info)[level];
    if (level_bytes != CalculateLevelSize(level_info, level) || page_size % block_bytes != 0 ||
        (blocks_x * block_bytes) % page_size != 0 || level_offset % page_size != 0) {
        return std::nullopt;
    }
    const Extent2D tile_size = DefaultBlockSize(info.format);
    const u64 blocks_per_page = page_size / block_bytes;
    return SparsePageLayout{
        .page_texels =
            {
                .width = static_cast<u32>(blocks_per_page *
                                          ((GOB_SIZE_X << shift.width) >> level_info.bpp_log2) *
                                          tile_size.width),
                .height = (GOB_SIZE_Y << shift.height) * tile_size.height,
                .depth = 1U << shift.depth,
            },
        .pages_x = static_cast<u32>(blocks_x / blocks_per_page),
        .pages_y = static_cast<u32>(blocks_y),
        .pages_z = static_cast<u32>(blocks_z),
        .level_bytes = level_bytes,
    };
}

u64 HashBytes(std::span<const u8> bytes) {
    return XXH3_64bits(bytes.data(), bytes.size());
}

AstcCacheHashes HashAstcBlocks(const ImageInfo& info, std::span<const u8> unswizzled,
                               std::span<const BufferImageCopy> copies) {
    AstcCacheHashes out;
    out.texture = XXH3_64bits(unswizzled.data(), unswizzled.size_bytes());
    const u32 num_layers = static_cast<u32>(info.resources.layers);
    for (const BufferImageCopy& copy : copies) {
        const size_t layer_bytes = copy.buffer_size / num_layers;
        auto& level = out.levels.emplace_back();
        for (u32 layer = 0; layer < num_layers; ++layer) {
            level.push_back(XXH3_64bits(unswizzled.data() + copy.buffer_offset +
                                            layer * layer_bytes,
                                        layer_bytes));
        }
    }
    return out;
}

namespace {
/// Valid ASTC never has all-zero or reserved-mode blocks; unwritten or garbage memory does.
struct AstcBlockScan {
    bool complete = true;     ///< every block valid
    bool any_written = false; ///< at least one block not all-zero
};
AstcBlockScan ScanAstcBlocks(std::span<const u8> blocks) {
    AstcBlockScan scan;
    for (size_t offset = 0; offset + 16 <= blocks.size(); offset += 16) {
        u64 lo, hi;
        std::memcpy(&lo, blocks.data() + offset, 8);
        std::memcpy(&hi, blocks.data() + offset + 8, 8);
        if (lo == 0 && hi == 0) {
            scan.complete = false;
            continue;
        }
        scan.any_written = true;
        const u32 mode = static_cast<u32>(lo & 0x7ff);
        if ((mode & 0x1ff) == 0x1fc) {
            continue;
        }
        if ((mode & 0xf) == 0 ||
            ((mode & 3) == 0 && ((mode >> 7) & 3) == 3 && ((mode >> 5) & 3) >= 2)) {
            scan.complete = false;
        }
    }
    return scan;
}

/// Hashes one level and layer of a 2D block-linear ASTC texture straight from its guest bytes.
/// GOB padding may hold leftover memory, so only the image's own blocks count: runs of GOBs the
/// image covers whole, and the covered blocks of a GOB it covers in part, row by row. The level's
/// hash is XXH3 over those pieces in memory order (as if they were one buffer).
struct GuestLevelHash {
    u64 hash = 0;
    AstcBlockScan scan;
};
GuestLevelHash HashGuestLevel(std::span<const u8> src, u32 width, u32 height, u32 block_height,
                              u32 stride_alignment, bool scan_blocks,
                              bool hash_blocks) {
    static constexpr u32 BytesPerBlock = 16;
    const u32 width_bytes = width * BytesPerBlock;
    const u32 stride = Common::AlignUpLog2(width, stride_alignment) * BytesPerBlock;
    const u32 gobs_x = Common::DivCeilLog2(stride, Tegra::Texture::GOB_SIZE_X_SHIFT);
    const u32 gobs_per_block = 1U << block_height;
    const u32 block_rows =
        Common::DivCeilLog2(height, block_height + Tegra::Texture::GOB_SIZE_Y_SHIFT);
    GuestLevelHash result;
    XXH3_state_t state;
    XXH3_64bits_reset(&state);
    const auto digest = [&] { return XXH3_64bits_digest(&state); };
    std::array<u8, Tegra::Texture::GOB_SIZE> partial;
    size_t run_begin = 0;
    size_t run_end = 0;
    const auto add_piece = [&](std::span<const u8> bytes) {
        if (hash_blocks) {
            XXH3_64bits_update(&state, bytes.data(), bytes.size());
        }
        if (scan_blocks) {
            const AstcBlockScan scan = ScanAstcBlocks(bytes);
            result.scan.complete &= scan.complete;
            result.scan.any_written |= scan.any_written;
        }
    };
    const auto flush_run = [&] {
        if (run_end > run_begin) {
            add_piece(src.subspan(run_begin, run_end - run_begin));
        }
        run_begin = run_end = 0;
    };
    // Only scanning: the level is settled once it has an invalid and a written block, and runs are
    // scanned in bounded pieces so that can show before a long run ends.
    static constexpr size_t ScanPieceBytes = 64 * 1024;
    const auto settled = [&] {
        return !hash_blocks && !result.scan.complete && result.scan.any_written;
    };
    size_t offset = 0;
    for (u32 block_row = 0; block_row < block_rows; ++block_row) {
        for (u32 gob_x = 0; gob_x < gobs_x; ++gob_x) {
            for (u32 gob_y = 0; gob_y < gobs_per_block;
                 ++gob_y, offset += Tegra::Texture::GOB_SIZE) {
                if (settled()) {
                    return result;
                }
                const u32 row = ((block_row << block_height) + gob_y) * Tegra::Texture::GOB_SIZE_Y;
                const u32 x = gob_x * Tegra::Texture::GOB_SIZE_X;
                const u32 rows = row < height ? (std::min)(Tegra::Texture::GOB_SIZE_Y, height - row) : 0;
                const u32 cols = x < width_bytes ? (std::min)(Tegra::Texture::GOB_SIZE_X, width_bytes - x) : 0;
                if (offset + Tegra::Texture::GOB_SIZE > src.size()) {
                    flush_run();
                    result.scan.complete = false;
                    result.hash = digest();
                    return result;
                }
                if (rows == Tegra::Texture::GOB_SIZE_Y && cols == Tegra::Texture::GOB_SIZE_X) {
                    if (run_end != offset || (!hash_blocks && run_end - run_begin >= ScanPieceBytes)) {
                        flush_run();
                        run_begin = offset;
                    }
                    run_end = offset + Tegra::Texture::GOB_SIZE;
                    continue;
                }
                flush_run();
                if (rows == 0 || cols == 0) {
                    continue;
                }
                // The covered blocks of a partly covered GOB, in row order.
                size_t size = 0;
                for (u32 y = 0; y < rows; ++y) {
                    for (u32 bx = 0; bx < cols; bx += BytesPerBlock) {
                        const u32 in_gob = (bx & 15) | ((bx >> 4) & 1) << 5 | ((bx >> 5) & 1) << 8 |
                                           (y & 1) << 4 | ((y >> 1) & 1) << 6 | ((y >> 2) & 1) << 7;
                        std::memcpy(partial.data() + size, src.data() + offset + in_gob,
                                    BytesPerBlock);
                        size += BytesPerBlock;
                    }
                }
                add_piece(std::span<const u8>(partial.data(), size));
            }
        }
    }
    flush_run();
    result.hash = digest();
    return result;
}
} // Anonymous namespace

std::optional<AstcTextureAnalysis> AnalyzeAstcGuest(const ImageInfo& info,
                                                    std::span<const u8> guest,
                                                    std::optional<s32> only_level,
                                                    bool scan_blocks,
                                                    bool hash_blocks) {
    if (!IsPixelFormatASTC(info.format) || info.type != ImageType::e2D || info.num_samples != 1 ||
        info.size.depth != 1) {
        return std::nullopt;
    }
    const u32 bpp_log2 = BytesPerBlockLog2(info.format);
    const Extent2D tile_size = DefaultBlockSize(info.format);
    const LevelInfo level_info = MakeLevelInfo(info);
    const s32 num_levels = info.resources.levels;
    const std::array level_sizes = CalculateLevelSizes(level_info, num_levels);
    const Extent2D gob = GobSize(bpp_log2, info.block.height, info.tile_width_spacing);
    const u32 layer_size = CalculateLevelBytes(level_sizes, num_levels);
    const u32 layer_stride = AlignLayerSize(layer_size, info.size, level_info.block,
                                            tile_size.height, info.tile_width_spacing);
    AstcTextureAnalysis analysis;
    size_t guest_offset = 0;
    for (s32 level = 0; level < num_levels; ++level) {
        const Extent3D num_tiles = AdjustTileSize(AdjustMipSize(info.size, level), tile_size);
        const Extent3D block =
            AdjustMipBlockSize(num_tiles, level_info.block, level, level_info.num_levels);
        const u32 stride_alignment = StrideAlignment(num_tiles, info.block, gob, bpp_log2);
        AstcLevelState& state = analysis.levels.emplace_back();
        state.complete = true;
        if (only_level && *only_level != level) {
            guest_offset += level_sizes[level];
            continue;
        }
        for (s32 layer = 0; layer < info.resources.layers; ++layer) {
            const size_t begin = guest_offset + size_t{layer_stride} * layer;
            const std::span<const u8> src =
                begin < guest.size() ? guest.subspan(begin) : std::span<const u8>{};
            const GuestLevelHash level_hash =
                HashGuestLevel(src, num_tiles.width, num_tiles.height, block.height,
                               stride_alignment, scan_blocks, hash_blocks);
            state.layer_hashes.push_back(level_hash.hash);
            state.complete &= level_hash.scan.complete;
            state.any_written |= level_hash.scan.any_written;
        }
        guest_offset += level_sizes[level];
    }
    return analysis;
}

GuestLevelLayout CalculateGuestLevelLayout(const ImageInfo& info) {
    const Extent2D tile_size = DefaultBlockSize(info.format);
    const LevelInfo level_info = MakeLevelInfo(info);
    const s32 num_levels = info.resources.levels;
    const std::array level_sizes = CalculateLevelSizes(level_info, num_levels);
    const u32 layer_size = CalculateLevelBytes(level_sizes, num_levels);
    GuestLevelLayout layout;
    layout.layer_stride = AlignLayerSize(layer_size, info.size, level_info.block,
                                         tile_size.height, info.tile_width_spacing);
    u64 offset = 0;
    for (s32 level = 0; level < num_levels; ++level) {
        layout.level_offsets.push_back(offset);
        layout.level_sizes.push_back(level_sizes[level]);
        offset += level_sizes[level];
    }
    return layout;
}

AstcTextureAnalysis AnalyzeAstcTexture(const ImageInfo& info, std::span<const u8> guest) {
    AstcTextureAnalysis analysis;
    // Reused between calls: every byte is overwritten, so a fresh zero-filled buffer per texture
    // would only cost time.
    thread_local std::vector<u8> scratch;
    const size_t unswizzled_size = CalculateUnswizzledSizeBytes(info);
    if (scratch.size() < unswizzled_size) {
        scratch.clear(); // nothing to keep: growing shouldn't copy the old contents
        scratch.resize(unswizzled_size);
    }
    const std::span<u8> unswizzled(scratch.data(), unswizzled_size);
    const auto copies = UnswizzleBlockLinearImage(info, guest, unswizzled);
    if (const size_t end = copies.back().buffer_offset + copies.back().buffer_size;
        end < unswizzled_size) {
        std::memset(unswizzled.data() + end, 0, unswizzled_size - end);
    }
    std::vector<AstcLevelState>& levels = analysis.levels;
    const u32 num_layers = static_cast<u32>(info.resources.layers);
    for (const BufferImageCopy& copy : copies) {
        const std::span<const u8> blocks(unswizzled.data() + copy.buffer_offset, copy.buffer_size);
        const AstcBlockScan scan = ScanAstcBlocks(blocks);
        auto& state = levels.emplace_back(AstcLevelState{.complete = scan.complete,
                                                         .any_written = scan.any_written});
        const size_t layer_bytes = copy.buffer_size / num_layers;
        for (u32 layer = 0; layer < num_layers; ++layer) {
            state.layer_hashes.push_back(XXH3_64bits(blocks.data() + layer * layer_bytes,
                                                     layer_bytes));
        }
    }
    return analysis;
}

AstcCacheHashes HashAstcTexture(const ImageInfo& info, std::span<const u8> guest) {
    std::vector<u8> unswizzled(CalculateUnswizzledSizeBytes(info));
    const auto copies = UnswizzleBlockLinearImage(info, guest, unswizzled);
    return HashAstcBlocks(info, unswizzled, copies);
}

bool ReadFeedbackEnabled() {
    static const bool off = [] {
        const char* const env = std::getenv("EDEN_READ_FEEDBACK");
        return env != nullptr && std::string_view{env} == "off";
    }();
    return !off && !BcnExportDir().empty();
}

bool ReadFeedbackDiag() {
    static const bool enabled = [] {
        const char* const env = std::getenv("EDEN_READ_FEEDBACK");
        return env != nullptr && *env != '0' && std::string_view{env} != "off";
    }();
    return enabled;
}

bool ReadFeedbackWithoutEarlyAndLateTests() {
    static const bool late = [] {
        const char* const env = std::getenv("EDEN_READ_FEEDBACK");
        return env != nullptr && std::string_view{env} == "late";
    }();
    return late;
}

bool ReadFeedbackAssumeRead() {
    static const bool all = [] {
        const char* const env = std::getenv("EDEN_READ_FEEDBACK");
        return env != nullptr && std::string_view{env} == "all";
    }();
    return all;
}

void WriteAstcGuestExport(const ImageInfo& info, std::span<const u8> guest, u64 key,
                          const std::string& dir) {
    std::filesystem::create_directories(dir);
    const std::filesystem::path base = std::filesystem::path(dir) / std::format("{:016x}", key);
    const std::string json = std::format(
        "{{\n  \"hash\": \"{:016x}\",\n  \"hash_algorithm\": \"xxh3\",\n"
        "  \"key\": \"unswizzled ASTC blocks, XXH3\",\n"
        "  \"layout\": \"Eden ImageInfo; data is the block-linear guest memory\",\n"
        "  \"eden_format\": {},\n  \"type\": {},\n  \"width\": {},\n  \"height\": {},\n"
        "  \"depth\": {},\n  \"levels\": {},\n  \"layers\": {},\n  \"block_width\": {},\n"
        "  \"block_height\": {},\n  \"block_depth\": {},\n  \"tile_width_spacing\": {},\n"
        "  \"layer_stride\": {},\n  \"maybe_unaligned_layer_stride\": {},\n"
        "  \"guest_size\": {}\n}}\n",
        key, static_cast<u32>(info.format), static_cast<u32>(info.type), info.size.width,
        info.size.height, info.size.depth, info.resources.levels, info.resources.layers,
        info.block.width, info.block.height, info.block.depth, info.tile_width_spacing,
        info.layer_stride, info.maybe_unaligned_layer_stride, guest.size());
    // The data first and the JSON last, so a reader never sees a JSON without its data.
    std::ofstream(base.string() + ".astc", std::ios::binary)
        .write(reinterpret_cast<const char*>(guest.data()),
               static_cast<std::streamsize>(guest.size()));
    std::ofstream(base.string() + ".astc.json") << json;
}

void ConvertImage(std::span<const u8> input, const ImageInfo& info, std::span<u8> output,
                  std::span<BufferImageCopy> copies) {
    u32 output_offset = 0;
    Common::ScratchBuffer<u8> decode_scratch;

    const Extent2D tile_size = DefaultBlockSize(info.format);
    for (BufferImageCopy& copy : copies) {
        const u32 level = copy.image_subresource.base_level;
        const Extent3D mip_size = AdjustMipSize(info.size, level);
        ASSERT(copy.image_offset == Offset3D{});
        ASSERT(copy.image_subresource.base_layer == 0);
        ASSERT(copy.image_extent == mip_size);
        ASSERT(copy.buffer_row_length == Common::AlignUp(mip_size.width, tile_size.width));
        ASSERT(copy.buffer_image_height == Common::AlignUp(mip_size.height, tile_size.height));

        const auto input_offset = input.subspan(copy.buffer_offset);
        copy.buffer_offset = output_offset;

        const auto recompression_setting = Settings::values.astc_recompression.GetValue();
        const bool astc = IsPixelFormatASTC(info.format);

        if (astc && recompression_setting == Settings::AstcRecompression::Uncompressed) {
            Tegra::Texture::ASTC::Decompress(
                input_offset, copy.image_extent.width, copy.image_extent.height,
                copy.image_subresource.num_layers * copy.image_extent.depth, tile_size.width,
                tile_size.height, output.subspan(output_offset));

            output_offset += copy.image_extent.width * copy.image_extent.height *
                             copy.image_subresource.num_layers *
                             BytesPerBlock(PixelFormat::A8B8G8R8_UNORM);
        } else if (astc) {
            // BC1 uses 0.5 bytes per texel
            // BC3 uses 1 byte per texel
            const auto compress = recompression_setting == Settings::AstcRecompression::Bc1
                                      ? Tegra::Texture::BCN::CompressBC1
                                      : Tegra::Texture::BCN::CompressBC3;
            const auto bpp_div = recompression_setting == Settings::AstcRecompression::Bc1 ? 2 : 1;

            const u32 plane_dim = copy.image_extent.width * copy.image_extent.height;
            const u32 level_size = plane_dim * copy.image_extent.depth *
                                   copy.image_subresource.num_layers *
                                   BytesPerBlock(PixelFormat::A8B8G8R8_UNORM);
            decode_scratch.resize_destructive(level_size);

            Tegra::Texture::ASTC::Decompress(
                input_offset, copy.image_extent.width, copy.image_extent.height,
                copy.image_subresource.num_layers * copy.image_extent.depth, tile_size.width,
                tile_size.height, decode_scratch);

            compress(decode_scratch, copy.image_extent.width, copy.image_extent.height,
                     copy.image_subresource.num_layers * copy.image_extent.depth,
                     output.subspan(output_offset));

            const u32 aligned_plane_dim = Common::AlignUp(copy.image_extent.width, 4) *
                                          Common::AlignUp(copy.image_extent.height, 4);

            copy.buffer_size =
                (aligned_plane_dim * copy.image_extent.depth * copy.image_subresource.num_layers) /
                bpp_div;
            output_offset += static_cast<u32>(copy.buffer_size);
        } else {
            DecompressBCn(input_offset, output.subspan(output_offset), copy, info.format);
            output_offset += copy.image_extent.width * copy.image_extent.height *
                             copy.image_subresource.num_layers *
                             ConvertedBytesPerBlock(info.format);
        }

        copy.buffer_row_length = mip_size.width;
        copy.buffer_image_height = mip_size.height;
    }
}

boost::container::small_vector<BufferImageCopy, 16> FullDownloadCopies(const ImageInfo& info) {
    const Extent3D size = info.size;
    const u32 bytes_per_block = BytesPerBlock(info.format);
    if (info.type == ImageType::Linear) {
        ASSERT(info.pitch % bytes_per_block == 0);
        return {{
            .buffer_offset = 0,
            .buffer_size = static_cast<size_t>(info.pitch) * size.height,
            .buffer_row_length = info.pitch / bytes_per_block,
            .buffer_image_height = size.height,
            .image_subresource =
                {
                    .base_level = 0,
                    .base_layer = 0,
                    .num_layers = 1,
                },
            .image_offset = {0, 0, 0},
            .image_extent = size,
        }};
    }
    UNIMPLEMENTED_IF(info.tile_width_spacing > 0);

    const s32 num_layers = info.resources.layers;
    const s32 num_levels = info.resources.levels;
    const Extent2D tile_size = DefaultBlockSize(info.format);

    u32 host_offset = 0;

    boost::container::small_vector<BufferImageCopy, 16> copies(num_levels);
    for (s32 level = 0; level < num_levels; ++level) {
        const Extent3D level_size = AdjustMipSize(size, level);
        const u32 num_blocks_per_layer = NumBlocks(level_size, tile_size);
        const u32 host_bytes_per_level = num_blocks_per_layer * bytes_per_block * num_layers;
        copies[level] = BufferImageCopy{
            .buffer_offset = host_offset,
            .buffer_size = host_bytes_per_level,
            .buffer_row_length = level_size.width,
            .buffer_image_height = level_size.height,
            .image_subresource =
                {
                    .base_level = level,
                    .base_layer = 0,
                    .num_layers = info.resources.layers,
                },
            .image_offset = {0, 0, 0},
            .image_extent = level_size,
        };
        host_offset += host_bytes_per_level;
    }
    return copies;
}

Extent3D MipSize(Extent3D size, u32 level) {
    return AdjustMipSize(size, level);
}

Extent3D MipBlockSize(const ImageInfo& info, u32 level) {
    const LevelInfo level_info = MakeLevelInfo(info);
    const Extent2D tile_size = DefaultBlockSize(info.format);
    const Extent3D level_size = AdjustMipSize(info.size, level);
    const Extent3D num_tiles = AdjustTileSize(level_size, tile_size);
    return AdjustMipBlockSize(num_tiles, level_info.block, level, level_info.num_levels);
}

boost::container::small_vector<SwizzleParameters, 16> FullUploadSwizzles(const ImageInfo& info) {
    const Extent2D tile_size = DefaultBlockSize(info.format);
    if (info.type == ImageType::Linear) {
        return {SwizzleParameters{
            .num_tiles = AdjustTileSize(info.size, tile_size),
            .block = {},
            .buffer_offset = 0,
            .level = 0,
        }};
    }
    const LevelInfo level_info = MakeLevelInfo(info);
    const Extent3D size = info.size;
    const s32 num_levels = info.resources.levels;

    u32 guest_offset = 0;
    boost::container::small_vector<SwizzleParameters, 16> params(num_levels);
    for (s32 level = 0; level < num_levels; ++level) {
        const Extent3D level_size = AdjustMipSize(size, level);
        const Extent3D num_tiles = AdjustTileSize(level_size, tile_size);
        const Extent3D block =
            AdjustMipBlockSize(num_tiles, level_info.block, level, level_info.num_levels);
        params[level] = SwizzleParameters{
            .num_tiles = num_tiles,
            .block = block,
            .buffer_offset = guest_offset,
            .level = level,
        };
        guest_offset += CalculateLevelSize(level_info, level);
    }
    return params;
}

void SwizzleImage(Tegra::MemoryManager& gpu_memory, GPUVAddr gpu_addr, const ImageInfo& info,
                  std::span<const BufferImageCopy> copies, std::span<const u8> memory,
                  Common::ScratchBuffer<u8>& tmp_buffer) {
    const bool is_pitch_linear = info.type == ImageType::Linear;
    for (const BufferImageCopy& copy : copies) {
        if (is_pitch_linear) {
            SwizzlePitchLinearImage(gpu_memory, gpu_addr, info, copy, memory);
        } else {
            SwizzleBlockLinearImage(gpu_memory, gpu_addr, info, copy, memory, tmp_buffer);
        }
    }
}

bool IsBlockLinearSizeCompatible(const ImageInfo& lhs, const ImageInfo& rhs, u32 lhs_level,
                                 u32 rhs_level, bool strict_size) noexcept {
    ASSERT(lhs.type != ImageType::Linear);
    ASSERT(rhs.type != ImageType::Linear);
    if (strict_size) {
        const Extent3D lhs_size = AdjustMipSize(lhs.size, lhs_level);
        const Extent3D rhs_size = AdjustMipSize(rhs.size, rhs_level);
        return lhs_size.width == rhs_size.width && lhs_size.height == rhs_size.height;
    } else {
        const Extent3D lhs_size = BlockLinearAlignedSize(lhs, lhs_level);
        const Extent3D rhs_size = BlockLinearAlignedSize(rhs, rhs_level);
        return lhs_size.width == rhs_size.width && lhs_size.height == rhs_size.height;
    }
}

std::optional<std::vector<std::pair<u64, u64>>> UncoveredBlockRanges(
    const ImageInfo& info, std::span<const TexelRect> covered) {
    if (info.type != ImageType::e2D || info.resources.levels != 1 ||
        info.resources.layers != 1 || info.num_samples != 1) {
        return std::nullopt;
    }
    // The swizzle blocks as UnswizzleImageRanges walks them: one GOB wide, 8 << block.height
    // rows of tiles high, in rows of blocks_x.
    const u32 bpp_log2 = BytesPerBlockLog2(info.format);
    const Extent2D tile_size = DefaultBlockSize(info.format);
    const LevelInfo level_info = MakeLevelInfo(info);
    const Extent3D num_tiles = AdjustTileSize(info.size, tile_size);
    const Extent3D block = AdjustMipBlockSize(num_tiles, level_info.block, 0, 1);
    if (block.depth != 0) {
        return std::nullopt;
    }
    const u32 elems_per_block_x = GOB_SIZE_X >> bpp_log2;
    const u32 rows_per_block = GOB_SIZE_Y << block.height;
    const u64 block_bytes = u64{GOB_SIZE} << block.height;
    const u64 blocks_x = Common::AlignUpLog2(
        Common::DivCeil(u64{num_tiles.width} << bpp_log2, u64{GOB_SIZE_X}),
        info.tile_width_spacing);
    const u64 blocks_y = Common::DivCeil(u64{num_tiles.height}, u64{rows_per_block});
    const u32 block_w = elems_per_block_x * tile_size.width;
    const u32 block_h = rows_per_block * tile_size.height;
    std::vector<std::pair<u64, u64>> ranges;
    for (u64 by = 0; by < blocks_y; ++by) {
        for (u64 bx = 0; bx < blocks_x; ++bx) {
            // The block's texels inside the image (blocks past the right or bottom edge are
            // padding: covered when what the image has of them is).
            const u32 x0 = static_cast<u32>(bx * block_w);
            const u32 y0 = static_cast<u32>(by * block_h);
            const u32 x1 = (std::min)(x0 + block_w, info.size.width);
            const u32 y1 = (std::min)(y0 + block_h, info.size.height);
            const bool is_covered =
                x0 >= x1 || y0 >= y1 || std::ranges::any_of(covered, [&](const TexelRect& rect) {
                    return rect.x0 <= x0 && rect.y0 <= y0 && rect.x1 >= x1 && rect.y1 >= y1;
                });
            if (is_covered) {
                continue;
            }
            const u64 begin = (by * blocks_x + bx) * block_bytes;
            if (!ranges.empty() && ranges.back().second == begin) {
                ranges.back().second = begin + block_bytes;
            } else {
                ranges.emplace_back(begin, begin + block_bytes);
            }
        }
    }
    return ranges;
}

bool IsSameLayoutAsLevel(const ImageInfo& image, u32 level, const ImageInfo& single) noexcept {
    if (image.type != ImageType::e2D || single.type != ImageType::e2D ||
        image.format != single.format || image.num_samples != single.num_samples ||
        single.resources.levels != 1 || single.resources.layers != 1 ||
        level >= static_cast<u32>(image.resources.levels)) {
        return false;
    }
    const LevelInfo image_levels = MakeLevelInfo(image);
    const LevelInfo single_levels = MakeLevelInfo(single);
    const Extent3D image_shift = TileShift(image_levels, level);
    const Extent3D single_shift = TileShift(single_levels, 0);
    const Extent3D image_tiles = LevelTiles(image_levels, level);
    const Extent3D single_tiles = LevelTiles(single_levels, 0);
    return image_shift.width == single_shift.width && image_shift.height == single_shift.height &&
           image_shift.depth == single_shift.depth && image_tiles.width == single_tiles.width &&
           image_tiles.height == single_tiles.height && image_tiles.depth == single_tiles.depth;
}

bool IsBlockLinearSizeCompatibleBPPRelaxed(const ImageInfo& lhs, const ImageInfo& rhs,
                                           u32 lhs_level, u32 rhs_level) noexcept {
    ASSERT(lhs.type != ImageType::Linear);
    ASSERT(rhs.type != ImageType::Linear);
    const auto lhs_bpp = BytesPerBlock(lhs.format);
    const auto rhs_bpp = BytesPerBlock(rhs.format);
    const Extent3D lhs_size = AdjustMipSize(lhs.size, lhs_level);
    const Extent3D rhs_size = AdjustMipSize(rhs.size, rhs_level);
    return Common::AlignUpLog2(lhs_size.width * lhs_bpp, GOB_SIZE_X_SHIFT) ==
               Common::AlignUpLog2(rhs_size.width * rhs_bpp, GOB_SIZE_X_SHIFT) &&
           Common::AlignUpLog2(lhs_size.height, GOB_SIZE_Y_SHIFT) ==
               Common::AlignUpLog2(rhs_size.height, GOB_SIZE_Y_SHIFT);
}

bool IsPitchLinearSameSize(const ImageInfo& lhs, const ImageInfo& rhs, bool strict_size) noexcept {
    ASSERT(lhs.type == ImageType::Linear);
    ASSERT(rhs.type == ImageType::Linear);
    if (strict_size) {
        return lhs.size.width == rhs.size.width && lhs.size.height == rhs.size.height;
    } else {
        const Extent2D lhs_size = PitchLinearAlignedSize(lhs);
        const Extent2D rhs_size = PitchLinearAlignedSize(rhs);
        return lhs_size == rhs_size;
    }
}

std::optional<OverlapResult> ResolveOverlap(const ImageInfo& new_info, GPUVAddr gpu_addr,
                                            VAddr cpu_addr, const ImageBase& overlap,
                                            bool strict_size, bool broken_views, bool native_bgr) {
    ASSERT(new_info.type != ImageType::Linear);
    ASSERT(overlap.info.type != ImageType::Linear);
    if (!IsLayerStrideCompatible(new_info, overlap.info)) {
        return std::nullopt;
    }
    if (!IsViewCompatible(overlap.info.format, new_info.format, broken_views, native_bgr)) {
        return std::nullopt;
    }
    if (gpu_addr == overlap.gpu_addr) {
        const std::optional solution = ResolveOverlapEqualAddress(new_info, overlap, strict_size);
        if (!solution) {
            return std::nullopt;
        }
        return OverlapResult{
            .gpu_addr = gpu_addr,
            .cpu_addr = cpu_addr,
            .resources = *solution,
        };
    }
    if (overlap.gpu_addr > gpu_addr) {
        return ResolveOverlapRightAddress(new_info, gpu_addr, cpu_addr, overlap, strict_size);
    }
    // if overlap.gpu_addr < gpu_addr
    return ResolveOverlapLeftAddress(new_info, gpu_addr, cpu_addr, overlap, strict_size);
}

bool IsLayerStrideCompatible(const ImageInfo& lhs, const ImageInfo& rhs) {
    // If either of the layer strides is zero, we can assume they are compatible
    // These images generally come from rendertargets
    if (lhs.layer_stride == 0) {
        return true;
    }
    if (rhs.layer_stride == 0) {
        return true;
    }
    // It's definitely compatible if the layer stride matches
    if (lhs.layer_stride == rhs.layer_stride) {
        return true;
    }
    // Although we also have to compare for cases where it can be unaligned
    // This can happen if the image doesn't have layers, so the stride is not aligned
    if (lhs.maybe_unaligned_layer_stride == rhs.maybe_unaligned_layer_stride) {
        return true;
    }
    return false;
}

std::optional<SubresourceBase> FindSubresource(const ImageInfo& candidate, const ImageBase& image,
                                               GPUVAddr candidate_addr, RelaxedOptions options,
                                               bool broken_views, bool native_bgr) {
    const std::optional<SubresourceBase> base = image.TryFindBase(candidate_addr);
    if (!base) {
        return std::nullopt;
    }
    const ImageInfo& existing = image.info;
    if (True(options & RelaxedOptions::Format)) {
        // Format checking is relaxed, but we still have to check for matching bytes per block.
        // This avoids creating a view for blits on UE4 titles where formats with different bytes
        // per block are aliased.
        if (BytesPerBlock(existing.format) != BytesPerBlock(candidate.format)) {
            return std::nullopt;
        }
    } else {
        // Format compatibility is not relaxed, ensure we are creating a view on a compatible format
        if (!IsViewCompatible(existing.format, candidate.format, broken_views, native_bgr)) {
            return std::nullopt;
        }
    }
    if (!IsLayerStrideCompatible(existing, candidate)) {
        return std::nullopt;
    }
    if (existing.type != candidate.type) {
        return std::nullopt;
    }
    if (False(options & RelaxedOptions::Samples) && existing.num_samples != candidate.num_samples) {
        return std::nullopt;
    }
    if (existing.resources.levels < candidate.resources.levels + base->level) {
        return std::nullopt;
    }
    if (existing.type == ImageType::e3D) {
        const u32 mip_depth = AdjustMipSize(existing.size.depth, base->level);
        if (mip_depth < candidate.size.depth + base->layer) {
            return std::nullopt;
        }
    } else if (existing.resources.layers < candidate.resources.layers + base->layer) {
        return std::nullopt;
    }
    const bool strict_size = False(options & RelaxedOptions::Size);
    if (!IsBlockLinearSizeCompatible(existing, candidate, base->level, 0, strict_size)) {
        return std::nullopt;
    }
    // TODO: compare block sizes
    return base;
}

bool IsSubresource(const ImageInfo& candidate, const ImageBase& image, GPUVAddr candidate_addr,
                   RelaxedOptions options, bool broken_views, bool native_bgr) {
    return FindSubresource(candidate, image, candidate_addr, options, broken_views, native_bgr)
        .has_value();
}

bool IsSubCopy(const ImageInfo& candidate, const ImageBase& image, GPUVAddr candidate_addr) {
    const std::optional<SubresourceBase> base = image.TryFindBase(candidate_addr);
    if (!base) {
        return false;
    }
    const ImageInfo& existing = image.info;
    if (existing.resources.levels < candidate.resources.levels + base->level) {
        return false;
    }
    if (existing.type == ImageType::e3D) {
        const u32 mip_depth = AdjustMipSize(existing.size.depth, base->level);
        if (mip_depth < candidate.size.depth + base->layer) {
            return false;
        }
    } else {
        if (existing.resources.layers < candidate.resources.layers + base->layer) {
            return false;
        }
    }
    if (!IsBlockLinearSizeCompatibleBPPRelaxed(existing, candidate, base->level, 0)) {
        return false;
    }
    return true;
}

void DeduceBlitImages(ImageInfo& dst_info, ImageInfo& src_info, const ImageBase* dst,
                      const ImageBase* src) {
    const auto original_dst_format = dst_info.format;
    if (src && GetFormatType(src->info.format) != SurfaceType::ColorTexture) {
        src_info.format = src->info.format;
    }
    if (dst && GetFormatType(dst->info.format) != SurfaceType::ColorTexture) {
        dst_info.format = dst->info.format;
    }
    if (src && GetFormatType(src->info.format) != SurfaceType::ColorTexture) {
        dst_info.format = src->info.format;
    }
    if (dst && GetFormatType(dst->info.format) != SurfaceType::ColorTexture) {
        if (src) {
            if (GetFormatType(src->info.format) == SurfaceType::ColorTexture) {
                dst_info.format = original_dst_format;
            }
        } else {
            src_info.format = dst->info.format;
        }
    }
}

u32 MapSizeBytes(const ImageBase& image) {
    if (True(image.flags & ImageFlagBits::AcceleratedUpload) || image.unswizzle_on_gpu) {
        return image.guest_size_bytes;
    } else if (True(image.flags & ImageFlagBits::Converted)) {
        return image.converted_size_bytes;
    } else {
        return image.unswizzled_size_bytes;
    }
}

static_assert(CalculateLevelSize(LevelInfo{{1920, 1080, 1}, {0, 2, 0}, {1, 1}, 2, 0, 1}, 0) ==
              0x7f8000);
static_assert(CalculateLevelSize(LevelInfo{{32, 32, 1}, {0, 0, 4}, {1, 1}, 4, 0, 1}, 0) == 0x40000);

static_assert(CalculateLevelSize(LevelInfo{{128, 8, 1}, {0, 4, 0}, {1, 1}, 4, 0, 1}, 0) == 0x40000);

static_assert(CalculateLevelOffset(PixelFormat::R8_SINT, {1920, 1080, 1}, {0, 2, 0}, 0, 7) ==
              0x2afc00);
static_assert(CalculateLevelOffset(PixelFormat::ASTC_2D_12X12_UNORM, {8192, 4096, 1}, {0, 2, 0}, 0,
                                   12) == 0x50d200);

static_assert(CalculateLevelOffset(PixelFormat::A8B8G8R8_UNORM, {1024, 1024, 1}, {0, 4, 0}, 0, 0) ==
              0);
static_assert(CalculateLevelOffset(PixelFormat::A8B8G8R8_UNORM, {1024, 1024, 1}, {0, 4, 0}, 0, 1) ==
              0x400000);
static_assert(CalculateLevelOffset(PixelFormat::A8B8G8R8_UNORM, {1024, 1024, 1}, {0, 4, 0}, 0, 2) ==
              0x500000);
static_assert(CalculateLevelOffset(PixelFormat::A8B8G8R8_UNORM, {1024, 1024, 1}, {0, 4, 0}, 0, 3) ==
              0x540000);
static_assert(CalculateLevelOffset(PixelFormat::A8B8G8R8_UNORM, {1024, 1024, 1}, {0, 4, 0}, 0, 4) ==
              0x550000);
static_assert(CalculateLevelOffset(PixelFormat::A8B8G8R8_UNORM, {1024, 1024, 1}, {0, 4, 0}, 0, 5) ==
              0x554000);
static_assert(CalculateLevelOffset(PixelFormat::A8B8G8R8_UNORM, {1024, 1024, 1}, {0, 4, 0}, 0, 6) ==
              0x555000);
static_assert(CalculateLevelOffset(PixelFormat::A8B8G8R8_UNORM, {1024, 1024, 1}, {0, 4, 0}, 0, 7) ==
              0x555400);
static_assert(CalculateLevelOffset(PixelFormat::A8B8G8R8_UNORM, {1024, 1024, 1}, {0, 4, 0}, 0, 8) ==
              0x555600);
static_assert(CalculateLevelOffset(PixelFormat::A8B8G8R8_UNORM, {1024, 1024, 1}, {0, 4, 0}, 0, 9) ==
              0x555800);

constexpr u32 ValidateLayerSize(PixelFormat format, u32 width, u32 height, u32 block_height,
                                u32 tile_width_spacing, u32 level) {
    const Extent3D size{width, height, 1};
    const Extent3D block{0, block_height, 0};
    const u32 offset = CalculateLevelOffset(format, size, block, tile_width_spacing, level);
    return AlignLayerSize(offset, size, block, DefaultBlockHeight(format), tile_width_spacing);
}

static_assert(ValidateLayerSize(PixelFormat::ASTC_2D_12X12_UNORM, 8192, 4096, 2, 0, 12) ==
              0x50d800);
static_assert(ValidateLayerSize(PixelFormat::A8B8G8R8_UNORM, 1024, 1024, 2, 0, 10) == 0x556000);
static_assert(ValidateLayerSize(PixelFormat::BC3_UNORM, 128, 128, 2, 0, 8) == 0x6000);

static_assert(ValidateLayerSize(PixelFormat::A8B8G8R8_UNORM, 518, 572, 4, 3, 1) == 0x190000,
              "Tile width spacing is not working");
static_assert(ValidateLayerSize(PixelFormat::BC5_UNORM, 1024, 1024, 3, 4, 11) == 0x160000,
              "Compressed tile width spacing is not working");

} // namespace VideoCommon
