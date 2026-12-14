// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <string>

#include <optional>
#include <functional>
#include <span>
#include <utility>
#include <vector>
#include <boost/container/small_vector.hpp>

#include "common/common_types.h"
#include "common/scratch_buffer.h"

#include "video_core/surface.h"
#include "video_core/texture_cache/image_base.h"
#include "video_core/texture_cache/types.h"
#include "video_core/textures/texture.h"

namespace VideoCommon {

using Tegra::Texture::TICEntry;

using LevelArray = std::array<u32, MAX_MIP_LEVELS>;

struct OverlapResult {
    GPUVAddr gpu_addr;
    VAddr cpu_addr;
    SubresourceExtent resources;
};

[[nodiscard]] u32 CalculateGuestSizeInBytes(const ImageInfo& info) noexcept;

[[nodiscard]] u32 CalculateUnswizzledSizeBytes(const ImageInfo& info) noexcept;

[[nodiscard]] u32 CalculateConvertedSizeBytes(const ImageInfo& info) noexcept;

[[nodiscard]] u32 CalculateLayerStride(const ImageInfo& info) noexcept;

[[nodiscard]] u32 CalculateLayerSize(const ImageInfo& info) noexcept;

[[nodiscard]] LevelArray CalculateMipLevelOffsets(const ImageInfo& info) noexcept;

[[nodiscard]] LevelArray CalculateMipLevelSizes(const ImageInfo& info) noexcept;

[[nodiscard]] boost::container::small_vector<u32, 16> CalculateSliceOffsets(const ImageInfo& info);

[[nodiscard]] boost::container::small_vector<SubresourceBase, 16> CalculateSliceSubresources(
    const ImageInfo& info);

[[nodiscard]] u32 CalculateLevelStrideAlignment(const ImageInfo& info, u32 level);

[[nodiscard]] VideoCore::Surface::PixelFormat PixelFormatFromTIC(
    const Tegra::Texture::TICEntry& config) noexcept;

[[nodiscard]] ImageViewType RenderTargetImageViewType(const ImageInfo& info) noexcept;

[[nodiscard]] boost::container::small_vector<ImageCopy, 16> MakeShrinkImageCopies(
    const ImageInfo& dst, const ImageInfo& src, SubresourceBase base, u32 up_scale = 1,
    u32 down_shift = 0);

[[nodiscard]] boost::container::small_vector<ImageCopy, 16> MakeReinterpretImageCopies(
    const ImageInfo& src, u32 up_scale = 1, u32 down_shift = 0);

[[nodiscard]] bool IsValidEntry(const Tegra::MemoryManager& gpu_memory, const TICEntry& config);

[[nodiscard]] boost::container::small_vector<BufferImageCopy, 16> UnswizzleImage(
    Tegra::MemoryManager& gpu_memory, GPUVAddr gpu_addr, const ImageInfo& info,
    std::span<const u8> input, std::span<u8> output);

/// Unswizzles only the swizzle blocks of a single-level, single-layer block linear image that
/// intersect `ranges` (byte offsets from gpu_addr, half-open). Each run of consecutive blocks
/// along X is decoded as its own small block linear texture (in parallel) into the buffer
/// `allocate_output` returns for the total size, called once and only when there is something to
/// decode, and one copy per run covers its texels. Returns nullopt when the image's layout isn't
/// one this handles, so the caller uploads the whole image instead.
[[nodiscard]] std::optional<boost::container::small_vector<BufferImageCopy, 16>>
UnswizzleImageRanges(Tegra::MemoryManager& gpu_memory, GPUVAddr gpu_addr, const ImageInfo& info,
                     u64 guest_size_bytes, std::span<const std::pair<u64, u64>> ranges,
                     const std::function<std::span<u8>(size_t)>& allocate_output);

/// How the guest pages of a single-level, single-layer block linear image map onto texel boxes:
/// page p covers page_texels starting at PageOffset(p). Only exists when every page is exactly
/// one such box (whole swizzle blocks, consecutive along X, rows of blocks a whole number of
/// pages), which is what a sparse image needs to bind one host tile per guest page.
struct SparsePageLayout {
    Extent3D page_texels;
    u32 pages_x;
    u32 pages_y;
    u32 pages_z;
    u64 level_bytes;

    [[nodiscard]] u32 NumPages() const noexcept {
        return pages_x * pages_y * pages_z;
    }

    [[nodiscard]] Offset3D PageOffset(u32 page) const noexcept {
        return Offset3D{
            .x = static_cast<s32>((page % pages_x) * page_texels.width),
            .y = static_cast<s32>((page / pages_x % pages_y) * page_texels.height),
            .z = static_cast<s32>((page / pages_x / pages_y) * page_texels.depth),
        };
    }
};

[[nodiscard]] std::optional<SparsePageLayout> ComputeSparsePageLayout(const ImageInfo& info,
                                                                     u64 page_size);

/// Page layout of one mip level of a layer, for any number of levels and layers: nullopt unless
/// the level starts on a page boundary and its pages are whole boxes of texels. Only used for
/// diagnostics so far.
[[nodiscard]] std::optional<SparsePageLayout> ComputeSparseLevelLayout(const ImageInfo& info,
                                                                      u32 level, u64 page_size);

void ConvertImage(std::span<const u8> input, const ImageInfo& info, std::span<u8> output,
                  std::span<BufferImageCopy> copies);

/// Unswizzles a block-linear image (any type but Linear) from its guest bytes.
[[nodiscard]] boost::container::small_vector<BufferImageCopy, 16> UnswizzleBlockLinearImage(
    const ImageInfo& info, std::span<const u8> input, std::span<u8> output,
    std::optional<s32> only_level = std::nullopt);

/// BCn cache keys: CityHash64 over a texture's real ASTC blocks after unswizzling, so padding
/// in the guest layout (which may hold leftover memory) never changes the key.
/// XXH3 of the bytes (the hash the BCn cache and its exports use).
[[nodiscard]] u64 HashBytes(std::span<const u8> bytes);

struct AstcCacheHashes {
    u64 texture = 0;                       ///< all levels and layers
    std::vector<std::vector<u64>> levels;  ///< [level][layer]
};
[[nodiscard]] AstcCacheHashes HashAstcBlocks(const ImageInfo& info,
                                             std::span<const u8> unswizzled,
                                             std::span<const BufferImageCopy> copies);
[[nodiscard]] AstcCacheHashes HashAstcTexture(const ImageInfo& info, std::span<const u8> guest);

/// One level's block hashes (per layer) and whether its blocks are all valid ASTC, or at least
/// partly written. Used to match textures the guest streams in level by level.
struct AstcLevelState {
    std::vector<u64> layer_hashes;
    bool complete = false;
    bool any_written = false;
};

/// The texture key and every level's state, from a single unswizzle.
/// Per level block hashes (the whole-texture key isn't needed: BcnCache::FindByLevels).
struct AstcTextureAnalysis {
    std::vector<AstcLevelState> levels;
};
[[nodiscard]] AstcTextureAnalysis AnalyzeAstcTexture(const ImageInfo& info,
                                                     std::span<const u8> guest);

/// Per level "guest hashes" of a 2D ASTC texture, computed from its block-linear guest bytes
/// in place (no unswizzle; GOB padding is left out). These find BCn cache entries; nullopt for
/// textures that aren't single-sample 2D ASTC. Without scan_blocks the levels' complete and
/// any_written aren't computed (only the hashes are wanted); without hash_blocks only they are
/// (layer_hashes stay 0), and a level's scan stops once both are known.
[[nodiscard]] std::optional<AstcTextureAnalysis> AnalyzeAstcGuest(
    const ImageInfo& info, std::span<const u8> guest, std::optional<s32> only_level = {},
    bool scan_blocks = true, bool hash_blocks = true);

/// Where each level of a block-linear texture lies in its guest memory: layer L's level N is
/// level_sizes[N] bytes at L * layer_stride + level_offsets[N] (the layout AnalyzeAstcGuest reads).
struct GuestLevelLayout {
    std::vector<u64> level_offsets;
    std::vector<u64> level_sizes;
    u64 layer_stride = 0;
};
[[nodiscard]] GuestLevelLayout CalculateGuestLevelLayout(const ImageInfo& info);

/// Whether shaders report which texture array elements they read (on Vulkan): whenever textures
/// are exported, since only data some shader read since its last write is.
[[nodiscard]] bool ReadFeedbackEnabled();
/// EDEN_READ_FEEDBACK=1: read feedback counters in the log, and textures not exported for lack of
/// a read kept in a prevented/ folder.
[[nodiscard]] bool ReadFeedbackDiag();
/// EDEN_READ_FEEDBACK=all: as =1, and every reported view counts as read (checks the CPU side).
/// EDEN_READ_FEEDBACK=off: no read feedback (exports use the draws' views, for comparisons).
[[nodiscard]] bool ReadFeedbackAssumeRead();
/// EDEN_READ_FEEDBACK=late: as =1, and feedback shaders whose coverage the shader decides don't use
/// VK_AMD_shader_early_and_late_fragment_tests (they run late depth tests, as on GPUs without
/// it): measures what read feedback costs on those GPUs.
[[nodiscard]] bool ReadFeedbackWithoutEarlyAndLateTests();

/// Diagnostics (ReadFeedbackDiag): writes a texture as <dir>/<key>.astc (its block-linear guest
/// bytes) and <dir>/<key>.astc.json (the Eden ImageInfo to read them with), for inspection. Not
/// an export the converter reads (those are level sets, SaveAstcLevels).
void WriteAstcGuestExport(const ImageInfo& info, std::span<const u8> guest, u64 key,
                          const std::string& dir);

[[nodiscard]] boost::container::small_vector<BufferImageCopy, 16> FullDownloadCopies(
    const ImageInfo& info);

[[nodiscard]] Extent3D MipSize(Extent3D size, u32 level);

[[nodiscard]] Extent3D MipBlockSize(const ImageInfo& info, u32 level);

[[nodiscard]] boost::container::small_vector<SwizzleParameters, 16> FullUploadSwizzles(
    const ImageInfo& info);

void SwizzleImage(Tegra::MemoryManager& gpu_memory, GPUVAddr gpu_addr, const ImageInfo& info,
                  std::span<const BufferImageCopy> copies, std::span<const u8> memory,
                  Common::ScratchBuffer<u8>& tmp_buffer);

[[nodiscard]] bool IsBlockLinearSizeCompatible(const ImageInfo& new_info,
                                               const ImageInfo& overlap_info, u32 new_level,
                                               u32 overlap_level, bool strict_size) noexcept;

[[nodiscard]] bool IsPitchLinearSameSize(const ImageInfo& lhs, const ImageInfo& rhs,
                                         bool strict_size) noexcept;

/// A rectangle of texels, [x0, x1) x [y0, y1).
struct TexelRect {
    u32 x0;
    u32 y0;
    u32 x1;
    u32 y1;
};

/// The guest byte ranges of the swizzle blocks of a single-level, single-layer 2D block linear
/// image that the rectangles don't cover entirely (merged, ascending). nullopt for layouts this
/// doesn't handle.
[[nodiscard]] std::optional<std::vector<std::pair<u64, u64>>> UncoveredBlockRanges(
    const ImageInfo& info, std::span<const TexelRect> covered);

/// Whether the single-level 2D image `single` lays out its memory exactly as level `level` of
/// `image` does: same format and samples, the same block shape for that level and the same
/// number of blocks per row and column (sizes may differ by the padding inside the blocks).
[[nodiscard]] bool IsSameLayoutAsLevel(const ImageInfo& image, u32 level,
                                       const ImageInfo& single) noexcept;

[[nodiscard]] bool IsBlockLinearSizeCompatibleBPPRelaxed(const ImageInfo& lhs, const ImageInfo& rhs,
                                                         u32 lhs_level, u32 rhs_level) noexcept;

[[nodiscard]] std::optional<OverlapResult> ResolveOverlap(const ImageInfo& new_info,
                                                          GPUVAddr gpu_addr, VAddr cpu_addr,
                                                          const ImageBase& overlap,
                                                          bool strict_size, bool broken_views,
                                                          bool native_bgr);

[[nodiscard]] bool IsLayerStrideCompatible(const ImageInfo& lhs, const ImageInfo& rhs);

[[nodiscard]] std::optional<SubresourceBase> FindSubresource(const ImageInfo& candidate,
                                                             const ImageBase& image,
                                                             GPUVAddr candidate_addr,
                                                             RelaxedOptions options,
                                                             bool broken_views, bool native_bgr);

[[nodiscard]] bool IsSubresource(const ImageInfo& candidate, const ImageBase& image,
                                 GPUVAddr candidate_addr, RelaxedOptions options, bool broken_views,
                                 bool native_bgr);

[[nodiscard]] bool IsSubCopy(const ImageInfo& candidate, const ImageBase& image,
                             GPUVAddr candidate_addr);

void DeduceBlitImages(ImageInfo& dst_info, ImageInfo& src_info, const ImageBase* dst,
                      const ImageBase* src);

[[nodiscard]] u32 MapSizeBytes(const ImageBase& image);

} // namespace VideoCommon
