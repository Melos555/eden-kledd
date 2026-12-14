// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <memory>
#include <optional>
#include <utility>
#include <vector>
#include <boost/container/small_vector.hpp>

#include "common/common_funcs.h"
#include "common/common_types.h"
#include "video_core/texture_cache/image_info.h"
#include "video_core/texture_cache/image_view_info.h"
#include "video_core/texture_cache/types.h"

namespace VideoCommon {

enum class ImageFlagBits : u32 {
    AcceleratedUpload = 1 << 0, ///< Upload can be accelerated in the GPU
    Converted = 1 << 1,   ///< Guest format is not supported natively and it has to be converted
    CpuModified = 1 << 2, ///< Contents have been modified from the CPU
    GpuModified = 1 << 3, ///< Contents have been modified from the GPU
    Tracked = 1 << 4,     ///< Writes and reads are being hooked from the CPU JIT
    Strong = 1 << 5,      ///< Exists in the image table, the dimensions are can be trusted
    Registered = 1 << 6,  ///< True when the image is registered
    Picked = 1 << 7,      ///< Temporary flag to mark the image as picked
    Remapped = 1 << 8,    ///< Image has been remapped.
    Sparse = 1 << 9,      ///< Image has non continuous submemory.

    // Garbage Collection Flags
    BadOverlap = 1 << 10, ///< This image overlaps other but doesn't fit, has higher
                          ///< garbage collection priority
    Alias = 1 << 11,      ///< This image has aliases and has priority on garbage
                          ///< collection
    CostlyLoad = 1 << 12, ///< Protected from low-tier GC as it is costly to load back.

    // Rescaler
    Rescaled = 1 << 13,
    CheckingRescalable = 1 << 14,
    IsRescalable = 1 << 15,

    AsynchronousDecode = 1 << 16,
    IsDecoding = 1 << 17, ///< Is currently being decoded asynchronously.
    BcnCached = 1 << 18,  ///< ASTC replaced by a block-compressed copy from the BCn cache.
};
DECLARE_ENUM_FLAG_OPERATORS(ImageFlagBits)

struct ImageViewInfo;
struct BcnCacheEntry;

struct AliasedImage {
    std::vector<ImageCopy> copies;
    ImageId id;
};

struct NullImageParams {};

struct ImageBase {
    explicit ImageBase(const ImageInfo& info, GPUVAddr gpu_addr, VAddr cpu_addr);
    explicit ImageBase(const NullImageParams&);

    [[nodiscard]] std::optional<SubresourceBase> TryFindBase(GPUVAddr other_addr) const noexcept;

    [[nodiscard]] ImageViewId FindView(const ImageViewInfo& view_info) const noexcept;

    void InsertView(const ImageViewInfo& view_info, ImageViewId image_view_id);

    [[nodiscard]] bool IsSafeGpuCopy() const noexcept;

    [[nodiscard]] bool Overlaps(VAddr overlap_cpu_addr, size_t overlap_size) const noexcept {
        const VAddr overlap_end = overlap_cpu_addr + overlap_size;
        return cpu_addr < overlap_end && overlap_cpu_addr < cpu_addr_end;
    }

    [[nodiscard]] bool OverlapsGPU(GPUVAddr overlap_gpu_addr, size_t overlap_size) const noexcept {
        const VAddr overlap_end = overlap_gpu_addr + overlap_size;
        const GPUVAddr gpu_addr_end = gpu_addr + guest_size_bytes;
        return gpu_addr < overlap_end && overlap_gpu_addr < gpu_addr_end;
    }

    /// Whether a CPU write to [addr, addr + size) changes any of this image's texels. A layered
    /// image's guest range spans whole layer strides, but its layers may be smaller than the
    /// stride (an image of an array's small mips, say): the bytes between and after them belong
    /// to other data.
    [[nodiscard]] bool OverlapsTexels(VAddr addr, size_t size) const noexcept {
        const VAddr begin = (std::max)(addr, cpu_addr);
        const VAddr end = (std::min)(addr + size, cpu_addr + texels_extent_bytes);
        if (begin >= end) {
            return false;
        }
        const u64 offset = begin - cpu_addr;
        // In a layer, or a later layer begins before the write's end.
        return offset % texels_stride_bytes < texels_layer_bytes ||
               (offset / texels_stride_bytes + 1) * texels_stride_bytes < end - cpu_addr;
    }

    /// The levels (bit per level) whose texels the guest range [begin, end) overlaps; offsets
    /// from the image's GPU address. All levels when the layout doesn't tell them apart.
    [[nodiscard]] u32 LevelsOverlapping(u64 begin, u64 end) const noexcept;

    void CheckBadOverlapState();
    void CheckAliasState();

    bool HasScaled() const {
        return has_scaled;
    }

    ImageInfo info;
    /// The guest layout the image's data was last written in, when a render target of another
    /// size of the same surface drew into it (EDEN_SURFACE_MODEL): guest reads of its memory get
    /// that layout, as from that size's own image.
    std::optional<ImageInfo> written_layout;
    [[nodiscard]] const ImageInfo& DownloadLayout() const noexcept {
        return written_layout ? *written_layout : info;
    }

    u32 guest_size_bytes = 0;
    /// Where the texels are in the guest range: layers of texels_layer_bytes every
    /// texels_stride_bytes, up to texels_extent_bytes (the end of the last layer).
    u32 texels_layer_bytes = 0;
    u32 texels_stride_bytes = 1;
    u32 texels_extent_bytes = 0;
    u32 unswizzled_size_bytes = 0;
    u32 converted_size_bytes = 0;
    u32 scale_rating = 0;
    u64 scale_tick = 0;
    bool has_scaled = false;
    /// The frame the image was last used (registered or prepared).
    u64 last_use_tick = 0;
    /// BCn cache replacement in use (BcnCached images), whether its data was uploaded, and
    /// whether the guest data changed to something the cache doesn't have.
    std::shared_ptr<const BcnCacheEntry> bcn;
    /// Per level: 0 = black placeholder (the guest hasn't streamed it), 1 = uploaded from the
    /// cache while the guest is still writing it, 2 = confirmed equal to the guest's data.
    std::vector<u8> bcn_levels;
    bool bcn_uploaded = false;
    /// Set by the fill workers when the BCn data couldn't be read (the image then holds zeros):
    /// the image is replaced by the guest's own on its next use.
    std::shared_ptr<std::atomic<bool>> bcn_fill_failed;
    /// The levels whose guest data is known to equal the BCn entry's: [first, end). The others
    /// hold the entry's data but nothing samples them (no view of the game's reaches them).
    u32 bcn_verified_first = 0;
    u32 bcn_verified_end = 0;
    /// Set when the image no longer fits its guest data's BCn cache status (a BCn image whose data
    /// changed, an ASTC image whose data became a cached texture): it's replaced on its next use.
    bool bcn_replace = false;
    /// Whether the image's contents were uploaded since it was made: only later refreshes (the
    /// guest rewrote it) can make an ASTC image a cached texture.
    bool contents_uploaded = false;
    /// Whether a recorded command uses the image yet (prepared for a draw, a copy...): until then
    /// no submitted work can, which lets a sparse image's first binds skip waiting for it.
    bool used_by_commands = false;
    /// The garbage collector downloads it before removing it, and waits for the GPU first
    /// (TextureCache::pending_evictions): until then it stays registered and usable.
    bool eviction_pending = false;
    /// Its contents (and modification_tick) were last copied from an alias, not written: of
    /// images with the same tick, guest memory gets the writer's layout (DownloadMemory).
    bool alias_synced = false;
    /// The next full upload copies the guest's block-linear data as it is and the GPU unswizzles
    /// it, in command order before any use (TextureCache::UploadImageContents).
    bool unswizzle_on_gpu = false;
    /// The mip levels the guest's texture headers have let draws sample: [first, end). A game
    /// streaming mips leaves levels it hasn't loaded yet out of its headers' level range.
    u8 header_levels_first = 0xFF;
    u8 header_levels_end = 0;
    /// Each level a draw has sampled since the guest last wrote the image's texels: once all
    /// are, the guest is using this data, not still loading it.
    u32 levels_sampled_since_write = 0;
    /// EDEN_READ_FEEDBACK: the levels a shader actually read since the last write (views from
    /// texture arrays count once the GPU reports the read), the texture cache's access order of
    /// that write, and the image's creation serial (identifies it in late GPU reports).
    u32 levels_read_since_write = 0;
    /// Its guest data is an ASTC export candidate (not exported or found in the BCn cache yet):
    /// only then can a shader's read report change anything, so only then do draws ask for one.
    bool export_pending = false;
    /// The access order of the guest's last write to any of its levels, and per level.
    u64 last_write_seq = 0;
    std::array<u64, MAX_MIP_LEVELS> level_write_seq{};
    u64 serial = 0;
    /// Its slot in the texture cache (TextureCache::image_states).
    u32 slot_index = ~0U;
    /// What the image counts for in the texture cache's memory total (its resident memory for a
    /// sparse resident image).
    u64 accounted_bytes = 0;
    /// The image is CPU-modified only because these byte ranges (from gpu_addr, half-open) were
    /// written or (un)mapped, so a refresh can upload just them. Sparse images only.
    bool partial_refresh = false;
    std::vector<std::pair<u64, u64>> partial_ranges;
    /// Pages (sorted) this image stopped tracking after their first write, so the guest's
    /// following writes to them run at full speed; tracked again on refresh or untrack.
    std::vector<DAddr> released_pages;
    /// GPU pages of this sparse image were (un)mapped since its CPU page views were built.
    bool sparse_mapping_stale = false;

    size_t channel = 0;

    ImageFlagBits flags = ImageFlagBits::CpuModified;
    /// Sampled by a draw while bound as one of its color targets: kept uncompressed (Vulkan:
    /// storage usage, as before storage usage was added on demand), since a compressed target
    /// read while it is rendered shows block-sized garbage (AMD DCC: TOTK).
    bool read_while_attached = false;

    GPUVAddr gpu_addr = 0;
    VAddr cpu_addr = 0;
    VAddr cpu_addr_end = 0;

    u64 modification_tick = 0;
    /// Host command submission (Vulkan scheduler tick) the last GPU write to this image was
    /// recorded in: draws and other modifications, uploads, copies into it. A readback of an image
    /// whose writes are all in submitted work needn't submit the work recorded since
    /// (TextureCache::DownloadMemory).
    u64 write_submission = 0;
    /// Which kind of write set write_submission (diagnostics).
    const char* last_writer = "none";
    /// What last wrote the image on the GPU (diagnostics: TextureCache::WriteSource).
    u8 last_write_source = 0;
    size_t lru_index = SIZE_MAX;

    std::array<u32, MAX_MIP_LEVELS> mip_level_offsets{};

    std::vector<ImageViewInfo> image_view_infos;
    std::vector<ImageViewId> image_view_ids;

    boost::container::small_vector<u32, 16> slice_offsets;
    boost::container::small_vector<SubresourceBase, 16> slice_subresources;

    std::vector<AliasedImage> aliased_images;
    std::vector<ImageId> overlapping_images;
    ImageMapId map_view_id{};
};

struct ImageMapView {
    explicit ImageMapView(GPUVAddr gpu_addr, VAddr cpu_addr, size_t size, ImageId image_id);

    [[nodiscard]] bool Overlaps(VAddr overlap_cpu_addr, size_t overlap_size) const noexcept {
        const VAddr overlap_end = overlap_cpu_addr + overlap_size;
        const VAddr cpu_addr_end = cpu_addr + size;
        return cpu_addr < overlap_end && overlap_cpu_addr < cpu_addr_end;
    }

    [[nodiscard]] bool OverlapsGPU(GPUVAddr overlap_gpu_addr, size_t overlap_size) const noexcept {
        const GPUVAddr overlap_end = overlap_gpu_addr + overlap_size;
        const GPUVAddr gpu_addr_end = gpu_addr + size;
        return gpu_addr < overlap_end && overlap_gpu_addr < gpu_addr_end;
    }

    GPUVAddr gpu_addr;
    VAddr cpu_addr;
    size_t size;
    ImageId image_id;
    bool picked{};
};

struct ImageAllocBase {
    std::vector<ImageId> images;
};

/// With same_surface, the two are sizes of one guest surface (same address and format, single
/// 2D level and layer, EDEN_SURFACE_MODEL): aliased texel for texel from (0, 0) whatever their
/// layouts.
bool AddImageAlias(ImageBase& lhs, ImageBase& rhs, ImageId lhs_id, ImageId rhs_id,
                   bool same_surface = false);
/// Whether two images are sizes of one guest surface in that sense.
/// One host image per guest surface (the surface model): requested unless EDEN_SURFACE_MODEL=0.
[[nodiscard]] bool IsSurfaceModelRequested();
/// Active: requested, and the renderer supports it (set by the Vulkan texture cache runtime when
/// its shaders can read parts of larger images; other renderers keep it off).
void SetSurfaceModelActive(bool active);
[[nodiscard]] bool IsSurfaceModelActive();
/// Surface model: the image shapes a surface's sizes can share (IsSameSurface).
[[nodiscard]] bool IsSurfaceShape(const ImageInfo& info);
[[nodiscard]] bool IsSameSurface(const ImageBase& lhs, const ImageBase& rhs);
/// Whether a surface's sizes may have these formats: equal, or views of each other with the same
/// bytes per texel block and kind.
[[nodiscard]] bool IsSameSurfaceFormat(PixelFormat lhs, PixelFormat rhs);

} // namespace VideoCommon
