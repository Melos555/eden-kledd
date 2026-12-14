// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <memory>
#include <utility>

#include "common/common_funcs.h"
#include "video_core/surface.h"
#include "video_core/texture_cache/types.h"

namespace VideoCommon {

using VideoCore::Surface::PixelFormat;

struct ImageViewInfo;
struct ImageInfo;

struct NullImageViewParams {};

enum class ImageViewFlagBits : u16 {
    PreemtiveDownload = 1 << 0,
    Strong = 1 << 1,
    Slice = 1 << 2,
    /// Surface model: a texture view whose image was decided by the largest GPU-written image of
    /// the surface at the time (its own image, or a logical view of a larger one): dropped when
    /// a larger image of the surface is drawn into (DropSurfaceOwnViews), to be decided again.
    SurfaceOwn = 1 << 3,
};
DECLARE_ENUM_FLAG_OPERATORS(ImageViewFlagBits)

struct ImageViewBase {
    explicit ImageViewBase(const ImageViewInfo& info, const ImageInfo& image_info, ImageId image_id,
                           GPUVAddr addr);
    explicit ImageViewBase(const ImageInfo& info, const ImageViewInfo& view_info, GPUVAddr addr);
    explicit ImageViewBase(const NullImageViewParams&);

    [[nodiscard]] bool IsBuffer() const noexcept {
        return type == ImageViewType::Buffer;
    }

    [[nodiscard]] bool SupportsAnisotropy() const noexcept;

    ImageId image_id{};
    GPUVAddr gpu_addr = 0;
    PixelFormat format{};
    ImageViewType type{};
    SubresourceRange range;
    Extent3D size{0, 0, 0};
    /// Surface model: the logical size of a view of the top-left part of a larger image
    /// (width | height << 16), 0 otherwise. Such views are of single 2D textures only.
    u32 logical_size = 0;
    /// For such views: the texture's own image info and view info, to make an image of its own
    /// for users that can't read the part (TextureCache::ExactImageView).
    std::shared_ptr<const std::pair<ImageInfo, ImageViewInfo>> logical_source;
    ImageViewFlagBits flags{};

    u64 invalidation_tick = 0;
    u64 modification_tick = 0;
};

} // namespace VideoCommon
