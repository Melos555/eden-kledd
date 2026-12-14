// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>

#include <vector>

#include "common/common_types.h"
#include "shader_recompiler/backend/bindings.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/runtime_info.h"

namespace Shader::Backend::SPIRV {

constexpr u32 NUM_TEXTURE_SCALING_WORDS = 4;
constexpr u32 NUM_IMAGE_SCALING_WORDS = 2;
constexpr u32 NUM_TEXTURE_AND_IMAGE_SCALING_WORDS =
    NUM_TEXTURE_SCALING_WORDS + NUM_IMAGE_SCALING_WORDS;

struct RescalingLayout {
    alignas(16) std::array<u32, NUM_TEXTURE_SCALING_WORDS> rescaling_textures;
    alignas(16) std::array<u32, NUM_IMAGE_SCALING_WORDS> rescaling_images;
    u32 down_factor;
};
struct RenderAreaLayout {
    std::array<f32, 4> render_area;
};
constexpr u32 RESCALING_LAYOUT_WORDS_OFFSET = offsetof(RescalingLayout, rescaling_textures);
constexpr u32 RESCALING_LAYOUT_DOWN_FACTOR_OFFSET = offsetof(RescalingLayout, down_factor);
constexpr u32 RENDERAREA_LAYOUT_OFFSET = offsetof(RenderAreaLayout, render_area);

/// Texture array limits: one u32 per limited array of a graphics pipeline, after the rescaling
/// and render area push constants. A draw pushes the last element of each array whose handle it
/// can read (later elements lie past the end of the bound constant buffer and read handle 0,
/// like the last one does), and the shader clamps its array index to it. The descriptors after
/// it then are never accessed and need not be written.
constexpr u32 TEXTURE_ARRAY_LIMITS_OFFSET =
    static_cast<u32>(sizeof(RescalingLayout) + sizeof(RenderAreaLayout));
constexpr u32 MAX_TEXTURE_ARRAY_LIMITS = 16;

/// GPU texture table (Profile::gpu_texture_table). Its descriptor set, and the push constant word
/// with the offset (in words) of the slot map version a draw reads, after the array limits.
/// A table array's limit word holds how many of its elements have a handle in the constant
/// buffer (later ones read handle 0) and TEXTURE_TABLE_VIA_HEADER_INDEX when sampler handles are
/// the texture header index.
constexpr u32 TEXTURE_TABLE_SET = 1;
constexpr u32 TEXTURE_TABLE_MAP_OFFSET =
    TEXTURE_ARRAY_LIMITS_OFFSET + MAX_TEXTURE_ARRAY_LIMITS * static_cast<u32>(sizeof(u32));
constexpr u32 TEXTURE_TABLE_VIA_HEADER_INDEX = 1U << 31;
/// Surface model: the first words of the slot map buffer hold each image slot's logical size
/// (width | height << 16, scaled as the slot's view is; 0 for a view of the whole image).
constexpr u32 TEXTURE_TABLE_LOGICAL_WORDS = 4096;

/// Surface model (Profile::surface_logical): after the texture table word, one bit per texture
/// and image descriptor (numbered and laid out as the rescaling bits) telling whether it is bound
/// as the top-left part of a larger image, then the logical sizes (width | height << 16) of
/// those, textures first, in descriptor order. Single 2D textures of graphics stages
/// (IsSurfaceLogicalTexture) and single 2D storage images (IsSurfaceLogicalImage) can be.
constexpr u32 SURFACE_LOGICAL_OFFSET =
    TEXTURE_TABLE_MAP_OFFSET + static_cast<u32>(sizeof(u32));
constexpr u32 MAX_SURFACE_LOGICAL_TEXTURES = 16;
constexpr u32 SURFACE_LOGICAL_SIZE =
    (NUM_TEXTURE_AND_IMAGE_SCALING_WORDS + MAX_SURFACE_LOGICAL_TEXTURES) *
    static_cast<u32>(sizeof(u32));

/// Texture types that can be the top-left part of a larger image: 2D, a single-layer 2D array
/// (the layer coordinate is kept) and 3D (z kept; surfaces change size in x and y).
[[nodiscard]] inline bool IsSurfaceLogicalType(TextureType type) noexcept {
    return type == TextureType::Color2D || type == TextureType::ColorArray2D ||
           type == TextureType::Color3D;
}
[[nodiscard]] inline bool IsSurfaceLogicalTexture(const TextureDescriptor& desc) noexcept {
    return desc.count == 1 && !desc.gpu_table && !desc.is_multisample &&
           IsSurfaceLogicalType(desc.type);
}
/// A storage image read and written by integer coordinates: as part of a larger image, those past
/// its logical size are made out of bounds of the image (the device's out-of-bounds behavior, as
/// for an image of its own size).
[[nodiscard]] inline bool IsSurfaceLogicalImage(const ImageDescriptor& desc) noexcept {
    return desc.count == 1 && IsSurfaceLogicalType(desc.type);
}
[[nodiscard]] inline bool UsesSurfaceLogical(const Profile& profile, const Info& info,
                                             Stage stage) noexcept {
    return profile.surface_logical &&
           ((stage != Stage::Compute &&
             std::ranges::any_of(info.texture_descriptors, IsSurfaceLogicalTexture)) ||
            std::ranges::any_of(info.image_descriptors, IsSurfaceLogicalImage));
}
/// Slot map version layout, in u32 words from its offset: the largest texture and sampler header
/// index, the entries of indices past them, where the sampler page directory starts, then the
/// texture page directory. Directories hold the word offsets of pages of TEXTURE_TABLE_PAGE_SIZE
/// entries. Texture entries: image slot | sampler class << 16 | rescaled << 20. Sampler
/// entries: the first sampler slot of the sampler (classes follow it).
enum TextureTableMapWord : u32 {
    TEXTURE_TABLE_MAP_TEXTURE_LIMIT,
    TEXTURE_TABLE_MAP_SAMPLER_LIMIT,
    TEXTURE_TABLE_MAP_NULL_TEXTURE,
    TEXTURE_TABLE_MAP_NULL_SAMPLER,
    TEXTURE_TABLE_MAP_SAMPLER_DIRECTORY,
    TEXTURE_TABLE_MAP_TEXTURE_DIRECTORY,
};
constexpr u32 TEXTURE_TABLE_PAGE_SHIFT = 6;
constexpr u32 TEXTURE_TABLE_PAGE_SIZE = 1U << TEXTURE_TABLE_PAGE_SHIFT;
constexpr u32 TEXTURE_TABLE_ENTRY_SLOT_MASK = 0xffff;
constexpr u32 TEXTURE_TABLE_ENTRY_CLASS_SHIFT = 16;
constexpr u32 TEXTURE_TABLE_ENTRY_CLASS_MASK = 0xf;
constexpr u32 TEXTURE_TABLE_ENTRY_RESCALED = 1U << 20;

/// Whether the texture arrays of a stage get limits: graphics stages without the render area
/// push constant (a separate push constant block), on profiles that enable them. Stages are
/// numbered in pipeline order and their arrays (descriptors with count > 1, in order) take the
/// next limit slot while slots remain, through Bindings::texture_array_limit.
[[nodiscard]] constexpr bool TextureArrayLimitsEnabled(const Profile& profile, const Info& info,
                                                       bool is_compute) {
    return profile.max_texture_array_limits > 0 && !is_compute && !info.uses_render_area;
}

/// Marks the texture arrays of a stage that are read through the GPU texture table
/// (TextureDescriptor::gpu_table) and makes the stage declare the constant buffers holding their
/// handles. Called before the stage is emitted; `limit_slot` is the pipeline's next texture
/// array limit slot then (Bindings::texture_array_limit): table arrays need one.
void MarkTextureTableArrays(const Profile& profile, Info& info, bool is_compute, u32 limit_slot);

[[nodiscard]] std::vector<u32> EmitSPIRV(const Profile& profile, const RuntimeInfo& runtime_info, IR::Program& program, Bindings& bindings);
[[nodiscard]] inline std::vector<u32> EmitSPIRV(const Profile& profile, IR::Program& program) {
    Bindings binding;
    return EmitSPIRV(profile, {}, program, binding);
}

} // namespace Shader::Backend::SPIRV
