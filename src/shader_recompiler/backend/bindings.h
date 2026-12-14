// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "common/common_types.h"

namespace Shader::Backend {

struct Bindings {
    u32 unified{};
    u32 uniform_buffer{};
    u32 storage_buffer{};
    u32 texture{};
    u32 image{};
    u32 texture_scaling_index{};
    u32 image_scaling_index{};
    /// Texture arrays given a push constant limit so far (Profile::max_texture_array_limits).
    u32 texture_array_limit{};
    /// Descriptor set of the stage's descriptors (the texture table keeps its own set).
    u32 descriptor_set{};
};

/// Descriptor set of a pipeline's fragment stage when each part of a graphics pipeline has its own
/// sets (for pipeline libraries): pre-rasterization stages keep set 0, the texture table set 1.
inline constexpr u32 FRAGMENT_PART_DESCRIPTOR_SET = 2;

/// Starts the fragment part's own descriptor set: its bindings number from 0 again. The rescaling
/// and texture array limit counters continue, as they index push constant data the stages share.
inline void StartFragmentDescriptorPart(Bindings& bindings) noexcept {
    bindings.unified = 0;
    bindings.uniform_buffer = 0;
    bindings.storage_buffer = 0;
    bindings.texture = 0;
    bindings.image = 0;
    bindings.descriptor_set = FRAGMENT_PART_DESCRIPTOR_SET;
}

} // namespace Shader::Backend
