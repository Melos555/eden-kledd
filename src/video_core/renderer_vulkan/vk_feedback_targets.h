// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>

#include "common/common_types.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

/// Color targets of a render pass sampled while rendered (VK_EXT_attachment_feedback_loop_layout):
/// the whole of each image is in the feedback loop layout during the pass, so every descriptor of
/// it can name that layout.
struct FeedbackTargets {
    u32 mask = 0; ///< render target slots
    u32 count = 0;
    std::array<VkImage, 8> images{};
    std::array<VkImageSubresourceRange, 8> ranges{}; ///< every subresource of the image
};

} // namespace Vulkan
