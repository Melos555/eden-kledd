// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <span>
#include <string_view>
#include "common/common_types.h"

namespace VideoCommon { struct ImageBase; }
namespace VideoCore::VicDiag {
bool Enabled();
void RegisterOutput(DAddr address, u64 size);
void ImageEvent(std::string_view event, const VideoCommon::ImageBase& image,
                DAddr address = 0, u64 size = 0);
bool CaptureEnabled();
void CaptureFrame(std::span<const u8> bgra, u32 width, u32 height);
}
