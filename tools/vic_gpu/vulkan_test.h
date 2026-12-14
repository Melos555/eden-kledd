// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "video_core/host1x/vic_gpu.h"
#include <span>
#include <string>
#include <vector>
struct VicShaderResult {
    std::vector<u8> rgba;
    std::vector<u8> surface;
    std::vector<u8> slot;
};
VicShaderResult RunVicShader(const std::string& shader, const Tegra::Host1x::VicGpuJob& job);
