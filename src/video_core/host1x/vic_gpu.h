// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <array>
#include <memory>
#include <optional>
#include <span>
#include <vector>
#include "common/common_types.h"

namespace FFmpeg {
class Frame;
}
namespace Tegra::Host1x {
struct ConfigStruct;
struct VicRegisters;
struct Pixel;
using VicFrames = std::array<std::shared_ptr<const FFmpeg::Frame>, 8>;

struct VicGpuParams {
    u32 width, height, y_stride, uv_stride;
    u32 u_offset, v_offset, planar, alpha;
    std::array<s32, 4> matrix0, matrix1, matrix2;
    u32 shift, clamp_low, clamp_high, flags;
    u32 src_x, src_y, dst_x, dst_y;
    u32 work_width, work_height, input_width, input_height;
};
static_assert(sizeof(VicGpuParams) == 128);

struct VicGpuState {};

struct VicGpuSlot {
    VicGpuParams params{};
    VicGpuParams read_params{};
    u64 raw_read_pixels{};
    std::shared_ptr<const FFmpeg::Frame> frame;
};

struct VicGpuTarget {
    DAddr address{};
    u64 size{};
    u32 width{}, height{}, pitch{}, components{};
};

struct VicGpuJob {
    VicGpuParams params{};
    std::shared_ptr<const FFmpeg::Frame> frame;
    std::vector<VicGpuSlot> stages;
    std::vector<VicGpuTarget> targets;
    std::shared_ptr<VicGpuState> state;
    std::vector<u8> initial_surface;
    std::vector<u8> initial_slot;
    bool clear_surface{};
    bool needs_previous{};
    bool chroma_odd_rows{};
    DAddr output_address{};
    u64 output_size{};
    u32 block_height{};
    u32 output_pitch{};
    bool block_linear{};
    // Diagnostic only: the CPU reference result, in packed guest channel order.
    std::vector<u8> reference;
};

std::optional<VicGpuJob> MakeVicGpuJob(const ConfigStruct& config, const VicFrames& frames,
                                       DAddr output_address, const char*& reason, DAddr chroma_address = 0, bool clear_surface = false);
void CaptureVicJob(const ConfigStruct& config, const VicRegisters& regs, const VicFrames& frames,
                   std::span<const Pixel> reference, std::span<const u8> initial_surface = {}, std::span<const u8> initial_slot = {});
bool VicCaptureEnabled();
} // namespace Tegra::Host1x
