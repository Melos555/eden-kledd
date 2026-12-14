// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include "common/alignment.h"
#include "common/logging.h"
#include "video_core/host1x/vic.h"
#include "video_core/host1x/vic_gpu.h"
#include "video_core/textures/decoders.h"

namespace Tegra::Host1x {
std::optional<VicGpuJob> MakeVicGpuJob(const ConfigStruct& c, const VicFrames& frames,
                                       DAddr output_address, const char*& reason,
                                       DAddr chroma_address, bool clear_surface) {
    const auto reject = [&](const char* why) -> std::optional<VicGpuJob> {
        reason = why;
        return std::nullopt;
    };
    const auto& o = c.output_surface_config;
    const u32 width = o.out_surface_width + 1, height = o.out_surface_height + 1;
    const auto format = o.out_pixel_format.Value();
    const bool nv12 = format == VideoPixelFormat::Y8__V8U8_N420;
    if (!nv12 && format != VideoPixelFormat::A8B8G8R8 && format != VideoPixelFormat::X8B8G8R8 &&
        format != VideoPixelFormat::A8R8G8B8)
        return reject("output format not implemented by GPU writer");
    const u32 output_width = o.out_luma_width + 1, output_height = o.out_luma_height + 1;
    if (output_width > width || output_height > height)
        return reject("uninitialized output padding or tiled row alignment");
    if (nv12 && (output_width % 2 != 0 || o.out_chroma_width + 1 != output_width / 2 ||
                 o.out_chroma_height + 1 != (output_height + 1) / 2 || chroma_address == 0))
        return reject("NV12 chroma extent or mapping");
    if (o.out_block_kind != BlkKind::Pitch && o.out_block_kind != BlkKind::Generic_16Bx2)
        return reject("output layout not implemented by CPU VIC");
    if (o.out_block_height > 5)
        return reject("output block height");
    if (c.output_config.output_flip_x || c.output_config.output_flip_y ||
        c.output_config.output_transpose || c.out_color_matrix.matrix_enable)
        return reject("output transform not implemented by CPU VIC");
    VicGpuJob job;
    job.clear_surface = clear_surface;
    const auto endpoint = [](u64 raw) {
        const u32 value = static_cast<u32>(raw);
        return value + u32(value != 0);
    };
    for (size_t i = 0; i < frames.size(); ++i) {
        const auto& s = c.slot_structs[i];
        if (!s.config.slot_enable || !frames[i])
            continue;
        const auto& f = *frames[i];
        const auto field = s.config.frame_format.Value();
        const bool interlaced =
            field == DxvhadFrameFormat::TopField || field == DxvhadFrameFormat::BottomField;
        if (field != DxvhadFrameFormat::Progressive && !interlaced)
            return reject("frame format not implemented by CPU VIC");
        if (s.config.denoise || s.config.advanced_denoise || s.config.degamma_mode ||
            s.config.decompress_enable || s.gamut_matrix.matrix_enable)
            return reject("slot processing not implemented by CPU VIC");
        const u32 input_width = s.surface_config.slot_surface_width + 1;
        const u32 input_height = (s.surface_config.slot_surface_height + 1) * (interlaced ? 2 : 1);
        if (f.GetWidth() <= 0 || f.GetHeight() <= 0)
            return reject("invalid decoded extent");
        const u32 read_width = (std::min)(input_width, u32(f.GetWidth()));
        const u32 read_height = (std::min)(input_height, u32(f.GetHeight()));
        const bool planar = f.GetPixelFormat() == AV_PIX_FMT_YUV420P;
        if (!planar && f.GetPixelFormat() != AV_PIX_FMT_NV12)
            return reject("input format not implemented by CPU VIC");
        if (interlaced && planar) {
            const auto mode = s.config.deinterlace_mode.Value();
            if (mode != DxvhadDeinterlaceModePrivate::Weave &&
                mode != DxvhadDeinterlaceModePrivate::BobField &&
                mode != DxvhadDeinterlaceModePrivate::Disi1)
                return reject("deinterlace mode not implemented by CPU VIC");
            // CPU Bob copies complete row pairs, including raw tails in the other row.
            if (u32(f.GetHeight()) > input_height ||
                (field == DxvhadFrameFormat::BottomField && f.GetHeight() % 2 != 0))
                return reject("CPU Bob reads outside the configured or decoded surface");
        }
        const u32 uv_stride = planar ? (read_width + 1) / 2 : 2 * ((read_width + 1) / 2);
        if (!f.IsHardwareDecoded() && (std::abs(s64(f.GetStride(0))) < read_width ||
                                       std::abs(s64(f.GetStride(1))) < uv_stride ||
                                       (planar && std::abs(s64(f.GetStride(2))) < uv_stride)))
            return reject("plane stride");
        const u32 rect_left =
            (std::max)(endpoint(c.output_config.target_rect_left), endpoint(s.config.dest_rect_left));
        const u32 rect_right = (std::min)(endpoint(c.output_config.target_rect_right),
                                        endpoint(s.config.dest_rect_right));
        const u32 rect_top =
            (std::max)(endpoint(c.output_config.target_rect_top), endpoint(s.config.dest_rect_top));
        const u32 rect_bottom = (std::min)(endpoint(c.output_config.target_rect_bottom),
                                         endpoint(s.config.dest_rect_bottom));
        const u32 left = (std::max)(endpoint(s.config.source_rect_left), rect_left);
        const u32 right = (std::min)({endpoint(s.config.source_rect_right), rect_right, width});
        const u32 top = (std::max)(endpoint(s.config.source_rect_top), rect_top);
        const u32 bottom = (std::min)({endpoint(s.config.source_rect_bottom), rect_bottom, height});
        if (right < left || bottom < top || rect_right < rect_left)
            return reject("invalid CPU blend rectangle");
        VicGpuSlot stage;
        stage.frame = frames[i];
        auto& p = stage.params;
        p.width = width;
        p.height = height;
        p.input_width = input_width;
        p.input_height = input_height;
        p.y_stride = read_width;
        p.uv_stride = uv_stride;
        p.u_offset = Common::AlignUp(read_width * read_height, 4U);
        p.v_offset = planar ? p.u_offset + uv_stride * ((read_height + 1) / 2) : p.u_offset;
        p.planar = u32(planar) | (interlaced && planar ? 2U : 0U) |
                   (field == DxvhadFrameFormat::BottomField ? 4U : 0U);
        p.alpha = u32(s.config.planar_alpha.Value());
        p.src_x = s.color_matrix.matrix_enable ? 2 * left : left;
        p.src_y = top;
        p.dst_x = s.color_matrix.matrix_enable ? rect_left + left : rect_left;
        p.dst_y = top;
        p.work_width = s.color_matrix.matrix_enable
                           ? right - left
                           : (std::min)(right - left, rect_right - rect_left);
        p.work_height = bottom - top;
        if (p.work_width && p.work_height) {
            stage.raw_read_pixels =
                u64(p.src_y + p.work_height - 1) * input_width + p.src_x + p.work_width;
            const u64 output_end =
                u64(p.dst_y + p.work_height - 1) * width + p.dst_x + p.work_width;
            if (output_end > u64(width) * height)
                return reject("CPU blend rectangle exceeds the output allocation");
        }
        if (s.color_matrix.matrix_enable) {
            const auto& m = s.color_matrix;
            p.matrix0 = {s32(m.matrix_coeff00.Value()), s32(m.matrix_coeff01.Value()),
                         s32(m.matrix_coeff02.Value()), s32(m.matrix_coeff03.Value())};
            p.matrix1 = {s32(m.matrix_coeff10.Value()), s32(m.matrix_coeff11.Value()),
                         s32(m.matrix_coeff12.Value()), s32(m.matrix_coeff13.Value())};
            p.matrix2 = {s32(m.matrix_coeff20.Value()), s32(m.matrix_coeff21.Value()),
                         s32(m.matrix_coeff22.Value()), s32(m.matrix_coeff23.Value())};
        }
        p.shift = u32(s.color_matrix.matrix_r_shift.Value());
        p.clamp_low = u32(s.config.soft_clamp_low.Value());
        p.clamp_high = u32(s.config.soft_clamp_high.Value());
        if (p.clamp_low > p.clamp_high)
            return reject("invalid clamp interval");
        p.flags = (s.color_matrix.matrix_enable ? 1U : 0U) |
                  (format == VideoPixelFormat::A8R8G8B8 ? 2U : 0U);
        stage.read_params = p;
        stage.read_params.flags = 128;
        stage.read_params.input_height = read_height;
        stage.read_params.work_width = interlaced && planar ? input_width : read_width;
        stage.read_params.work_height = interlaced && planar ? (read_height + 1) / 2 : read_height;
        p.flags |= 256;
        job.stages.push_back(std::move(stage));
    }
    if (output_address == 0)
        return reject("output mapping");
    if (!job.stages.empty()) {
        job.params = job.stages.back().params;
        job.frame = job.stages.back().frame;
    } else {
        job.params.width = width;
        job.params.height = height;
        job.params.flags = format == VideoPixelFormat::A8R8G8B8 ? 2U : 0U;
    }
    // Check the union of slot rectangles without allocating a per-pixel coverage bitmap.
    std::vector<u32> rows{0, height};
    for (const auto& stage : job.stages) {
        rows.push_back(stage.params.dst_y);
        rows.push_back(stage.params.dst_y + stage.params.work_height);
    }
    std::sort(rows.begin(), rows.end());
    for (size_t row = 1; row < rows.size(); ++row) {
        if (rows[row] == rows[row - 1])
            continue;
        std::vector<std::pair<u32, u32>> spans;
        for (const auto& stage : job.stages) {
            const auto& p = stage.params;
            if (p.dst_y <= rows[row - 1] && p.dst_y + p.work_height >= rows[row])
                spans.emplace_back(p.dst_x, p.dst_x + p.work_width);
        }
        std::sort(spans.begin(), spans.end());
        u32 end = 0;
        for (const auto& [begin, limit] : spans) {
            if (begin > end)
                break;
            end = (std::max)(end, limit);
        }
        job.needs_previous |= end < width;
    }
    if (clear_surface)
        job.needs_previous = false;
    job.output_address = output_address;
    job.block_linear = o.out_block_kind == BlkKind::Generic_16Bx2;
    job.block_height = u32(o.out_block_height.Value());
    job.output_pitch = Common::AlignUp(width * 4, 16U);
    const auto target = [&](DAddr address, u32 w, u32 h, u32 components) {
        const u32 pitch = Common::AlignUp(w * components, 16U);
        const u64 size = job.block_linear ? Texture::CalculateSize(true, components, w, h, 1,
                                                                   job.block_height, 0)
                                          : u64(pitch) * h;
        return VicGpuTarget{address, size, w, h, pitch, components};
    };
    job.targets.push_back(target(output_address, output_width, output_height, nv12 ? 1 : 4));
    if (nv12) {
        job.targets.push_back(target(chroma_address, output_width / 2, (output_height + 1) / 2, 2));
        if (job.targets[0].address < job.targets[1].address + job.targets[1].size &&
            job.targets[1].address < job.targets[0].address + job.targets[0].size)
            return reject("overlapping NV12 output planes");
        job.chroma_odd_rows = !VicSoftware::NV12UsesEvenChromaRows(output_width);
    }
    job.output_size = job.targets[0].size;
    job.output_pitch = job.targets[0].pitch;
    reason = "supported";
    return job;
}

bool VicCaptureEnabled() {
    static const bool enabled = std::getenv("EDEN_VIC_CAPTURE") != nullptr;
    if (!enabled)
        return false;
    const char* trigger = std::getenv("EDEN_VIC_CAPTURE_TRIGGER");
    std::error_code ec;
    return !trigger || std::filesystem::exists(
                           std::filesystem::path(reinterpret_cast<const char8_t*>(trigger)), ec);
}

void CaptureVicJob(const ConfigStruct& config, const VicRegisters& regs, const VicFrames& frames,
                   std::span<const Pixel> reference, std::span<const u8> initial_surface,
                   std::span<const u8> initial_slot) {
    const char* destination = std::getenv("EDEN_VIC_CAPTURE");
    if (!destination || !*destination)
        return;
    static std::atomic<u64> sequence{};
    static const u64 limit = [] {
        const char* s = std::getenv("EDEN_VIC_CAPTURE_LIMIT");
        return s ? std::strtoull(s, nullptr, 10) : 64ULL;
    }();
    const u64 number = sequence.fetch_add(1);
    if (number >= limit)
        return;
    try {
        const auto dir = std::filesystem::path(reinterpret_cast<const char8_t*>(destination)) /
                         std::format("job-{:06}", number);
        if (!std::filesystem::create_directories(dir)) {
            LOG_ERROR(HW_GPU, "VIC capture refuses to overwrite {}", dir.string());
            return;
        }
        const auto write = [&](const std::string& name, const void* data, size_t size) {
            std::ofstream file(dir / name, std::ios::binary);
            file.exceptions(std::ios::badbit | std::ios::failbit);
            file.write(static_cast<const char*>(data), size);
        };
        write("config.bin", &config, sizeof(config));
        write("registers.bin", &regs, sizeof(regs));
        write("reference.rgba10", reference.data(), reference.size_bytes());
        if (!initial_surface.empty())
            write("initial.rgba10", initial_surface.data(), initial_surface.size());
        if (!initial_slot.empty())
            write("initial-slot.rgba10", initial_slot.data(), initial_slot.size());
        std::string manifest = "VIC_CAPTURE_1\n";
        for (size_t i = 0; i < frames.size(); ++i) {
            if (!frames[i])
                continue;
            const auto& frame = *frames[i];
            const bool planar = frame.GetPixelFormat() == AV_PIX_FMT_YUV420P;
            if (!planar && frame.GetPixelFormat() != AV_PIX_FMT_NV12)
                continue;
            manifest += std::format("{} {} {} {}\n", i, frame.GetWidth(), frame.GetHeight(),
                                    s32(frame.GetPixelFormat()));
            for (u32 plane = 0; plane < (planar ? 3U : 2U); ++plane) {
                const u32 rows = plane ? (frame.GetHeight() + 1) / 2 : frame.GetHeight();
                const u32 cols =
                    plane ? (planar ? (frame.GetWidth() + 1) / 2 : 2 * ((frame.GetWidth() + 1) / 2))
                          : frame.GetWidth();
                std::vector<u8> bytes(size_t(rows) * cols);
                for (u32 y = 0; y < rows; ++y) {
                    std::memcpy(bytes.data() + size_t(y) * cols,
                                frame.GetPlane(plane) + ptrdiff_t(y) * frame.GetStride(plane),
                                cols);
                }
                write(std::format("slot{}-plane{}.bin", i, plane), bytes.data(), bytes.size());
            }
        }
        write("manifest.txt", manifest.data(), manifest.size());
        LOG_INFO(HW_GPU, "VIC captured {} ({} reference pixels)", dir.string(), reference.size());
    } catch (const std::exception& error) {
        LOG_ERROR(HW_GPU, "VIC capture failed: {}", error.what());
    }
}
} // namespace Tegra::Host1x
