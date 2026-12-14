// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <array>
#include <atomic>
#include <cstdlib>
#include <tuple>
#include <stdint.h>

#if defined(ARCHITECTURE_x86_64)
#include <immintrin.h>
#endif

extern "C" {
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#endif
#include <libswscale/swscale.h>
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
}

#include "common/alignment.h"
#include "common/assert.h"
#include "common/bit_field.h"
#include "common/logging.h"
#include "common/polyfill_thread.h"
#include "common/settings.h"
#include "core/core.h"
#include "video_core/gpu.h"

#include "video_core/engines/maxwell_3d.h"
#include "video_core/guest_memory.h"
#include "video_core/host1x/host1x.h"
#include "video_core/host1x/nvdec.h"
#include "video_core/host1x/vic.h"
#include "video_core/host1x/vic_gpu.h"
#include "video_core/host1x/vic_diag.h"
#include "video_core/memory_manager.h"
#include "video_core/textures/decoders.h"

#if defined(ARCHITECTURE_x86_64)
#include "common/cpu_features.h"
#endif

#if defined(ARCHITECTURE_x86_64) \
    && (defined(_MSC_VER) \
    || (defined(__GNUC__) && defined(__SSE4_1__)) \
    || (defined(__clang__) && defined(__SSE4_1__)))
#define COMPILED_HAS_SSE41 1
#else
#define COMPILED_HAS_SSE41 0
#endif

namespace Tegra::Host1x {
namespace {

static bool HasSSE41() {
#ifdef ARCHITECTURE_x86_64
    return Common::g_cpu_caps.sse4_1;
#else
    return false;
#endif
}

void SwizzleSurface(std::span<u8> output, u32 out_stride, std::span<const u8> input, u32 in_stride, u32 height) noexcept {
    //// Taken from https://github.com/averne/FFmpeg/blob/nvtegra/libavutil/hwcontext_nvtegra.c#L949
    /// Can only handle block height == 1.
    u32 const x_mask = 0xFFFFFFD2u, y_mask = 0x2Cu;
    u32 offs_x = 0, offs_y = 0;
    for (size_t y = 0; y < height; y += 2) {
        auto dst_line = output.data() + offs_y * 16;
        auto const src_line = input.data() + u32(y) * (in_stride / 16) * 16;

        auto offs_line = offs_x;
        for (u32 x = 0; x < in_stride; x += 16) {
            std::memcpy(&dst_line[offs_line * 16], &src_line[x], 16);
            std::memcpy(&dst_line[offs_line * 16 + 16], &src_line[x + in_stride], 16);
            offs_line = (offs_line - x_mask) & x_mask;
        }
        offs_y = (offs_y - y_mask) & y_mask;
        offs_x += offs_y ? 0 : out_stride; // Wrap into next tile row
    }
}

} // namespace

Vic::Vic(Host1x& host1x_, s32 id_, u32 syncpt) noexcept
    : CDmaPusher{host1x_, id_}
    , id{id_}
    , syncpoint{syncpt}
{
    LOG_INFO(HW_GPU, "Created vic {}", id);
}

Vic::~Vic() noexcept {
    LOG_INFO(HW_GPU, "Destroying vic {}", id);
    host1x.frame_queue.Close(id);
}

void Vic::ProcessMethod(u32 method, u32 arg) noexcept {
    LOG_TRACE(HW_GPU, "Vic {} method {:#x}", id, u32(method));
    regs.reg_array[method] = arg;
    switch (Method(method * sizeof(u32))) {
    case Method::Execute:
        Execute();
        break;
    default:
        break;
    }
}

bool Vic::RestoreSoftwareSlot() {
    if (!gpu_reference_config || !gpu_slot_pixels)
        return true;
    slot_surface.resize_destructive(gpu_slot_pixels);
    return host1x.System().GPU().ReadVicSurface(
        gpu_state,
        std::span<u8>{reinterpret_cast<u8*>(slot_surface.data()), gpu_slot_pixels * sizeof(Pixel)},
        true);
}

bool Vic::RestoreSoftwareSurface() {
    if (!gpu_reference_config)
        return true;
    if (!RestoreSoftwareSlot())
        return false;
    const auto& config = *gpu_reference_config;
    output_surface.resize(gpu_surface_pixels);
    const bool restored = host1x.System().GPU().ReadVicSurface(
        gpu_state, std::span<u8>{reinterpret_cast<u8*>(output_surface.data()),
                                 output_surface.size() * sizeof(Pixel)});
    if (!restored) {
        // The GPU has stopped (shutdown), or it no longer holds the surface.
        LOG_ERROR(HW_GPU, "GPU VIC intermediate surface unavailable for the CPU fallback");
        return false;
    }
    output_surface.resize((config.output_surface_config.out_surface_width + 1) *
                          (config.output_surface_config.out_surface_height + 1));
    gpu_reference_config.reset();
    return true;
}

void Vic::Execute() noexcept {
    ConfigStruct config{};
    host1x.gmmu_manager.ReadBlock(regs.config_struct_offset.Address(), &config, sizeof(config));
    VicFrames frames;
    bool decoded_frame = false;
    const bool decoding =
        Settings::values.nvdec_emulation.GetValue() != Settings::NvdecEmulation::Off;
    if (decoding) {
        for (size_t i = 0; i < frames.size(); ++i) {
            if (!config.slot_structs[i].config.slot_enable)
                continue;
            const auto luma_offset = regs.surfaces[i][SurfaceIndex::Current].luma.Address();
            if (nvdec_id == -1)
                nvdec_id = host1x.frame_queue.VicFindNvdecFdFromOffset(luma_offset);
            frames[i] = host1x.frame_queue.GetFrame(nvdec_id, luma_offset);
            decoded_frame |= bool(frames[i]);
        }
        if (!decoded_frame && !has_decoded_frame)
            return;
    }
    const u32 width = config.output_surface_config.out_surface_width + 1;
    const u32 height = config.output_surface_config.out_surface_height + 1;
    bool software_ready = false;
    bool capture_previous = false;
    std::vector<u8> captured_previous, captured_slot;
    const auto software = [&] {
        for (const auto& frame : frames) {
            if (frame && !frame->EnsureSoftwareFrame())
                return false;
        }
        if (!RestoreSoftwareSurface())
            return false;
        output_surface.resize(width * height);
        if (VicCaptureEnabled() && slot_surface.capacity()) {
            const auto* raw = reinterpret_cast<const u8*>(slot_surface.data());
            captured_slot.assign(raw, raw + slot_surface.capacity() * sizeof(Pixel));
        }
        if (capture_previous) {
            const auto* bytes = reinterpret_cast<const u8*>(output_surface.data());
            captured_previous.assign(bytes, bytes + output_surface.size() * sizeof(Pixel));
        }
        if (!decoding) {
            std::fill(output_surface.begin(), output_surface.end(), Pixel{});
        } else {
            for (size_t i = 0; i < frames.size(); ++i) {
                if (!frames[i])
                    continue;
                const auto format = frames[i]->GetPixelFormat();
                if (format != AV_PIX_FMT_YUV420P && format != AV_PIX_FMT_NV12) {
                    UNIMPLEMENTED_MSG("Unimplemented VIC frame pixel format {}", u32(format));
                } else {
                    ReadY8__V8U8_N420(config.slot_structs[i], regs.surfaces[i], frames[i],
                                      format == AV_PIX_FMT_YUV420P);
                }
                Blend(config, config.slot_structs[i],
                      config.output_surface_config.out_pixel_format);
            }
        }
        software_ready = true;
        return true;
    };
    const bool enabled = Settings::values.gpu_video_processing.GetValue() &&
                         host1x.System().GPU().SupportsVicAcceleration();
    static const bool verify_requested = [] {
        const char* s = std::getenv("EDEN_VIC_GPU_VERIFY");
        return s && *s != '0';
    }();
    const bool verify =
        verify_requested && (!std::getenv("EDEN_VIC_CAPTURE_TRIGGER") || VicCaptureEnabled());
    if (VideoCore::VicDiag::Enabled() && decoded_frame) {
        const auto luma = host1x.gmmu_manager.GpuToCpuAddress(regs.output_surface.luma.Address());
        const auto chroma =
            host1x.gmmu_manager.GpuToCpuAddress(regs.output_surface.chroma_u.Address());
        const char* reason{};
        if (const auto job =
                MakeVicGpuJob(config, frames, luma.value_or(0), reason, chroma.value_or(0))) {
            for (const auto& target : job->targets)
                VideoCore::VicDiag::RegisterOutput(target.address, target.size);
        }
    }
    bool captured = false;
    if (enabled && (!decoding || decoded_frame || has_decoded_frame)) {
        const char* reason = "output mapping";
        const auto address =
            host1x.gmmu_manager.GpuToCpuAddress(regs.output_surface.luma.Address());
        const auto chroma_address =
            host1x.gmmu_manager.GpuToCpuAddress(regs.output_surface.chroma_u.Address());
        auto job = MakeVicGpuJob(config, frames, address.value_or(0), reason,
                                 chroma_address.value_or(0), !decoding);
        if (job) {
            for (size_t n = 0; n < job->targets.size(); ++n) {
                const auto gpu_address = n == 0 ? regs.output_surface.luma.Address()
                                                : regs.output_surface.chroma_u.Address();
                if (host1x.gmmu_manager.MaxContinuousRange(gpu_address, job->targets[n].size) <
                    job->targets[n].size) {
                    job.reset();
                    reason = "noncontiguous output mapping";
                    break;
                }
            }
        }
        if (job) {
            job->state = gpu_state;
            const size_t pixels = size_t(width) * height;
            if (!gpu_reference_config && slot_surface.capacity()) {
                const auto* raw = reinterpret_cast<const u8*>(slot_surface.data());
                job->initial_slot.assign(raw, raw + slot_surface.capacity() * sizeof(Pixel));
            }
            if (!gpu_reference_config && output_surface.capacity() >= pixels) {
                const auto* bytes = reinterpret_cast<const u8*>(output_surface.data());
                job->initial_surface.assign(bytes,
                                            bytes + output_surface.capacity() * sizeof(Pixel));
            }
            if (job->needs_previous && !gpu_reference_config) {
                if (output_surface.capacity() < pixels) {
                    job.reset();
                    reason = "partial job has no initialized intermediate surface";
                }
            } else if (job->needs_previous && gpu_surface_pixels < pixels) {
                job.reset();
                reason = "partial job introduces uninitialized intermediate pixels";
            }
        }
        size_t slot_pixels = gpu_slot_pixels;
        if (job) {
            slot_pixels = (std::max)(slot_pixels, job->initial_slot.size() / sizeof(Pixel));
            for (const auto& stage : job->stages)
                slot_pixels = (std::max)(slot_pixels, size_t(stage.params.input_width) *
                                                        stage.params.input_height);
        }
        capture_previous = job && job->needs_previous && VicCaptureEnabled();
        if (job && (verify || VicCaptureEnabled())) {
            if (!software()) {
                LOG_ERROR(HW_GPU, "VIC CPU reference cannot access the decoded frame");
                return;
            }
            if (VicCaptureEnabled()) {
                CaptureVicJob(config, regs, frames, output_surface, captured_previous,
                              captured_slot);
                captured = true;
            }
            if (verify) {
                if (job->targets.size() == 2) {
                    const auto& luma = job->targets[0];
                    const auto& chroma = job->targets[1];
                    std::vector<u8> y(size_t(luma.pitch) * luma.height),
                        uv(size_t(chroma.pitch) * chroma.height);
                    PackNV12(config.output_surface_config, y.data(), uv.data());
                    for (size_t n = 0; n < 2; ++n) {
                        const auto& target = job->targets[n];
                        const auto& bytes = n ? uv : y;
                        for (u32 row = 0; row < target.height; ++row)
                            job->reference.insert(job->reference.end(),
                                                  bytes.begin() + row * target.pitch,
                                                  bytes.begin() + row * target.pitch +
                                                      target.width * target.components);
                    }
                } else {
                    const auto& target = job->targets[0];
                    job->reference.resize(size_t(target.width) * target.height * 4);
                    for (u32 row = 0; row < target.height; ++row) {
                        for (u32 col = 0; col < target.width; ++col) {
                            const auto& pixel = output_surface[size_t(row) * width + col];
                            auto* p =
                                job->reference.data() + (size_t(row) * target.width + col) * 4;
                            const bool swap = config.output_surface_config.out_pixel_format ==
                                              VideoPixelFormat::A8R8G8B8;
                            p[0] = u8((swap ? pixel.b : pixel.r) >> 2);
                            p[1] = u8(pixel.g >> 2);
                            p[2] = u8((swap ? pixel.r : pixel.b) >> 2);
                            p[3] = u8(pixel.a >> 2);
                        }
                    }
                }
            }
        }
        const bool accelerated = job && host1x.System().GPU().AccelerateVic(*job);
        static std::atomic<u64> total{}, gpu_jobs{};
        const u64 count = ++total;
        if (accelerated)
            ++gpu_jobs;
        if (count <= 4 || count % 120 == 0) {
            LOG_INFO(HW_GPU, "VIC GPU: {} of {} jobs accelerated; latest {} ({}x{}), verify {}",
                     gpu_jobs.load(), count,
                     accelerated ? "GPU"
                     : job       ? "no compatible cached image"
                                 : reason,
                     width, height, verify);
        }
        if (accelerated) {
            gpu_reference_config = config;
            gpu_surface_pixels = (std::max)({gpu_surface_pixels, size_t(width) * height,
                                           job->initial_surface.size() / sizeof(Pixel)});
            gpu_slot_pixels = slot_pixels;
            has_decoded_frame |= decoded_frame;
            return;
        }
    }
    if (!software_ready && !software()) {
        LOG_ERROR(HW_GPU, "VIC CPU fallback cannot access the decoded frame");
        return;
    }
    if (gpu_surface_pixels) {
        gpu_state = std::make_shared<VicGpuState>();
        gpu_surface_pixels = 0;
        gpu_slot_pixels = 0;
    }
    has_decoded_frame |= decoded_frame;
    const auto format = config.output_surface_config.out_pixel_format.Value();
    switch (format) {
    case VideoPixelFormat::A8B8G8R8:
    case VideoPixelFormat::X8B8G8R8:
    case VideoPixelFormat::A8R8G8B8:
        WriteABGR(config.output_surface_config, format);
        if (!captured && VicCaptureEnabled())
            CaptureVicJob(config, regs, frames, output_surface);
        break;
    case VideoPixelFormat::Y8__V8U8_N420:
        WriteY8__V8U8_N420(config.output_surface_config);
        if (!captured && VicCaptureEnabled())
            CaptureVicJob(config, regs, frames, output_surface, captured_previous);
        break;
    default:
        UNIMPLEMENTED_MSG("Unknown video pixel format {}", u32(format));
    }
}

void Vic::WriteY8__V8U8_N420(const OutputSurfaceConfig& output_surface_config) noexcept {
    constexpr u32 BytesPerPixel = 1;

    auto surface_width{output_surface_config.out_surface_width + 1};
    auto surface_height{output_surface_config.out_surface_height + 1};
    [[maybe_unused]] auto const surface_stride{surface_width};

    auto const out_luma_width = output_surface_config.out_luma_width + 1;
    auto const out_luma_height = output_surface_config.out_luma_height + 1;
    auto const out_luma_stride = Common::AlignUp(out_luma_width * BytesPerPixel, 0x10);
    auto const out_luma_size = out_luma_height * out_luma_stride;

    auto const out_chroma_width = output_surface_config.out_chroma_width + 1;
    auto const out_chroma_height = output_surface_config.out_chroma_height + 1;
    auto const out_chroma_stride = Common::AlignUp(out_chroma_width * BytesPerPixel * 2, 0x10);
    auto const out_chroma_size = out_chroma_height * out_chroma_stride;

    surface_width = (std::min)(surface_width, out_luma_width);
    surface_height = (std::min)(surface_height, out_luma_height);

    auto Decode = [&](u8* out_luma, u8* out_chroma) {
        PackNV12(output_surface_config, out_luma, out_chroma);
    };
    switch (output_surface_config.out_block_kind) {
    case BlkKind::Generic_16Bx2: {
        u32 const block_height = u32(output_surface_config.out_block_height);
        auto const out_luma_swizzle_size = Texture::CalculateSize(true, BytesPerPixel, out_luma_width, out_luma_height, 1, block_height, 0);
        auto const out_chroma_swizzle_size = Texture::CalculateSize(true, BytesPerPixel * 2, out_chroma_width, out_chroma_height, 1, block_height, 0);

        LOG_TRACE(HW_GPU, "Writing Y8__V8U8_N420 swizzled frame\n"
            "\tinput surface {}x{} stride {} size {:#x}\n"
            "\toutput   luma {}x{} stride {} size {:#x} block height {} swizzled size {:#x}\n",
            "\toutput chroma {}x{} stride {} size {:#x} block height {} swizzled size {:#x}",
            surface_width, surface_height, surface_stride * BytesPerPixel,
            surface_stride * surface_height * BytesPerPixel, out_luma_width, out_luma_height,
            out_luma_stride, out_luma_size, block_height, out_luma_swizzle_size, out_chroma_width,
            out_chroma_height, out_chroma_stride, out_chroma_size, block_height,
            out_chroma_swizzle_size);

        luma_scratch.resize_destructive(out_luma_size);
        chroma_scratch.resize_destructive(out_chroma_size);
        Decode(luma_scratch.data(), chroma_scratch.data());

        Tegra::Memory::GpuGuestMemoryScoped<u8, Core::Memory::GuestMemoryFlags::SafeWrite> out_luma(host1x.gmmu_manager, regs.output_surface.luma.Address(), out_luma_swizzle_size, &swizzle_scratch);
        Tegra::Memory::GpuGuestMemoryScoped<u8, Core::Memory::GuestMemoryFlags::SafeWrite> out_chroma(host1x.gmmu_manager, regs.output_surface.chroma_u.Address(), out_chroma_swizzle_size, &swizzle_scratch);
        const auto swizzle = [&](std::span<u8> output, std::span<const u8> input,
                                 u32 w, u32 h, u32 components, u32 pitch) {
            if (block_height == 1 && pitch == w * components && pitch % 64 == 0 && h % 2 == 0)
                SwizzleSurface(output, pitch, input, pitch, h);
            else
                Texture::SwizzleSubrect(output, input, components, w, h, 1, 0, 0, w, h,
                                       block_height, 0, pitch);
        };
        swizzle(out_luma, luma_scratch, out_luma_width, out_luma_height, 1, out_luma_stride);
        swizzle(out_chroma, chroma_scratch, out_chroma_width, out_chroma_height, 2, out_chroma_stride);
    } break;
    case BlkKind::Pitch: {
        LOG_TRACE(HW_GPU, "Writing Y8__V8U8_N420 swizzled frame\n"
            "\tinput surface {}x{} stride {} size {:#x}\n"
            "\toutput   luma {}x{} stride {} size {:#x} block height {} swizzled size {:#x}\n",
            "\toutput chroma {}x{} stride {} size {:#x} block height {} swizzled size {:#x}",
            surface_width, surface_height, surface_stride * BytesPerPixel,
            surface_stride * surface_height * BytesPerPixel, out_luma_width, out_luma_height,
            out_luma_stride, out_luma_size, out_chroma_width, out_chroma_height, out_chroma_stride,
            out_chroma_size);

        // Unfortunately due to a driver bug or game bug, the chroma address can be not
        // appropriately spaced from the luma, so the luma of size out_stride * height runs into the
        // top of the chroma buffer. Unfortunately that removes an optimisation here where we could
        // create guest spans and decode into game memory directly to avoid the memory copy from
        // scratch to game. Due to this bug, we must write the luma first, and then the chroma
        // afterwards to re-overwrite the luma being too large.
        luma_scratch.resize_destructive(out_luma_size);
        chroma_scratch.resize_destructive(out_chroma_size);
        Decode(luma_scratch.data(), chroma_scratch.data());
        host1x.gmmu_manager.WriteBlock(regs.output_surface.luma.Address(), luma_scratch.data(), out_luma_size);
        host1x.gmmu_manager.WriteBlock(regs.output_surface.chroma_u.Address(), chroma_scratch.data(), out_chroma_size);
    } break;
    default:
        UNREACHABLE();
        break;
    }
}

void Vic::WriteABGR(const OutputSurfaceConfig& output_surface_config, VideoPixelFormat format) noexcept {
    constexpr u32 BytesPerPixel = 4;

    auto surface_width = output_surface_config.out_surface_width + 1;
    auto surface_height = output_surface_config.out_surface_height + 1;
    auto const surface_stride = surface_width;

    auto const out_luma_width = output_surface_config.out_luma_width + 1;
    auto const out_luma_height = output_surface_config.out_luma_height + 1;
    auto const out_luma_stride = Common ::AlignUp(out_luma_width * BytesPerPixel, 0x10);
    auto const out_luma_size = out_luma_height * out_luma_stride;

    surface_width = (std::min)(surface_width, out_luma_width);
    surface_height = (std::min)(surface_height, out_luma_height);

    auto Decode = [&](u8* out, Pixel const* inp) {
        if (COMPILED_HAS_SSE41 && HasSSE41() && surface_width % 16 == 0) {
#if COMPILED_HAS_SSE41
            auto const sse_aligned_width = Common::AlignDown(surface_width, 16);
            for (u32 y = 0; y < surface_height; y++) {
                auto const src = y * surface_stride;
                auto const dst = y * out_luma_stride;
                u32 x = 0;
                for (; x < sse_aligned_width; x += 16) {
                    // Prefetch the next 2 cache lines
                    _mm_prefetch((const char*)&inp[src + x + 16], _MM_HINT_T0);
                    _mm_prefetch((const char*)&inp[src + x + 24], _MM_HINT_T0);

                    // Load the pixels, 16-bit channels, 8 bytes per pixel, e.g
                    // pixel01 = [AA AA BB BB GG GG RR RR AA AA BB BB GG GG RR RR
                    auto pixel01 = _mm_load_si128((__m128i*)&inp[src + x + 0]);
                    auto pixel23 = _mm_load_si128((__m128i*)&inp[src + x + 2]);
                    auto pixel45 = _mm_load_si128((__m128i*)&inp[src + x + 4]);
                    auto pixel67 = _mm_load_si128((__m128i*)&inp[src + x + 6]);
                    auto pixel89 = _mm_load_si128((__m128i*)&inp[src + x + 8]);
                    auto pixel1011 = _mm_load_si128((__m128i*)&inp[src + x + 10]);
                    auto pixel1213 = _mm_load_si128((__m128i*)&inp[src + x + 12]);
                    auto pixel1415 = _mm_load_si128((__m128i*)&inp[src + x + 14]);

                    // Right-shift the channels by 16 to un-do the left shift on read and bring the range
                    // back to 8-bit.
                    pixel01 = _mm_srli_epi16(pixel01, 2);
                    pixel23 = _mm_srli_epi16(pixel23, 2);
                    pixel45 = _mm_srli_epi16(pixel45, 2);
                    pixel67 = _mm_srli_epi16(pixel67, 2);
                    pixel89 = _mm_srli_epi16(pixel89, 2);
                    pixel1011 = _mm_srli_epi16(pixel1011, 2);
                    pixel1213 = _mm_srli_epi16(pixel1213, 2);
                    pixel1415 = _mm_srli_epi16(pixel1415, 2);

                    // Pack with unsigned saturation 16-bit channels from 2 registers into 8-bit channels in 1 register.
                    // pixel01    = [AA2 AA2] [BB2 BB2] [GG2 GG2] [RR2 RR2] [AA1 AA1] [BB1 BB1] [GG1 GG1] [RR1 RR1]
                    // pixel23    = [AA4 AA4] [BB4 BB4] [GG4 GG4] [RR4 RR4] [AA3 AA3] [BB3 BB3] [GG3 GG3] [RR3 RR3]
                    // ->
                    // pixels0_lo = [AA4] [BB4] [GG4] [RR4] [AA3] [BB3] [GG3] [RR3] [AA2] [BB2] [GG2] [RR2] [AA1] [BB1] [GG1] [RR1]
                    auto pixels0_lo = _mm_packus_epi16(pixel01, pixel23);
                    auto pixels0_hi = _mm_packus_epi16(pixel45, pixel67);
                    auto pixels1_lo = _mm_packus_epi16(pixel89, pixel1011);
                    auto pixels1_hi = _mm_packus_epi16(pixel1213, pixel1415);

                    if (format == VideoPixelFormat::A8R8G8B8) {
                        auto const shuffle = _mm_set_epi8(15, 12, 13, 14, 11, 8, 9, 10, 7, 4, 5, 6, 3, 0, 1, 2);

                        // Our pixels are ABGR (big-endian) by default, if ARGB is needed, we need to shuffle.
                        // pixels0_lo = [AA4 BB4 GG4 RR4] [AA3 BB3 GG3 RR3] [AA2 BB2 GG2 RR2] [AA1 BB1 GG1 RR1]
                        // ->
                        // pixels0_lo = [AA4 RR4 GG4 BB4] [AA3 RR3 GG3 BB3] [AA2 RR2 GG2 BB2] [AA1 RR1 GG1 BB1]
                        pixels0_lo = _mm_shuffle_epi8(pixels0_lo, shuffle);
                        pixels0_hi = _mm_shuffle_epi8(pixels0_hi, shuffle);
                        pixels1_lo = _mm_shuffle_epi8(pixels1_lo, shuffle);
                        pixels1_hi = _mm_shuffle_epi8(pixels1_hi, shuffle);
                    }

                    // Store the pixels
                    _mm_store_si128((__m128i*)&out[dst + x * 4 + 0], pixels0_lo);
                    _mm_store_si128((__m128i*)&out[dst + x * 4 + 16], pixels0_hi);
                    _mm_store_si128((__m128i*)&out[dst + x * 4 + 32], pixels1_lo);
                    _mm_store_si128((__m128i*)&out[dst + x * 4 + 48], pixels1_hi);
                }
                for (; x < surface_width; x++) {
                    if (format == VideoPixelFormat::A8R8G8B8) {
                        out[dst + x * 4 + 0] = u8(inp[src + x].b >> 2);
                        out[dst + x * 4 + 1] = u8(inp[src + x].g >> 2);
                        out[dst + x * 4 + 2] = u8(inp[src + x].r >> 2);
                        out[dst + x * 4 + 3] = u8(inp[src + x].a >> 2);
                    } else {
                        out[dst + x * 4 + 0] = u8(inp[src + x].r >> 2);
                        out[dst + x * 4 + 1] = u8(inp[src + x].g >> 2);
                        out[dst + x * 4 + 2] = u8(inp[src + x].b >> 2);
                        out[dst + x * 4 + 3] = u8(inp[src + x].a >> 2);
                    }
                }
            }
#endif
        } else {
            for (size_t y = 0; y < surface_height; ++y) {
                auto const src = y * surface_stride, dst = y * out_luma_stride;
                for (size_t x = 0; x < surface_width; ++x) {
                    if(format == VideoPixelFormat::A8R8G8B8) {
                        out[dst + x * 4 + 0] = u8(inp[src + x].b >> 2);
                        out[dst + x * 4 + 1] = u8(inp[src + x].g >> 2);
                        out[dst + x * 4 + 2] = u8(inp[src + x].r >> 2);
                        out[dst + x * 4 + 3] = u8(inp[src + x].a >> 2);
                    } else {
                        out[dst + x * 4 + 0] = u8(inp[src + x].r >> 2);
                        out[dst + x * 4 + 1] = u8(inp[src + x].g >> 2);
                        out[dst + x * 4 + 2] = u8(inp[src + x].b >> 2);
                        out[dst + x * 4 + 3] = u8(inp[src + x].a >> 2);
                    }
                }
            }
        }
    };

    switch (output_surface_config.out_block_kind) {
    case BlkKind::Generic_16Bx2: {
        const u32 block_height = u32(output_surface_config.out_block_height);
        auto const out_swizzle_size = Texture::CalculateSize(true, BytesPerPixel, out_luma_width, out_luma_height, 1, block_height, 0);
        LOG_TRACE(HW_GPU, "Writing ABGR swizzled frame\n"
            "\tinput surface {}x{} stride {} size {:#x}\n"
            "\toutput surface {}x{} stride {} size {:#x} block height {} swizzled size {:#x}",
            surface_width, surface_height, surface_stride * BytesPerPixel,
            surface_stride * surface_height * BytesPerPixel, out_luma_width, out_luma_height,
            out_luma_stride, out_luma_size, block_height, out_swizzle_size);
        luma_scratch.resize_destructive(out_luma_size);
        Decode(luma_scratch.data(), output_surface.data());

        Tegra::Memory::GpuGuestMemoryScoped<u8, Core::Memory::GuestMemoryFlags::SafeWrite> out_luma(host1x.gmmu_manager, regs.output_surface.luma.Address(), out_swizzle_size, &swizzle_scratch);
        if (block_height == 1 && out_luma_stride == out_luma_width * BytesPerPixel &&
            out_luma_stride % 64 == 0 && out_luma_height % 2 == 0) {
            SwizzleSurface(out_luma, out_luma_stride, luma_scratch, out_luma_stride, out_luma_height);
        } else {
            Texture::SwizzleSubrect(out_luma, luma_scratch, BytesPerPixel, out_luma_width,
                                   out_luma_height, 1, 0, 0, out_luma_width, out_luma_height,
                                   block_height, 0, out_luma_stride);
        }
    } break;
    case BlkKind::Pitch: {
        LOG_TRACE(HW_GPU, "Writing ABGR pitch frame\n"
            "\tinput surface {}x{} stride {} size {:#x}"
            "\toutput surface {}x{} stride {} size {:#x}",
            surface_width, surface_height, surface_stride,
            surface_stride * surface_height * BytesPerPixel, out_luma_width, out_luma_height,
            out_luma_stride, out_luma_size);
        luma_scratch.resize_destructive(out_luma_size);
        Tegra::Memory::GpuGuestMemoryScoped<u8, Core::Memory::GuestMemoryFlags::SafeWrite> out_luma(host1x.gmmu_manager, regs.output_surface.luma.Address(), out_luma_size, &luma_scratch);
        Decode(out_luma.data(), output_surface.data());
    } break;
    default:
        UNREACHABLE();
        break;
    }
}

} // namespace Tegra::Host1x
