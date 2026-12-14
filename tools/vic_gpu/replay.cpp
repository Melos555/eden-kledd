// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
#include "common/logging.h"
#include "video_core/host1x/vic.h"
#include "video_core/host1x/vic_gpu.h"
#include "video_core/textures/decoders.h"
#include "vulkan_test.h"
#include "writeback_reference.h"
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string_view>

namespace fs = std::filesystem;
using namespace Tegra::Host1x;
namespace {
std::vector<u8> Read(const fs::path &path) {
  std::ifstream file(path, std::ios::binary);
  if (!file)
    throw std::runtime_error("Cannot read " + path.string());
  return {std::istreambuf_iterator<char>(file), {}};
}
class Reference : public VicSoftware {
public:
  std::vector<Pixel> Run(const ConfigStruct &config, const VicFrames &frames,
                         std::span<const u8> initial = {},
                         std::span<const u8> initial_slot = {},
                         bool clear = false) {
    if (!initial_slot.empty()) {
      slot_surface.resize_destructive(initial_slot.size() / sizeof(Pixel));
      std::memcpy(slot_surface.data(), initial_slot.data(),
                  initial_slot.size());
    }
    if (!initial.empty()) {
      output_surface.resize(initial.size() / sizeof(Pixel));
      std::memcpy(output_surface.data(), initial.data(), initial.size());
    }
    output_surface.resize(
        (config.output_surface_config.out_surface_width + 1) *
        (config.output_surface_config.out_surface_height + 1));
    if (clear)
      std::fill(output_surface.begin(), output_surface.end(), Pixel{});
    for (size_t i = 0; i < frames.size(); ++i) {
      if (!frames[i])
        continue;
      ReadY8__V8U8_N420(config.slot_structs[i], {}, frames[i],
                        frames[i]->GetPixelFormat() == AV_PIX_FMT_YUV420P);
      Blend(config, config.slot_structs[i],
            config.output_surface_config.out_pixel_format);
    }
    return {output_surface.begin(), output_surface.end()};
  }
  std::vector<u8> RawStorage() const {
    const auto *bytes = reinterpret_cast<const u8 *>(slot_surface.data());
    return slot_surface.capacity()
               ? std::vector<u8>(bytes, bytes + slot_surface.capacity() *
                                                    sizeof(Pixel))
               : std::vector<u8>{};
  }
  std::vector<u8> PackedNV12(const ConfigStruct &config, const VicGpuJob &job) {
    const auto &y = job.targets[0];
    const auto &uv = job.targets[1];
    std::vector<u8> luma(size_t(y.pitch) * y.height),
        chroma(size_t(uv.pitch) * uv.height), result;
    PackNV12(config.output_surface_config, luma.data(), chroma.data());
    for (size_t n = 0; n < job.targets.size(); ++n) {
      const auto &target = job.targets[n];
      const auto &bytes = n ? chroma : luma;
      for (u32 row = 0; row < target.height; ++row)
        result.insert(result.end(), bytes.begin() + row * target.pitch,
                      bytes.begin() + row * target.pitch +
                          target.width * target.components);
    }
    return result;
  }
};
std::shared_ptr<FFmpeg::Frame> Frame(u32 width, u32 height,
                                     AVPixelFormat format) {
  auto result = std::make_shared<FFmpeg::Frame>();
  auto *f = result->GetFrame();
  f->width = width;
  f->height = height;
  f->format = format;
  if (av_frame_get_buffer(f, 32) < 0)
    throw std::runtime_error("Cannot allocate frame");
  return result;
}
std::vector<u8> Packed(const std::vector<Pixel> &pixels,
                       VideoPixelFormat format) {
  std::vector<u8> bytes(pixels.size() * 4);
  for (size_t i = 0; i < pixels.size(); ++i) {
    const auto &p = pixels[i];
    const bool swap = format == VideoPixelFormat::A8R8G8B8;
    bytes[i * 4] = u8((swap ? p.b : p.r) >> 2);
    bytes[i * 4 + 1] = u8(p.g >> 2);
    bytes[i * 4 + 2] = u8((swap ? p.r : p.b) >> 2);
    bytes[i * 4 + 3] = u8(p.a >> 2);
  }
  return bytes;
}
size_t CheckJob(const std::string &shader, bool cpu_only,
                const ConfigStruct &config, const VicFrames &frames,
                std::span<const u8> captured = {},
                std::span<const u8> initial = {},
                std::span<const u8> initial_slot = {}, bool clear = false,
                Reference *saved_cpu = nullptr,
                VicShaderResult *saved_gpu = nullptr) {
  const char *reason{};
  auto job = MakeVicGpuJob(config, frames, 1, reason, DAddr{1} << 32, clear);
  if (!job) {
    std::cout << "Skipped unsupported capture: " << reason << '\n';
    return 0;
  }
  if (!initial.empty())
    job->initial_surface.assign(initial.begin(), initial.end());
  job->initial_slot.assign(initial_slot.begin(), initial_slot.end());
  if (saved_gpu) {
    job->initial_surface = saved_gpu->surface;
    job->initial_slot = saved_gpu->slot;
  }
  if (job->needs_previous && initial.empty() && !saved_cpu)
    throw std::runtime_error("Partial replay needs an initial surface");
  Reference local_cpu;
  Reference &cpu = saved_cpu ? *saved_cpu : local_cpu;
  const auto pixels = cpu.Run(config, frames, initial, initial_slot, clear);
  if (!captured.empty() &&
      (captured.size() != pixels.size() * sizeof(Pixel) ||
       std::memcmp(captured.data(), pixels.data(), captured.size()) != 0))
    throw std::runtime_error("Shared CPU replay differs from captured CPU VIC");
  if (cpu_only)
    return 1;
  const auto result = RunVicShader(shader, *job);
  if (result.surface.size() < pixels.size() * sizeof(Pixel))
    throw std::runtime_error("Shader intermediate has wrong size");
  const auto *expected_surface = reinterpret_cast<const u8 *>(pixels.data());
  for (size_t i = 0; i < pixels.size() * sizeof(Pixel); ++i) {
    if (result.surface[i] != expected_surface[i])
      throw std::runtime_error(
          "Shader ten-bit intermediate differs at byte " + std::to_string(i) +
          ": CPU " + std::to_string(expected_surface[i]) + " GPU " +
          std::to_string(result.surface[i]) + ", extent " +
          std::to_string(job->params.width) + "x" +
          std::to_string(job->params.height) + ", flags " +
          std::to_string(job->params.flags) + ", input mode " +
          std::to_string(job->params.planar) + ", stages " +
          std::to_string(job->stages.size()));
  }
  const auto raw = cpu.RawStorage();
  if (raw.size() > result.slot.size() ||
      !std::equal(raw.begin(), raw.end(), result.slot.begin()))
    throw std::runtime_error("Shader persistent raw slot differs from CPU");
  const auto &gpu = result.rgba;
  std::vector<Pixel> output_pixels;
  for (u32 row = 0; row < job->targets[0].height; ++row)
    output_pixels.insert(output_pixels.end(),
                         pixels.begin() + size_t(row) * job->params.width,
                         pixels.begin() + size_t(row) * job->params.width +
                             job->targets[0].width);
  const auto expected =
      job->targets.size() == 2
          ? cpu.PackedNV12(config, *job)
          : Packed(output_pixels,
                   config.output_surface_config.out_pixel_format);
  size_t different = 0, first = 0;
  for (size_t i = 0; i < expected.size(); ++i)
    if (gpu[i] != expected[i]) {
      if (!different)
        first = i;
      ++different;
    }
  if (different)
    throw std::runtime_error("Shader differs in " + std::to_string(different) +
                             " bytes; first byte " + std::to_string(first) +
                             " CPU " + std::to_string(expected[first]) +
                             " GPU " + std::to_string(gpu[first]));
  if (saved_gpu)
    *saved_gpu = result;
  return 1;
}
ConfigStruct SyntheticConfig(u32 width, u32 height, u32 variant) {
  ConfigStruct c{};
  c.output_surface_config.out_surface_width.Assign(width - 1);
  c.output_surface_config.out_surface_height.Assign(height - 1);
  c.output_surface_config.out_luma_width.Assign(width - 1);
  c.output_surface_config.out_luma_height.Assign(height - 1);
  c.output_surface_config.out_pixel_format.Assign(
      variant % 3 == 0   ? VideoPixelFormat::A8R8G8B8
      : variant % 3 == 1 ? VideoPixelFormat::A8B8G8R8
                         : VideoPixelFormat::X8B8G8R8);
  c.output_surface_config.out_block_kind.Assign(BlkKind::Pitch);
  c.output_config.target_rect_right.Assign(width - 1);
  c.output_config.target_rect_bottom.Assign(height - 1);
  auto &s = c.slot_structs[0];
  s.config.slot_enable.Assign(1);
  s.config.frame_format.Assign(DxvhadFrameFormat::Progressive);
  s.surface_config.slot_surface_width.Assign(width - 1);
  s.surface_config.slot_surface_height.Assign(height - 1);
  s.config.source_rect_right.Assign(width - 1);
  s.config.source_rect_bottom.Assign(height - 1);
  s.config.dest_rect_right.Assign(width - 1);
  s.config.dest_rect_bottom.Assign(height - 1);
  s.config.planar_alpha.Assign((variant * 73) % 1024);
  s.config.soft_clamp_low.Assign(variant % 3 ? 0 : 127);
  s.config.soft_clamp_high.Assign(variant % 3 ? 1023 : 900);
  auto &m = s.color_matrix;
  m.matrix_enable.Assign(variant % 4 != 0);
  m.matrix_r_shift.Assign(variant % 16);
  // Signed extremes and different shifts exercise wrapping, arithmetic shifts
  // and clamps.
  m.matrix_coeff00.Assign(524287);
  m.matrix_coeff01.Assign(-524288);
  m.matrix_coeff02.Assign(409);
  m.matrix_coeff03.Assign(-228864);
  m.matrix_coeff10.Assign(-100);
  m.matrix_coeff11.Assign(298);
  m.matrix_coeff12.Assign(-208);
  m.matrix_coeff13.Assign(65535);
  m.matrix_coeff20.Assign(298);
  m.matrix_coeff21.Assign(516);
  m.matrix_coeff22.Assign(0);
  m.matrix_coeff23.Assign(-283520);
  return c;
}
} // namespace
int main(int argc, char **argv) try {
  if (argc < 3) {
    std::cerr << "usage: vic_gpu_replay SHADER.spv CAPTURE_DIR|--synthetic "
                 "[--cpu-only]\n";
    return 2;
  }
  if (std::string_view(argv[2]) == "--writeback-test") {
    size_t checked{}, different_cases{};
    for (const u32 components : {1U, 2U, 4U}) {
      for (u32 width : {1U, 2U, 3U, 4U, 5U, 7U, 8U, 12U, 15U, 16U, 17U, 31U,
                        32U, 48U, 63U, 64U, 65U, 1280U, 1920U}) {
        for (u32 height : {1U, 2U, 3U, 6U, 16U, 17U, 18U, 720U, 1080U}) {
          std::vector<u8> pixels(size_t(width) * height * components);
          for (size_t i = 0; i < pixels.size(); ++i)
            pixels[i] = u8(i * 53 + (i >> 8));
          const u32 pitch = (width * components + 15) & ~15U;
          std::vector<u8> padded(size_t(pitch) * height);
          for (u32 y = 0; y < height; ++y)
            std::memcpy(padded.data() + size_t(y) * pitch,
                        pixels.data() + size_t(y) * width * components,
                        width * components);
          for (u32 block_height : {0U, 1U, 2U, 3U, 4U, 5U}) {
            const auto size = Tegra::Texture::CalculateSize(
                true, components, width, height, 1, block_height, 0);
            std::vector<u8> cpu(size, 0xa5), deferred(size, 0xa5);
            if (block_height == 1 && pitch == width * components && pitch % 64 == 0 && height % 2 == 0)
              VicWritebackReference::CpuVicSwizzleSurface(cpu, pitch, padded,
                                                          pitch, height);
            else
              Tegra::Texture::SwizzleSubrect(cpu, padded, components, width,
                                             height, 1, 0, 0, width, height,
                                             block_height, 0, pitch);
            Tegra::Texture::SwizzleTexture(deferred, pixels, components, width,
                                           height, 1, block_height, 0, 1);
            std::vector<u8> roundtrip_cpu(pixels.size()),
                roundtrip_deferred(pixels.size());
            Tegra::Texture::UnswizzleTexture(roundtrip_cpu, cpu, components,
                                             width, height, 1, block_height, 0,
                                             1);
            Tegra::Texture::UnswizzleTexture(roundtrip_deferred, deferred,
                                             components, width, height, 1,
                                             block_height, 0, 1);
            if (cpu != deferred || roundtrip_cpu != pixels || roundtrip_deferred != pixels) {
              ++different_cases;
              std::cout << "CPU/deferred swizzle differs: " << width << 'x'
                        << height << ", block height " << block_height << '\n';
            }
            ++checked;
          }
        }
      }
    }
    std::cout << "VIC writeback: " << checked << " cases, " << different_cases
              << " differences\n";
    return different_cases ? 1 : 0;
  }
  const bool cpu_only = argc > 3 && std::string_view(argv[3]) == "--cpu-only";
  size_t checked{}, skipped{};
  if (std::string_view(argv[2]) == "--synthetic") {
    std::cout << "CPU NV12 reference: "
              << (VicSoftware::NV12UsesEvenChromaRows(16) ? "SSE4.1" : "scalar")
              << '\n';
    for (u32 n = 0; n < 64; ++n) {
      const u32 width = 4 * (1 + n % 17), height = 2 * (1 + n % 13);
      auto config = SyntheticConfig(width, height, n);
      auto frame =
          Frame(width, height, n % 2 ? AV_PIX_FMT_NV12 : AV_PIX_FMT_YUV420P);
      for (u32 plane = 0; plane < (n % 2 ? 2U : 3U); ++plane) {
        const u32 rows = plane ? height / 2 : height;
        const u32 cols = plane ? (n % 2 ? width : width / 2) : width;
        for (u32 y = 0; y < rows; ++y)
          for (u32 x = 0; x < cols; ++x)
            frame->GetData(plane)[y * frame->GetStride(plane) + x] =
                u8(x * 19 + y * 53 + n * 71 + plane * 97);
      }
      VicFrames frames{};
      frames[0] = frame;
      checked += CheckJob(argv[1], cpu_only, config, frames);
      // Decoder padding must not affect the visible result or extend the
      // upload.
      auto padded = Frame(width + 4, height + 8,
                          n % 2 ? AV_PIX_FMT_NV12 : AV_PIX_FMT_YUV420P);
      for (u32 plane = 0; plane < (n % 2 ? 2U : 3U); ++plane) {
        const u32 rows = plane ? (height + 8) / 2 : height + 8;
        const u32 cols =
            plane ? (n % 2 ? width + 4 : (width + 4) / 2) : width + 4;
        for (u32 y = 0; y < rows; ++y)
          for (u32 x = 0; x < cols; ++x)
            padded->GetData(plane)[y * padded->GetStride(plane) + x] =
                u8(x * 19 + y * 53 + n * 71 + plane * 97);
      }
      frames[0] = padded;
      checked += CheckJob(argv[1], cpu_only, config, frames);
      const char *reason{};
      frames[0] = frame;
      config.slot_structs[0].config.frame_format.Assign(
          DxvhadFrameFormat::InterlacedTopFieldFirst);
      if (MakeVicGpuJob(config, frames, 1, reason))
        throw std::runtime_error("Interlaced job accepted");
      config.slot_structs[0].config.frame_format.Assign(
          DxvhadFrameFormat::Progressive);
      config.slot_structs[0].config.dest_rect_left.Assign(1);
      config.slot_structs[0].color_matrix.matrix_enable.Assign(0);
      const auto cropped = MakeVicGpuJob(config, frames, 1, reason);
      if (!cropped || !cropped->needs_previous)
        throw std::runtime_error("Cropped job must preserve previous pixels");
      config.slot_structs[0].color_matrix.matrix_enable.Assign(0);
      std::vector<Pixel> previous(width * height);
      for (size_t i = 0; i < previous.size(); ++i)
        previous[i] = {u16((i * 7 + 3) % 1024), u16((i * 13 + 1) % 1024),
                       u16((i * 19 + 2) % 1024), u16((i * 23 + 3) % 1024)};
      const std::span<const u8> initial{
          reinterpret_cast<const u8 *>(previous.data()),
          previous.size() * sizeof(Pixel)};
      checked += CheckJob(argv[1], cpu_only, config, frames, {}, initial);
      // Full slots, cropped overlays and different input extents share CPU
      // replacement semantics.
      config = SyntheticConfig(width, height, n);
      config.slot_structs[1] = config.slot_structs[0];
      config.slot_structs[1].config.dest_rect_left.Assign(1);
      config.slot_structs[1].color_matrix.matrix_enable.Assign(0);
      config.slot_structs[1].surface_config.slot_surface_width.Assign(width +
                                                                      3);
      config.slot_structs[1].surface_config.slot_surface_height.Assign(height +
                                                                       1);
      frames[1] = padded;
      checked += CheckJob(argv[1], cpu_only, config, frames);
      // Matrix-enabled nonzero rectangle origins exercise the CPU's distinct
      // address arithmetic.
      if (width >= 16) {
        config.slot_structs[1].config.dest_rect_left.Assign(3);
        config.slot_structs[1].config.source_rect_right.Assign(width - 9);
        config.slot_structs[1].color_matrix.matrix_enable.Assign(1);
        checked += CheckJob(argv[1], cpu_only, config, frames);
      }
      frames[1].reset();
      config = SyntheticConfig(width, height, n);
      config.slot_structs[0].surface_config.slot_surface_height.Assign(
          height / 2 - 1);
      const DxvhadDeinterlaceModePrivate modes[]{
          DxvhadDeinterlaceModePrivate::Weave,
          DxvhadDeinterlaceModePrivate::BobField,
          DxvhadDeinterlaceModePrivate::Disi1};
      config.slot_structs[0].config.deinterlace_mode.Assign(modes[n % 3]);
      for (const auto field :
           {DxvhadFrameFormat::TopField, DxvhadFrameFormat::BottomField}) {
        config.slot_structs[0].config.frame_format.Assign(field);
        checked += CheckJob(argv[1], cpu_only, config, frames);
      }
      // Progressive odd heights and independent U/V strides use ceil-sized
      // chroma planes.
      config = SyntheticConfig(width, height + 1, n);
      frames[0] = padded;
      if (padded->GetPixelFormat() == AV_PIX_FMT_YUV420P &&
          padded->GetStride(2) - 8 >= s32((width + 4) / 2))
        padded->GetFrame()->linesize[2] -= 8;
      if (padded->GetPixelFormat() == AV_PIX_FMT_YUV420P) {
        for (u32 y = 0; y < (height + 8) / 2; ++y)
          for (u32 x = 0; x < (width + 4) / 2; ++x)
            padded->GetData(2)[y * padded->GetStride(2) + x] =
                u8(x * 11 + y * 37 + n * 17);
      }
      checked += CheckJob(argv[1], cpu_only, config, frames);
      config.output_surface_config.out_pixel_format.Assign(
          VideoPixelFormat::Y8__V8U8_N420);
      config.output_surface_config.out_chroma_width.Assign(width / 2 - 1);
      config.output_surface_config.out_chroma_height.Assign((height + 2) / 2 -
                                                            1);
      checked += CheckJob(argv[1], cpu_only, config, frames);
      config.output_surface_config.out_surface_height.Assign(height - 1);
      config.output_surface_config.out_luma_height.Assign(height - 1);
      config.output_surface_config.out_chroma_height.Assign(height / 2 - 1);
      config.output_config.target_rect_bottom.Assign(height - 1);
      config.slot_structs[0].config.dest_rect_bottom.Assign(height - 1);
      config.slot_structs[0].config.source_rect_bottom.Assign(height - 1);
      checked += CheckJob(argv[1], cpu_only, config, frames);
      config = SyntheticConfig(width + 1, height + 1, n);
      checked += CheckJob(argv[1], cpu_only, config, frames);
      config = SyntheticConfig(width, height + 1, n);
      config.output_surface_config.out_block_kind.Assign(
          BlkKind::Generic_16Bx2);
      config.output_surface_config.out_block_height.Assign(1);
      checked += CheckJob(argv[1], cpu_only, config, frames);
      config = SyntheticConfig(width, height, n);
      config.output_surface_config.out_luma_width.Assign(width / 2 - 1);
      config.output_surface_config.out_luma_height.Assign(height / 2 - 1);
      checked += CheckJob(argv[1], cpu_only, config, frames);
      config.output_surface_config.out_pixel_format.Assign(
          VideoPixelFormat::Y8__V8U8_N420);
      config.output_surface_config.out_chroma_width.Assign(width / 4 - 1);
      config.output_surface_config.out_chroma_height.Assign(
          (height / 2 + 1) / 2 - 1);
      checked += CheckJob(argv[1], cpu_only, config, frames);
    }
    // Padded, reversed and narrow inputs must follow decoded row strides, not
    // allocation width.
    for (const u32 width : {1U, 2U, 3U, 5U, 7U, 17U, 31U, 63U, 65U}) {
      for (const u32 height : {1U, 3U, 8U}) {
        for (const auto format : {AV_PIX_FMT_NV12, AV_PIX_FMT_YUV420P}) {
          auto config = SyntheticConfig(width, height, width);
          auto frame = Frame(width, height, format);
          const u32 planes = format == AV_PIX_FMT_NV12 ? 2 : 3;
          for (u32 plane = 0; plane < planes; ++plane) {
            const u32 rows = plane ? (height + 1) / 2 : height;
            const u32 cols =
                plane ? (format == AV_PIX_FMT_NV12 ? 2 : 1) * ((width + 1) / 2)
                      : width;
            for (u32 y = 0; y < rows; ++y)
              for (u32 x = 0; x < cols; ++x)
                frame->GetData(
                    plane)[ptrdiff_t(y) * frame->GetStride(plane) + x] =
                    u8(x * 37 + y * 71 + plane * 19);
          }
          std::vector<Pixel> previous(width * height, Pixel{17, 31, 47, 1023});
          const std::span<const u8> initial{
              reinterpret_cast<const u8 *>(previous.data()),
              previous.size() * sizeof(Pixel)};
          VicFrames frames{};
          frames[0] = frame;
          checked += CheckJob(argv[1], cpu_only, config, frames, {}, initial);
          config.output_surface_config.out_block_kind.Assign(
              BlkKind::Generic_16Bx2);
          config.output_surface_config.out_block_height.Assign(width % 6);
          checked += CheckJob(argv[1], cpu_only, config, frames, {}, initial);
          for (u32 plane = 0; plane < planes; ++plane) {
            const u32 rows = plane ? (height + 1) / 2 : height;
            auto *raw = frame->GetFrame();
            raw->data[plane] += ptrdiff_t(rows - 1) * raw->linesize[plane];
            raw->linesize[plane] = -raw->linesize[plane];
          }
          checked += CheckJob(argv[1], cpu_only, config, frames, {}, initial);
          if (width % 2 == 0) {
            config.output_surface_config.out_pixel_format.Assign(
                VideoPixelFormat::Y8__V8U8_N420);
            config.output_surface_config.out_chroma_width.Assign(width / 2 - 1);
            config.output_surface_config.out_chroma_height.Assign(
                (height + 1) / 2 - 1);
            checked += CheckJob(argv[1], cpu_only, config, frames, {}, initial);
          }
        }
      }
    }
    for (u32 variant = 0; variant < 24; ++variant) {
      constexpr u32 width = 32, height = 20;
      std::vector<Pixel> raw(width * height);
      for (size_t i = 0; i < raw.size(); ++i)
        raw[i] = {u16((i * 13 + 7) % 1024), u16((i * 29 + 11) % 1024),
                  u16((i * 31 + 3) % 1024), u16((i * 17 + 19) % 1024)};
      const std::span<const u8> previous_raw{
          reinterpret_cast<const u8 *>(raw.data()), raw.size() * sizeof(Pixel)};
      auto config = SyntheticConfig(width, height, variant);
      auto frame = Frame(width / 2, height / 2,
                         variant % 2 ? AV_PIX_FMT_NV12 : AV_PIX_FMT_YUV420P);
      for (u32 plane = 0; plane < (variant % 2 ? 2U : 3U); ++plane) {
        const u32 rows = plane ? height / 4 : height / 2;
        const u32 cols =
            plane ? (variant % 2 ? width / 2 : width / 4) : width / 2;
        for (u32 y = 0; y < rows; ++y)
          for (u32 x = 0; x < cols; ++x)
            frame->GetData(plane)[ptrdiff_t(y) * frame->GetStride(plane) + x] =
                u8(variant * 47 + y * 23 + x * 31 + plane * 71);
      }
      VicFrames frames{};
      frames[0] = frame;
      checked +=
          CheckJob(argv[1], cpu_only, config, frames, {}, {}, previous_raw);
      config.slot_structs[0].surface_config.slot_surface_height.Assign(
          height / 2 - 1);
      config.slot_structs[0].config.deinterlace_mode.Assign(
          DxvhadDeinterlaceModePrivate::BobField);
      for (const auto field :
           {DxvhadFrameFormat::TopField, DxvhadFrameFormat::BottomField}) {
        config.slot_structs[0].config.frame_format.Assign(field);
        checked +=
            CheckJob(argv[1], cpu_only, config, frames, {}, {}, previous_raw);
      }
      config = SyntheticConfig(width, height, variant);
      config.slot_structs[1] = config.slot_structs[0];
      frames[1] = frame;
      frames[0] = Frame(width, height, frame->GetPixelFormat());
      for (u32 plane = 0; plane < (variant % 2 ? 2U : 3U); ++plane) {
        const u32 rows = plane ? height / 2 : height;
        const u32 cols = plane ? (variant % 2 ? width : width / 2) : width;
        for (u32 y = 0; y < rows; ++y)
          std::memset(frames[0]->GetData(plane) +
                          ptrdiff_t(y) * frames[0]->GetStride(plane),
                      int(37 + plane * 59), cols);
      }
      checked += CheckJob(argv[1], cpu_only, config, frames);
      // Reuse the same CPU/GPU raw state through smaller slots, partial inputs
      // and empty jobs.
      Reference cpu;
      VicShaderResult gpu;
      frames[1].reset();
      config.slot_structs[1].config.slot_enable.Assign(0);
      checked += CheckJob(argv[1], cpu_only, config, frames, {}, {}, {}, false,
                          &cpu, &gpu);
      frames[0] = frame;
      checked += CheckJob(argv[1], cpu_only, config, frames, {}, {}, {}, false,
                          &cpu, &gpu);
      config.slot_structs[0].surface_config.slot_surface_width.Assign(
          width / 2 - 1);
      config.slot_structs[0].surface_config.slot_surface_height.Assign(
          height / 2 - 1);
      config.slot_structs[0].config.source_rect_right.Assign(width / 2 - 1);
      config.slot_structs[0].config.source_rect_bottom.Assign(height / 2 - 1);
      config.slot_structs[0].config.dest_rect_right.Assign(width / 2 - 1);
      config.slot_structs[0].config.dest_rect_bottom.Assign(height / 2 - 1);
      checked += CheckJob(argv[1], cpu_only, config, frames, {}, {}, {}, false,
                          &cpu, &gpu);
      config = SyntheticConfig(width, height, variant);
      checked += CheckJob(argv[1], cpu_only, config, frames, {}, {}, {}, false,
                          &cpu, &gpu);
      config = SyntheticConfig(width / 2, height / 2, variant);
      checked += CheckJob(argv[1], cpu_only, config, frames, {}, {}, {}, false,
                          &cpu, &gpu);
      config = SyntheticConfig(width, height, variant);
      checked += CheckJob(argv[1], cpu_only, config, frames, {}, {}, {}, false,
                          &cpu, &gpu);
      frames[0].reset();
      checked += CheckJob(argv[1], cpu_only, config, frames, {}, {}, {}, false,
                          &cpu, &gpu);
      checked += CheckJob(argv[1], cpu_only, config, frames, {}, {}, {}, true,
                          &cpu, &gpu);
    }
    // The CPU's matrix addresses can cross a row while staying within the raw
    // allocation.
    for (const u32 left : {3U, 7U}) {
      auto config = SyntheticConfig(32, 8, 1);
      config.slot_structs[0].surface_config.slot_surface_width.Assign(15);
      config.slot_structs[0].surface_config.slot_surface_height.Assign(15);
      config.slot_structs[0].config.source_rect_left.Assign(left);
      auto frame = Frame(16, 16, AV_PIX_FMT_NV12);
      for (u32 plane = 0; plane < 2; ++plane)
        for (u32 y = 0; y < (plane ? 8U : 16U); ++y)
          std::memset(frame->GetData(plane) +
                          ptrdiff_t(y) * frame->GetStride(plane),
                      int(19 + y * 31 + plane * 71), 16);
      std::vector<Pixel> previous(32 * 8, Pixel{17, 31, 47, 1023});
      const std::span<const u8> initial{
          reinterpret_cast<const u8 *>(previous.data()),
          previous.size() * sizeof(Pixel)};
      VicFrames frames{};
      frames[0] = frame;
      checked += CheckJob(argv[1], cpu_only, config, frames, {}, initial);
    }
    // Top-field Bob can consume an odd decoded height when both output rows
    // fit.
    {
      auto config = SyntheticConfig(12, 8, 1);
      config.slot_structs[0].surface_config.slot_surface_height.Assign(3);
      config.slot_structs[0].config.frame_format.Assign(
          DxvhadFrameFormat::TopField);
      config.slot_structs[0].config.deinterlace_mode.Assign(
          DxvhadDeinterlaceModePrivate::Weave);
      auto frame = Frame(12, 7, AV_PIX_FMT_YUV420P);
      for (u32 plane = 0; plane < 3; ++plane) {
        const u32 rows = plane ? 4 : 7, cols = plane ? 6 : 12;
        for (u32 y = 0; y < rows; ++y)
          std::memset(frame->GetData(plane) +
                          ptrdiff_t(y) * frame->GetStride(plane),
                      int(y * 19 + plane * 71), cols);
      }
      VicFrames frames{};
      frames[0] = frame;
      checked += CheckJob(argv[1], cpu_only, config, frames);
    }
  } else {
    for (const auto &entry : fs::directory_iterator(argv[2])) {
      if (!entry.is_directory())
        continue;
      auto bytes = Read(entry.path() / "config.bin");
      if (bytes.size() != sizeof(ConfigStruct))
        throw std::runtime_error("Wrong config version");
      ConfigStruct config{};
      std::memcpy(&config, bytes.data(), sizeof(config));
      std::ifstream manifest(entry.path() / "manifest.txt");
      std::string version;
      std::getline(manifest, version);
      if (version != "VIC_CAPTURE_1")
        throw std::runtime_error("Wrong capture version");
      VicFrames frames{};
      u32 slot{}, width{}, height{};
      int format{};
      while (manifest >> slot >> width >> height >> format) {
        if (slot >= frames.size() || width > 16384 || height > 16384 ||
            (format != AV_PIX_FMT_NV12 && format != AV_PIX_FMT_YUV420P))
          throw std::runtime_error("Invalid captured frame");
        auto frame = Frame(width, height, AVPixelFormat(format));
        for (u32 plane = 0; plane < (format == AV_PIX_FMT_NV12 ? 2U : 3U);
             ++plane) {
          const u32 rows = plane ? (height + 1) / 2 : height;
          const u32 cols =
              plane ? (format == AV_PIX_FMT_NV12 ? 2 * ((width + 1) / 2)
                                                 : (width + 1) / 2)
                    : width;
          auto data =
              Read(entry.path() / ("slot" + std::to_string(slot) + "-plane" +
                                   std::to_string(plane) + ".bin"));
          if (data.size() != size_t(rows) * cols)
            throw std::runtime_error("Truncated captured plane");
          for (u32 y = 0; y < rows; ++y)
            std::memcpy(frame->GetData(plane) +
                            ptrdiff_t(y) * frame->GetStride(plane),
                        data.data() + size_t(y) * cols, cols);
        }
        frames[slot] = frame;
      }
      const auto reference = Read(entry.path() / "reference.rgba10");
      const auto initial = fs::is_regular_file(entry.path() / "initial.rgba10")
                               ? Read(entry.path() / "initial.rgba10")
                               : std::vector<u8>{};
      const auto initial_slot =
          fs::is_regular_file(entry.path() / "initial-slot.rgba10")
              ? Read(entry.path() / "initial-slot.rgba10")
              : std::vector<u8>{};
      const auto count = CheckJob(argv[1], cpu_only, config, frames, reference,
                                  initial, initial_slot);
      checked += count;
      skipped += count == 0;
    }
  }
  std::cout << "VIC replay: " << checked << " checked, " << skipped
            << " unsupported; "
            << (cpu_only ? "CPU only, shader NOT executed"
                         : "CPU and shader bit-exact")
            << '\n';
  return checked ? 0 : 2;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
