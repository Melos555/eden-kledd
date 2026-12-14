// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
#include "video_core/host1x/vic_diag.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <format>
#include <mutex>
#include <vector>
#include "common/logging.h"
#include "video_core/texture_cache/image_base.h"

namespace VideoCore::VicDiag {
namespace {
std::mutex region_mutex;
std::vector<std::pair<DAddr, u64>> regions;
}
bool Enabled() {
    static const bool enabled = std::getenv("EDEN_VIC_TRACE") != nullptr;
    return enabled;
}
void RegisterOutput(DAddr address, u64 size) {
    if (!Enabled()) return;
    std::scoped_lock lock{region_mutex};
    const std::pair region{address, size};
    if (std::find(regions.begin(), regions.end(), region) == regions.end()) {
        regions.push_back(region);
        LOG_INFO(HW_GPU, "VIC trace output: 0x{:x}+0x{:x}", address, size);
    }
}
void ImageEvent(std::string_view event, const VideoCommon::ImageBase& image,
                DAddr address, u64 size) {
    if (!Enabled()) return;
    std::scoped_lock lock{region_mutex};
    const bool overlap = std::any_of(regions.begin(), regions.end(), [&](const auto& region) {
        return region.first < image.cpu_addr + image.guest_size_bytes &&
               image.cpu_addr < region.first + region.second;
    });
    if (!overlap) return;
    LOG_INFO(HW_GPU, "VIC trace {}: CPU 0x{:x} GPU 0x{:x}, {}x{}, format {}, flags 0x{:x}, "
                     "tick {}, range 0x{:x}+0x{:x}",
             event, image.cpu_addr, image.gpu_addr, image.info.size.width, image.info.size.height,
             static_cast<u32>(image.info.format), static_cast<u32>(image.flags),
             image.modification_tick, address, size);
}
bool CaptureEnabled() {
    static const bool enabled = std::getenv("EDEN_VIC_PRESENT_CAPTURE") != nullptr;
    return enabled;
}
void CaptureFrame(std::span<const u8> bgra, u32 width, u32 height) {
    static const auto directory = std::filesystem::path(
        reinterpret_cast<const char8_t*>(std::getenv("EDEN_VIC_PRESENT_CAPTURE")));
    static const auto start = std::chrono::steady_clock::now();
    static u64 sequence{};
    const u64 frame = sequence++;
    if (frame >= 6000) return;
    std::filesystem::create_directories(directory);
    std::ofstream image(directory / std::format("frame-{:06}.ppm", frame), std::ios::binary);
    image << "P6\n" << width << ' ' << height << "\n255\n";
    std::vector<u8> rgb(size_t(width) * height * 3);
    double sum = 0, squared = 0, edges = 0;
    size_t black = 0;
    const auto luminance = [&](size_t pos) {
        return (double(bgra[pos * 4]) + bgra[pos * 4 + 1] + bgra[pos * 4 + 2]) / 3;
    };
    for (size_t i = 0; i < size_t(width) * height; ++i) {
        rgb[i * 3] = bgra[i * 4 + 2];
        rgb[i * 3 + 1] = bgra[i * 4 + 1];
        rgb[i * 3 + 2] = bgra[i * 4];
        const double value = luminance(i);
        sum += value; squared += value * value; black += value < 2;
        if (i % width) edges += std::abs(value - luminance(i - 1));
    }
    image.write(reinterpret_cast<const char*>(rgb.data()), rgb.size());
    std::ofstream metrics(directory / "frames.csv", std::ios::app);
    if (!frame) metrics << "frame,seconds,mean,stddev,edge,black_fraction\n";
    const double count = double(width) * height;
    const double mean = sum / count;
    metrics << frame << ',' << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
            << ',' << mean << ',' << std::sqrt((std::max)(0.0, squared / count - mean * mean))
            << ',' << edges / count << ',' << double(black) / count << '\n';
}
}
