// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <functional>
#include <stop_token>
#include <string>

#include "common/common_types.h"

namespace VideoCommon {

/// How exported ASTC textures are converted (the modes of the offline cache builder).
enum class BcnConvertMode : u8 {
    Quality,  ///< BC7 for colour; BC4/BC5 only where they're exact.
    Balanced, ///< Like Quality, but BC1 for opaque low-rate ASTC (8x8 and up) when it holds up.
    Compact,  ///< BC1 for opaque colour when it holds up, BC7 otherwise.
    Smallest, ///< BC1 for all opaque colour, faster BC7.
};

/// The BCn formats a GPU can use for cache entries (sampled and filtered, UNORM and sRGB).
struct BcnGpuFormats {
    bool bc1 = true;
    bool bc3 = true;
    bool bc4 = true;
    bool bc5 = true;
    bool bc7 = true;

    [[nodiscard]] bool Any() const {
        return bc1 || bc3 || bc4 || bc5 || bc7;
    }
};

struct BcnGpuInfo {
    bool known = false; ///< False when Vulkan or the device isn't available
    std::string device_name;
    BcnGpuFormats formats;
};

/// Queries the Vulkan device selected in the settings for the BCn formats it supports.
[[nodiscard]] BcnGpuInfo QueryBcnGpuFormats();

struct BcnConvertOptions {
    std::string export_dir; ///< Level set exports, <id>.astc + <id>.astc.json (one game's)
    std::string cache_dir;  ///< The game's BCn cache folder
    BcnConvertMode mode = BcnConvertMode::Balanced;
    /// BC7 encoder effort, 0 (fastest) to 6 (best match); -1 for the default (4: within about
    /// 1 dB of 6 at a sixth of the time). The size of BC7 textures doesn't change with it.
    int bc7_effort = -1;
    /// BC1 encoder level, 0 to 18 (rgbcx); 10 is within about 0.2 dB of 18 at a fifth of the time.
    int bc1_level = 10;
    /// Only these formats are written. Without BC7, colour textures are stored as BC1 when
    /// opaque (the same colour encoding as BC3, at half the size) and BC3 otherwise.
    BcnGpuFormats formats;
    bool reencode = false;         ///< Replace entries the cache already has.
    bool delete_converted = false; ///< Delete exports once the cache has them.
    u32 threads = 0;               ///< 0: all cores but one
};

struct BcnConvertStatus {
    size_t total = 0;
    size_t processed = 0;
    size_t converted = 0;
    size_t already_cached = 0;
    size_t incomplete = 0; ///< Not a complete 2D ASTC texture (kept)
    size_t failed = 0;
    size_t unsupported = 0; ///< No format the GPU supports can hold the texture
    size_t deleted = 0;
    size_t bc1 = 0, bc3 = 0, bc4 = 0, bc5 = 0, bc7 = 0;
    u64 written_bytes = 0;
    double total_mpx = 0;     ///< Pixels (all levels and layers) of the exports to process
    double processed_mpx = 0; ///< Of those, done so far
};

struct BcnExportSummary {
    size_t textures = 0;
    size_t cached = 0; ///< Of those, already in the cache
    u64 bytes = 0;     ///< Size of the .astc files
    double mpx = 0;            ///< Pixels of all exports (all levels and layers)
    double pending_mpx = 0;    ///< Of those, not in the cache yet
    size_t cache_textures = 0; ///< Textures in the cache folder's packs
    u64 cache_bytes = 0;       ///< Size of its packs
};

/// Counts the exports in `export_dir` and how many `cache_dir` already has.
[[nodiscard]] BcnExportSummary ScanAstcExports(const std::string& export_dir,
                                               const std::string& cache_dir);

/// Rough conversion time in seconds for `mpx` megapixels with these options, from measurements
/// on a desktop CPU (Ryzen 7 8700G); real times vary with the CPU and the textures.
[[nodiscard]] double EstimateConvertSeconds(double mpx, const BcnConvertOptions& options);

/// At game start (bcn_convert_on_start): converts the running game's new exports into its cache
/// with the choices saved by the conversion dialog. `progress` gets (done, total) textures.
void ConvertExportsAtStart(const BcnGpuFormats& formats,
                           const std::function<void(size_t, size_t)>& progress,
                           std::stop_token stop);

/// Decodes every export in options.export_dir with Eden's ASTC decoder, encodes it as BCn and
/// adds it to options.cache_dir's packs (bcn_pack.h).
/// `progress` is called after each texture, from worker threads (one call at a time).
BcnConvertStatus ConvertAstcExports(const BcnConvertOptions& options,
                                    const std::function<void(const BcnConvertStatus&)>& progress,
                                    std::stop_token stop);

} // namespace VideoCommon
