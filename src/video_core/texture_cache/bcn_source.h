// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <optional>
#include <string>
#include <vector>

#include "common/common_types.h"

namespace VideoCommon {

/// A BCn cache folder's source ranges (bcn.src, optional, written by the Texture Workshop): where
/// in the game's RomFS files the data of the cached textures is stored, so their blobs can be
/// read ahead when the game reads those bytes. Only a hint: textures are still matched by their
/// guest hashes when the game creates them.
///
/// Layout (little-endian, no padding):
///   char[4] "BCNS"; u32 version = 1
///   u32 file count;  per file: u16 path size, UTF-8 path (relative to the RomFS root, '/'), u64 size
///   u32 range count; per range, sorted by (file, offset):
///     u32 file; u64 offset; u64 length (> 0, offset + length <= file size)
///     u32 texture count (>= 1); u64 id per texture (bcn.idx texture ids)
///   u64 XXH3-64 of every byte before it
struct BcnSourceMap {
    struct File {
        std::string path;
        u64 size;
    };
    struct Range {
        u32 file;
        u64 offset;
        u64 length;
        std::vector<u64> ids;
    };
    std::vector<File> files;
    std::vector<Range> ranges;
};

/// Reads `dir`/bcn.src; nullopt when it's missing or doesn't validate (all of it is ignored then).
[[nodiscard]] std::optional<BcnSourceMap> ReadBcnSourceMap(const std::string& dir);

} // namespace VideoCommon
