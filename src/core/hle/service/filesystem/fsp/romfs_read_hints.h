// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "common/common_types.h"
#include "core/file_sys/vfs/vfs_types.h"

namespace VideoCommon {
class BcnCache;
}

namespace Service::FileSystem {

/// Starts reading cached BCn textures ahead when the game reads the RomFS bytes they're made
/// from: the BCn cache folder's bcn.src (VideoCommon::BcnSourceMap) names, per RomFS file, the
/// byte ranges holding each texture's data. The ranges are mapped to offsets in the RomFS image
/// the game reads (where each file lies in it), and every game read of that image prefetches the
/// textures of each range it overlaps, once.
///
/// The game opens its RomFS before the BCn cache exists (its folder is known once the GPU loads
/// the game's disk caches), so the ranges are set up later: on game reads, at most once a second,
/// until the cache is there, then on a thread of their own. Reads before that aren't hinted.
class RomFsReadHints : public std::enable_shared_from_this<RomFsReadHints> {
public:
    static std::shared_ptr<RomFsReadHints> Create(FileSys::VirtualFile romfs);

    /// A game read of [offset, offset + length) of the RomFS image (IStorage).
    void OnRead(u64 offset, u64 length);

    /// A game read of [offset, offset + length) of one RomFS file, opened by path through the
    /// RomFS file system (IFileSystem/IFile).
    void OnFileRead(std::string_view path, u64 offset, u64 length);

private:
    struct Ranges {
        std::shared_ptr<VideoCommon::BcnCache> cache;
        /// Texture ids per mapped range.
        std::vector<std::vector<u64>> range_ids;
        /// Image offsets where some range starts or ends, ascending: segment k is
        /// [points[k], points[k + 1]) and lists the ranges covering it (ranges may overlap).
        std::vector<u64> points;
        std::vector<std::vector<u32>> segments;
        /// Image offset of every file listed with ranges and found with its listed size, by path
        /// (no leading '/').
        std::unordered_map<std::string, u64> file_offsets;
        /// Per range: already prefetched.
        std::unique_ptr<std::atomic<bool>[]> fired;
    };
    enum class State : int { Waiting, Building, Ready, Off };

    explicit RomFsReadHints(FileSys::VirtualFile romfs_) : romfs{std::move(romfs_)} {}

    /// Sets up the ranges once the BCn cache exists; true when they're ready.
    bool Ready();
    /// Prefetches the textures of every range overlapping [offset, offset + length) of the image.
    void Hint(u64 offset, u64 length);

    /// Reads bcn.src and maps its ranges; nullptr when there's nothing to hint.
    [[nodiscard]] std::unique_ptr<Ranges> Build(std::shared_ptr<VideoCommon::BcnCache> cache) const;

    FileSys::VirtualFile romfs;
    std::atomic<State> state{State::Waiting};
    std::atomic<s64> next_try_ns{0};
    std::unique_ptr<Ranges> ranges; ///< set before state becomes Ready
};

} // namespace Service::FileSystem
