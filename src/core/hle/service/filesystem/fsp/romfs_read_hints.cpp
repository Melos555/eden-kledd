// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <chrono>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>

#include "common/logging.h"
#include "core/file_sys/romfs.h"
#include "core/file_sys/vfs/vfs.h"
#include "core/hle/service/filesystem/fsp/romfs_read_hints.h"
#include "video_core/texture_cache/bcn_cache.h"
#include "video_core/texture_cache/bcn_source.h"

namespace Service::FileSystem {

std::shared_ptr<RomFsReadHints> RomFsReadHints::Create(FileSys::VirtualFile romfs) {
    if (!romfs) {
        return nullptr;
    }
    return std::shared_ptr<RomFsReadHints>(new RomFsReadHints(std::move(romfs)));
}

std::unique_ptr<RomFsReadHints::Ranges> RomFsReadHints::Build(
    std::shared_ptr<VideoCommon::BcnCache> cache) const {
    const std::optional<VideoCommon::BcnSourceMap> map = VideoCommon::ReadBcnSourceMap(cache->Dir());
    if (!map || map->ranges.empty()) {
        LOG_INFO(Service_FS, "BCn source ranges: no usable bcn.src in {}, no prefetch", cache->Dir());
        return nullptr;
    }
    std::unordered_map<std::string, FileSys::RomFSFileLocation> places;
    for (FileSys::RomFSFileLocation& location : FileSys::ListRomFSFiles(romfs)) {
        std::string path = location.path;
        places.emplace(std::move(path), std::move(location));
    }

    // Each listed file's image offset, if the RomFS served has it with the listed size (an update
    // or a mod that replaced it makes its ranges meaningless).
    std::vector<std::optional<u64>> file_offsets(map->files.size());
    size_t matched_files = 0;
    for (size_t i = 0; i < map->files.size(); ++i) {
        const auto it = places.find(map->files[i].path);
        if (it != places.end() && it->second.size == map->files[i].size) {
            file_offsets[i] = it->second.offset;
            ++matched_files;
        }
    }
    auto result = std::make_unique<Ranges>();
    for (size_t i = 0; i < map->files.size(); ++i) {
        if (file_offsets[i]) {
            result->file_offsets.emplace(map->files[i].path, *file_offsets[i]);
        }
    }
    struct Span {
        u64 begin;
        u64 end;
    };
    std::vector<Span> spans;
    for (const VideoCommon::BcnSourceMap::Range& range : map->ranges) {
        if (!file_offsets[range.file]) {
            continue;
        }
        const u64 begin = *file_offsets[range.file] + range.offset;
        spans.push_back({begin, begin + range.length});
        result->range_ids.push_back(range.ids);
        result->points.push_back(begin);
        result->points.push_back(begin + range.length);
    }
    LOG_INFO(Service_FS,
             "BCn source ranges: {} of {} files found in the RomFS with their listed size, {} of "
             "{} ranges in use",
             matched_files, map->files.size(), spans.size(), map->ranges.size());
    if (spans.empty()) {
        return nullptr;
    }
    std::ranges::sort(result->points);
    result->points.erase(std::unique(result->points.begin(), result->points.end()),
                         result->points.end());
    result->segments.resize(result->points.size() - 1);
    for (u32 r = 0; r < spans.size(); ++r) {
        const auto first = std::ranges::lower_bound(result->points, spans[r].begin);
        const auto last = std::ranges::lower_bound(result->points, spans[r].end);
        for (auto it = first; it != last; ++it) {
            result->segments[static_cast<size_t>(it - result->points.begin())].push_back(r);
        }
    }
    result->fired = std::make_unique<std::atomic<bool>[]>(spans.size());
    result->cache = std::move(cache);
    return result;
}

bool RomFsReadHints::Ready() {
    const State current = state.load(std::memory_order_acquire);
    if (current != State::Waiting) {
        return current == State::Ready;
    }
    const s64 now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();
    s64 next = next_try_ns.load(std::memory_order_relaxed);
    if (now < next ||
        !next_try_ns.compare_exchange_strong(next, now + 1'000'000'000LL,
                                             std::memory_order_relaxed)) {
        return false;
    }
    std::shared_ptr<VideoCommon::BcnCache> cache = VideoCommon::BcnCache::Get();
    if (!cache) {
        return false; // not known yet, or the BCn cache is off for this game
    }
    State expected = State::Waiting;
    if (!state.compare_exchange_strong(expected, State::Building)) {
        return false;
    }
    LOG_INFO(Service_FS, "BCn source ranges: BCn cache ready, setting up read hints");
    // Reading bcn.src and the RomFS tables takes a moment: not on the game's read.
    std::thread([self = shared_from_this(), cache = std::move(cache)]() mutable {
        // Optional: any failure (I/O, allocation) only turns the hints off.
        try {
            self->ranges = self->Build(std::move(cache));
        } catch (const std::exception& e) {
            LOG_WARNING(Service_FS, "BCn source ranges: read hints off ({})", e.what());
            self->ranges.reset();
        }
        self->state.store(self->ranges ? State::Ready : State::Off, std::memory_order_release);
    }).detach();
    return false;
}

void RomFsReadHints::OnRead(u64 offset, u64 length) {
    if (Ready()) {
        Hint(offset, length);
    }
}

void RomFsReadHints::OnFileRead(std::string_view path, u64 offset, u64 length) {
    if (!Ready()) {
        return;
    }
    while (!path.empty() && path.front() == '/') {
        path.remove_prefix(1);
    }
    const auto it = ranges->file_offsets.find(std::string{path});
    if (it != ranges->file_offsets.end()) {
        Hint(it->second + offset, length);
    }
}

void RomFsReadHints::Hint(u64 offset, u64 length) {
    if (length == 0) {
        return;
    }
    const Ranges& r = *ranges;
    const u64 end = offset + length;
    // The segment holding `offset` (or the first one after it), then every segment the read
    // touches: all ranges overlapping the read, however far back they start.
    const auto it = std::ranges::upper_bound(r.points, offset);
    size_t k = it == r.points.begin() ? 0 : static_cast<size_t>(it - r.points.begin()) - 1;
    for (; k < r.segments.size() && r.points[k] < end; ++k) {
        for (const u32 index : r.segments[k]) {
            if (!r.fired[index].exchange(true, std::memory_order_relaxed)) {
                r.cache->Prefetch(r.range_ids[index]);
            }
        }
    }
}

} // namespace Service::FileSystem
