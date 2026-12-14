// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <charconv>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>

#define XXH_INLINE_ALL
#include <xxhash.h>

#include "common/logging.h"
#include "video_core/surface.h"
#include "video_core/texture_cache/bcn_cache.h"
#include "video_core/texture_cache/level_set.h"
#include "video_core/texture_cache/util.h"

import jacinth;

namespace VideoCommon {
namespace {
namespace fs = std::filesystem;
using VideoCore::Surface::IsPixelFormatASTC;
using VideoCore::Surface::PixelFormat;

constexpr u32 LevelSetVersion = 1;

// <id>.astc.json, as read back.
struct SetJsonLevel {
    u32 level{};
    std::vector<std::string> guest_hashes;
    std::vector<u64> offsets;
};
struct SetJson {
    u32 level_set{};
    std::string id;
    u32 eden_format{};
    u32 type{};
    u32 width{};
    u32 height{};
    u32 depth{};
    u32 levels{};
    u32 layers{};
    u32 block_width{};
    u32 block_height{};
    u32 block_depth{};
    u32 tile_width_spacing{};
    u32 layer_stride{};
    u32 maybe_unaligned_layer_stride{};
    std::vector<SetJsonLevel> saved;
};
struct ExportMarker {
    std::optional<u32> level_set;
    std::optional<u32> eden_format; ///< only in older versions' whole-texture exports
};

std::optional<u64> ParseHex(std::string_view text) {
    u64 value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, 16);
    if (error != std::errc{} || end != text.data() + text.size() || text.empty()) {
        return std::nullopt;
    }
    return value;
}

std::string HexList(std::span<const u64> values) {
    std::string out;
    for (size_t i = 0; i < values.size(); ++i) {
        out += std::format("{}\"{:016x}\"", i ? ", " : "", values[i]);
    }
    return out;
}

std::string NumberList(std::span<const u64> values) {
    std::string out;
    for (size_t i = 0; i < values.size(); ++i) {
        out += std::format("{}{}", i ? ", " : "", values[i]);
    }
    return out;
}

std::string SetJsonText(const AstcLevelSet& set) {
    const ImageInfo& info = set.info;
    std::string levels;
    for (size_t i = 0; i < set.levels.size(); ++i) {
        const AstcSetLevel& level = set.levels[i];
        levels += std::format("{}    {{\"level\": {}, \"guest_hashes\": [{}], \"offsets\": [{}]}}",
                              i ? ",\n" : "", level.level, HexList(level.guest_hashes),
                              NumberList(level.offsets));
    }
    return std::format(
        "{{\n  \"level_set\": {},\n  \"id\": \"{:016x}\",\n  \"hash_algorithm\": \"xxh3\",\n"
        "  \"layout\": \"Eden ImageInfo; each saved level's layers are its block-linear guest "
        "bytes at offsets in the .astc\",\n"
        "  \"eden_format\": {},\n  \"type\": {},\n  \"width\": {},\n  \"height\": {},\n"
        "  \"depth\": {},\n  \"levels\": {},\n  \"layers\": {},\n  \"block_width\": {},\n"
        "  \"block_height\": {},\n  \"block_depth\": {},\n  \"tile_width_spacing\": {},\n"
        "  \"layer_stride\": {},\n  \"maybe_unaligned_layer_stride\": {},\n"
        "  \"saved\": [\n{}\n  ]\n}}\n",
        LevelSetVersion, set.id, static_cast<u32>(info.format), static_cast<u32>(info.type),
        info.size.width, info.size.height, info.size.depth, info.resources.levels,
        info.resources.layers, info.block.width, info.block.height, info.block.depth,
        info.tile_width_spacing, info.layer_stride, info.maybe_unaligned_layer_stride, levels);
}

/// The fields that decide where a texture's levels lie in its guest memory: sets are only
/// extended with levels of textures laid out the same way.
u64 LayoutKey(const ImageInfo& info) {
    const std::array<u32, 13> fields{static_cast<u32>(info.format),
                                     static_cast<u32>(info.type),
                                     info.size.width,
                                     info.size.height,
                                     info.size.depth,
                                     static_cast<u32>(info.resources.levels),
                                     static_cast<u32>(info.resources.layers),
                                     info.block.width,
                                     info.block.height,
                                     info.block.depth,
                                     info.tile_width_spacing,
                                     info.layer_stride,
                                     info.maybe_unaligned_layer_stride};
    return XXH3_64bits(fields.data(), sizeof(fields));
}

/// A level of a texture with this layout, by its guest hashes.
u64 LevelKey(u64 layout, u32 level, std::span<const u64> hashes) {
    return XXH3_64bits_withSeed(hashes.data(), hashes.size_bytes(), layout ^ level);
}

struct SaveJob {
    ImageInfo info;
    std::vector<u8> guest;
    u32 levels;
    std::string dir;
};

/// The background saver. The queue is shared; the rest is the worker's.
struct Saver {
    std::mutex mutex;
    std::condition_variable cv;
    std::deque<SaveJob> queue;

    std::string dir; ///< The folder `sets` were read from
    std::unordered_map<u64, AstcLevelSet> sets;
    std::unordered_multimap<u64, u64> by_level; ///< LevelKey -> set id

    void Run();
    void Load(const std::string& folder);
    void Index(const AstcLevelSet& set);
    void Unindex(const AstcLevelSet& set);
    void Save(const SaveJob& job);
};

void Saver::Run() {
    for (;;) {
        SaveJob job;
        {
            std::unique_lock lock{mutex};
            cv.wait(lock, [this] { return !queue.empty(); });
            job = std::move(queue.front());
            queue.pop_front();
        }
        try {
            Save(job);
        } catch (const std::exception& e) {
            LOG_ERROR(HW_GPU, "BcnExport: saving levels failed: {}", e.what());
        }
    }
}

void Saver::Index(const AstcLevelSet& set) {
    const u64 layout = LayoutKey(set.info);
    for (const AstcSetLevel& level : set.levels) {
        by_level.emplace(LevelKey(layout, level.level, level.guest_hashes), set.id);
    }
}

void Saver::Unindex(const AstcLevelSet& set) {
    const u64 layout = LayoutKey(set.info);
    for (const AstcSetLevel& level : set.levels) {
        auto [it, end] = by_level.equal_range(LevelKey(layout, level.level, level.guest_hashes));
        while (it != end) {
            it = it->second == set.id ? by_level.erase(it) : std::next(it);
        }
    }
}

void Saver::Load(const std::string& folder) {
    if (folder == dir) {
        return;
    }
    dir = folder;
    sets.clear();
    by_level.clear();
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string name = it->path().filename().string();
        if (!name.ends_with(".astc.json")) {
            continue;
        }
        std::ifstream file(it->path(), std::ios::binary);
        const std::string text((std::istreambuf_iterator<char>(file)), {});
        if (auto set = ParseAstcLevelSet(text)) {
            Index(*set);
            const u64 id = set->id;
            sets.insert_or_assign(id, std::move(*set));
        }
    }
}

void Saver::Save(const SaveJob& job) {
    const ImageInfo& info = job.info;
    // Whole, valid levels only: every block written, none with a reserved encoding.
    const auto analysis = AnalyzeAstcGuest(info, job.guest);
    if (!analysis) {
        return;
    }
    std::vector<u32> valid;
    for (u32 level = 0; level < analysis->levels.size(); ++level) {
        if ((job.levels >> level) & 1 && analysis->levels[level].complete) {
            valid.push_back(level);
        }
    }
    if (valid.empty()) {
        return;
    }
    const auto hashes = [&](u32 level) -> const std::vector<u64>& {
        return analysis->levels[level].layer_hashes;
    };
    Load(job.dir);
    const u64 layout = LayoutKey(info);

    // The sets holding any of these levels: saved ones (same layout) and the cache's (same size,
    // levels, layers and sRGB-ness, as its lookups require), joined by id.
    struct Candidate {
        AstcLevelSet* saved = nullptr;
        std::shared_ptr<const BcnCacheEntry> cached;
    };
    std::unordered_map<u64, Candidate> candidates;
    const std::shared_ptr<BcnCache> cache = BcnCache::Get();
    for (const u32 level : valid) {
        auto [it, end] = by_level.equal_range(LevelKey(layout, level, hashes(level)));
        for (; it != end; ++it) {
            if (const auto set = sets.find(it->second); set != sets.end()) {
                candidates[it->second].saved = &set->second;
            }
        }
        if (cache == nullptr) {
            continue;
        }
        for (auto& entry : cache->FindByLevel(level, hashes(level))) {
            if (entry->width == info.size.width && entry->height == info.size.height &&
                entry->levels == static_cast<u32>(info.resources.levels) &&
                entry->layers == static_cast<u32>(info.resources.layers) &&
                entry->srgb == VideoCore::Surface::IsPixelFormatSRGB(info.format)) {
                candidates[entry->key].cached = std::move(entry);
            }
        }
    }
    // A candidate's hashes for a level: what its saved set or cache entry holds (nullptr: neither).
    const auto held = [](const Candidate& candidate, u32 level) -> const std::vector<u64>* {
        if (candidate.cached && candidate.cached->HasLevel(level)) {
            return &candidate.cached->guest_hashes[level];
        }
        if (candidate.saved) {
            if (const AstcSetLevel* const saved = candidate.saved->Find(level)) {
                return &saved->guest_hashes;
            }
        }
        return nullptr;
    };
    // The texture's set: one whose levels in common with these are all equal; of those, the one
    // with the most in common. Levels shared by different textures (small mip levels often are)
    // can't join a texture to another's set: a level it holds that differs rules it out.
    std::optional<u64> chosen;
    size_t chosen_common = 0;
    for (auto& [id, candidate] : candidates) {
        if (candidate.saved == nullptr) {
            if (const auto set = sets.find(id); set != sets.end()) {
                candidate.saved = &set->second;
            }
        }
        size_t common = 0;
        bool equal = true;
        for (u32 level = 0; level < analysis->levels.size() && equal; ++level) {
            const std::vector<u64>* const theirs = held(candidate, level);
            if (theirs == nullptr) {
                continue;
            }
            const bool ours = std::ranges::find(valid, level) != valid.end();
            if (ours) {
                equal = *theirs == hashes(level);
                ++common;
            }
        }
        if (equal && common > 0 &&
            (!chosen || common > chosen_common || (common == chosen_common && id < *chosen))) {
            chosen = id;
            chosen_common = common;
        }
    }
    // None: a new set. Its id comes from its first level, but another texture's set may have
    // started from the same level (a shared mip tail) and have been ruled out above: the id is
    // then rehashed until it names no set, saved or cached. Deterministic, so a later save of
    // this texture finds the new set among the candidates.
    u64 id = 0;
    if (chosen) {
        id = *chosen;
    } else {
        id = AstcLevelSetId(info, valid.front(), hashes(valid.front()));
        const auto taken = [&](u64 key) {
            return candidates.contains(key) || sets.contains(key) ||
                   (cache != nullptr && cache->Find(key) != nullptr);
        };
        while (taken(id)) {
            id = XXH3_64bits(&id, sizeof(id));
        }
    }
    const Candidate target = chosen ? candidates.at(id) : Candidate{};
    std::vector<u32> missing;
    for (const u32 level : valid) {
        if (held(target, level) == nullptr) {
            missing.push_back(level);
        }
    }
    if (missing.empty()) {
        return;
    }

    const fs::path base = fs::path(job.dir) / std::format("{:016x}", id);
    const fs::path json_path = base.string() + ".astc.json";
    const fs::path data_path = base.string() + ".astc";
    AstcLevelSet& set = sets[id];
    std::error_code ec;
    // Its files are gone (converted, then deleted): they start again.
    if (!set.levels.empty() && !fs::exists(json_path, ec)) {
        Unindex(set);
        set.levels.clear();
    }
    if (set.levels.empty()) {
        set.id = id;
        set.info = info;
    } else if (LayoutKey(set.info) != layout) {
        // The cache's set with this id was saved from a texture laid out otherwise (another
        // block height, say): its saved levels can't take these bytes.
        LOG_WARNING(HW_GPU, "BcnExport {:016x}: levels of a texture laid out differently, not saved",
                    id);
        return;
    }
    fs::create_directories(job.dir, ec);
    u64 offset = 0;
    if (!set.levels.empty()) {
        offset = fs::file_size(data_path, ec);
        if (ec) {
            return;
        }
    }
    const GuestLevelLayout guest_layout = CalculateGuestLevelLayout(info);
    std::vector<AstcSetLevel> added;
    {
        std::ofstream data(data_path, std::ios::binary |
                                          (set.levels.empty() ? std::ios::trunc : std::ios::app));
        for (const u32 level : missing) {
            AstcSetLevel& saved = added.emplace_back(AstcSetLevel{.level = level,
                                                                  .guest_hashes = hashes(level)});
            for (s32 layer = 0; layer < info.resources.layers; ++layer) {
                const u64 begin =
                    guest_layout.layer_stride * layer + guest_layout.level_offsets[level];
                const u64 size = guest_layout.level_sizes[level];
                if (begin + size > job.guest.size()) {
                    return;
                }
                data.write(reinterpret_cast<const char*>(job.guest.data() + begin),
                           static_cast<std::streamsize>(size));
                saved.offsets.push_back(offset);
                offset += size;
            }
        }
        if (!data.flush()) {
            return;
        }
    }
    AstcLevelSet updated = set;
    updated.levels.insert(updated.levels.end(), added.begin(), added.end());
    std::ranges::sort(updated.levels, {}, &AstcSetLevel::level);
    // The JSON last, written aside and renamed: a reader never sees levels that aren't there.
    const fs::path json_tmp = json_path.string() + ".tmp";
    {
        std::ofstream file(json_tmp, std::ios::binary | std::ios::trunc);
        if (!(file << SetJsonText(updated)) || !file.flush()) {
            return;
        }
    }
    fs::rename(json_tmp, json_path, ec);
    if (ec) {
        fs::remove(json_tmp, ec);
        return;
    }
    Unindex(set);
    set = std::move(updated);
    Index(set);
    std::string level_list;
    for (const u32 level : missing) {
        level_list += std::format("{}{}", level_list.empty() ? "" : ",", level);
    }
    LOG_INFO(HW_GPU, "BcnExport {:016x}: {} {}x{} levels {} of {} saved ({} layers){}", id,
             info.format, info.size.width, info.size.height, level_list, info.resources.levels,
             info.resources.layers, chosen ? " (added to its set)" : "");
    NoteBcnExportSaved();
}

Saver& GetSaver() {
    // Never destroyed: the detached worker still waits on the condition variable at exit.
    static Saver& saver = *[] {
        auto* const created = new Saver;
        std::thread([created] { created->Run(); }).detach();
        return created;
    }();
    return saver;
}
} // Anonymous namespace

const AstcSetLevel* AstcLevelSet::Find(u32 level) const {
    const auto it = std::ranges::find(levels, level, &AstcSetLevel::level);
    return it != levels.end() ? &*it : nullptr;
}

u64 AstcLevelSetId(const ImageInfo& info, u32 level, std::span<const u64> guest_hashes) {
    return LevelKey(LayoutKey(info), level, guest_hashes);
}

AstcExportKind ClassifyAstcExportJson(std::string_view json) {
    const auto marker = jacinth::json::try_read<ExportMarker>(std::string(json));
    if (!marker) {
        return AstcExportKind::Unknown;
    }
    if (marker->level_set) {
        return AstcExportKind::LevelSet;
    }
    return marker->eden_format ? AstcExportKind::OldWholeTexture : AstcExportKind::Unknown;
}

std::optional<AstcLevelSet> ParseAstcLevelSet(std::string_view text) {
    const auto json = jacinth::json::try_read<SetJson>(std::string(text));
    if (!json || json->level_set != LevelSetVersion) {
        return std::nullopt;
    }
    AstcLevelSet set;
    const auto id = ParseHex(json->id);
    if (!id) {
        return std::nullopt;
    }
    set.id = *id;
    ImageInfo& info = set.info;
    info.format = static_cast<PixelFormat>(json->eden_format);
    info.type = static_cast<ImageType>(json->type);
    info.size = {json->width, json->height, json->depth};
    info.resources.levels = static_cast<s32>(json->levels);
    info.resources.layers = static_cast<s32>(json->layers);
    info.block = {json->block_width, json->block_height, json->block_depth};
    info.num_samples = 1;
    info.tile_width_spacing = json->tile_width_spacing;
    info.layer_stride = json->layer_stride;
    info.maybe_unaligned_layer_stride = json->maybe_unaligned_layer_stride;
    // Malformed files are rejected before any layout or allocation uses their values (the
    // format list is the guest's; sizes, layers and block exponents within what the GPU has).
    if (json->eden_format >= static_cast<u32>(VideoCore::Surface::MaxPixelFormat) ||
        !IsPixelFormatASTC(info.format) || info.type != ImageType::e2D || info.size.width == 0 ||
        info.size.height == 0 || info.size.width > 32768 || info.size.height > 32768 ||
        info.size.depth != 1 || json->levels < 1 || json->levels > 32 || json->layers < 1 ||
        json->layers > 2048 || json->block_width > 5 || json->block_height > 5 ||
        json->block_depth > 5) {
        return std::nullopt;
    }
    for (const SetJsonLevel& level : json->saved) {
        if (level.level >= json->levels || level.guest_hashes.size() != json->layers ||
            level.offsets.size() != json->layers ||
            (!set.levels.empty() && set.levels.back().level >= level.level)) {
            return std::nullopt;
        }
        AstcSetLevel& saved = set.levels.emplace_back(AstcSetLevel{.level = level.level});
        for (const std::string& hex : level.guest_hashes) {
            const auto hash = ParseHex(hex);
            if (!hash) {
                return std::nullopt;
            }
            saved.guest_hashes.push_back(*hash);
        }
        saved.offsets = level.offsets;
    }
    return set;
}

std::optional<std::vector<u8>> AssembleAstcLevelSet(const AstcLevelSet& set,
                                                    std::span<const u8> data) {
    std::vector<u8> guest(CalculateGuestSizeInBytes(set.info));
    const GuestLevelLayout layout = CalculateGuestLevelLayout(set.info);
    for (const AstcSetLevel& level : set.levels) {
        if (level.level >= layout.level_sizes.size()) {
            return std::nullopt;
        }
        const u64 size = layout.level_sizes[level.level];
        for (size_t layer = 0; layer < level.offsets.size(); ++layer) {
            const u64 source = level.offsets[layer];
            const u64 destination = layout.layer_stride * layer + layout.level_offsets[level.level];
            // Subtractive checks: sums of file offsets could wrap.
            if (source > data.size() || size > data.size() - source ||
                destination > guest.size() || size > guest.size() - destination) {
                return std::nullopt;
            }
            std::memcpy(guest.data() + destination, data.data() + source, size);
        }
    }
    return guest;
}

void SaveAstcLevels(const ImageInfo& info, std::span<const u8> guest, u32 read_levels,
                    const std::string& dir) {
    if (!IsPixelFormatASTC(info.format) || info.type != ImageType::e2D || info.num_samples != 1 ||
        read_levels == 0) {
        return;
    }
    Saver& saver = GetSaver();
    {
        std::scoped_lock lock{saver.mutex};
        // A bounded queue: if the worker falls behind, skip rather than pile up memory (the
        // levels are offered again while their texture is in use).
        if (saver.queue.size() >= 256) {
            return;
        }
        saver.queue.push_back(
            SaveJob{info, std::vector<u8>(guest.begin(), guest.end()), read_levels, dir});
    }
    saver.cv.notify_one();
}

} // namespace VideoCommon
