// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <iterator>
#include <mutex>
#include <optional>
#include <string_view>
#include <thread>
#include <unordered_map>

#define XXH_INLINE_ALL
#include <xxhash.h>
#include "common/fs/path_util.h"
#include "common/logging.h"
#include "common/settings.h"
#include "video_core/texture_cache/bcn_cache.h"
#include "video_core/frame_diag.h"

namespace VideoCommon {
namespace {
/// One hash over all level and layer block hashes, for FindByLevels.
u64 LevelsKey(std::span<const std::vector<u64>> level_hashes) {
    std::vector<u64> all;
    for (const auto& level : level_hashes) {
        all.insert(all.end(), level.begin(), level.end());
    }
    return XXH3_64bits(all.data(), all.size() * sizeof(u64));
}

/// One level's guest hashes (all layers), with its level number, for FindByLevelRange.
u64 LevelKey(u32 level, const std::vector<u64>& layer_hashes) {
    return XXH3_64bits_withSeed(layer_hashes.data(), layer_hashes.size() * sizeof(u64), level);
}

} // Anonymous namespace

namespace {
std::atomic<u64> bcn_title_id{0};

std::string TitleFolder(u64 title_id) {
    return std::format("{:016X}", title_id);
}

/// The running game's folder, cached: this runs on every cache lookup.
std::string RunningGameDir(std::string (*for_title)(u64)) {
    const u64 title_id = bcn_title_id.load(std::memory_order_relaxed);
    if (title_id == 0) {
        return {};
    }
    static std::mutex mutex;
    static std::unordered_map<std::string (*)(u64), std::pair<u64, std::string>> cached;
    std::scoped_lock lock{mutex};
    auto& [cached_title, dir] = cached[for_title];
    if (cached_title != title_id) {
        cached_title = title_id;
        dir = for_title(title_id);
    }
    return dir;
}
} // Anonymous namespace

namespace {
std::atomic<int> exports_saved{0};
std::atomic<s64> last_export_ns{0};
} // Anonymous namespace

void NoteBcnExportSaved() {
    last_export_ns.store(std::chrono::steady_clock::now().time_since_epoch().count(),
                         std::memory_order_relaxed);
    exports_saved.fetch_add(1, std::memory_order_relaxed);
}

int BcnExportsSavedRecently() {
    static int burst_base = 0;
    const int saved = exports_saved.load(std::memory_order_relaxed);
    const auto since_last = std::chrono::steady_clock::now().time_since_epoch() -
                            std::chrono::steady_clock::duration(
                                last_export_ns.load(std::memory_order_relaxed));
    if (since_last > std::chrono::seconds(2)) {
        burst_base = saved;
    }
    return saved - burst_base;
}

void SetBcnTitleId(u64 title_id) {
    bcn_title_id.store(title_id, std::memory_order_relaxed);
}

std::string BcnCacheDirForTitle(u64 title_id) {
    if (const char* const env = std::getenv("EDEN_BCN_DIR")) {
        return (std::filesystem::path(env) / TitleFolder(title_id)).string();
    }
    return Common::FS::PathToUTF8String(
        Common::FS::GetEdenPath(Common::FS::EdenPath::EdenDir) / "bcn" / TitleFolder(title_id));
}

std::string BcnExportDirForTitle(u64 title_id) {
    if (const char* const env = std::getenv("EDEN_BCN_EXPORT")) {
        return (std::filesystem::path(env) / TitleFolder(title_id)).string();
    }
    return Common::FS::PathToUTF8String(Common::FS::GetEdenPath(Common::FS::EdenPath::DumpDir) /
                                        TitleFolder(title_id) / "astc");
}

std::string BcnCacheDir() {
    if (!Settings::values.bcn_cache_enabled.GetValue() && !std::getenv("EDEN_BCN_DIR")) {
        return {};
    }
    return RunningGameDir(&BcnCacheDirForTitle);
}

std::string BcnExportDir() {
    if (!Settings::values.bcn_cache_enabled.GetValue() && !std::getenv("EDEN_BCN_EXPORT")) {
        return {};
    }
    return RunningGameDir(&BcnExportDirForTitle);
}

std::shared_ptr<BcnCache> BcnCache::Get() {
    static std::mutex mutex;
    static std::string current_dir;
    static std::shared_ptr<BcnCache> cache;
    const std::string dir = BcnCacheDir();
    std::shared_ptr<BcnCache> previous; // released after the lock, as it may stop threads
    std::scoped_lock lk{mutex};
    if (dir != current_dir) {
        current_dir = dir;
        previous = std::exchange(cache, dir.empty() ? nullptr
                                                    : std::shared_ptr<BcnCache>(new BcnCache(dir)));
    }
    return cache;
}

// The watcher (the last member) is stopped and joined first; its wait ends on the stop request.
BcnCache::~BcnCache() = default;

BcnCache::PrefetchStatus BcnCache::GetPrefetchStatus(u64 id) {
    std::scoped_lock pk{prefetch_mutex};
    const auto it = prefetched.find(id);
    if (it == prefetched.end()) {
        return {};
    }
    const auto now = std::chrono::steady_clock::now();
    const auto ms = [now](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double, std::milli>(now - t).count();
    };
    PrefetchStatus status;
    status.queued_ms_ago = ms(it->second.queued);
    if (it->second.blobs_left == 0) {
        status.kind = PrefetchStatus::Kind::Ready;
        status.ready_ms_ago = ms(it->second.ready);
    } else {
        status.kind = PrefetchStatus::Kind::Pending;
    }
    return status;
}

void BcnCache::Prefetch(std::span<const u64> ids) {
    std::vector<PrefetchBlob> blobs;
    {
        std::shared_lock lk{lock};
        std::scoped_lock pk{prefetch_mutex};
        for (const u64 id : ids) {
            const auto it = entries.find(id);
            if (it == entries.end() || prefetched.contains(id)) {
                continue;
            }
            PrefetchTexture& texture = prefetched[id];
            texture.queued = std::chrono::steady_clock::now();
            const BcnCacheEntry& entry = *it->second;
            ++prefetch_textures;
            for (u32 level = 0; level < entry.levels && level < entry.blobs.size(); ++level) {
                const u64 width = (std::max)(1U, entry.width >> level);
                const u64 height = (std::max)(1U, entry.height >> level);
                const u64 size = ((width + 3) / 4) * ((height + 3) / 4) * BcnBlockBytes(entry.format);
                for (const BcnBlobRef& blob : entry.blobs[level]) {
                    blobs.push_back({blob.pack, blob.offset, size, id});
                    ++texture.blobs_left;
                }
            }
            if (texture.blobs_left == 0) {
                texture.ready = texture.queued;
            }
        }
        if (blobs.empty()) {
            return;
        }
        prefetch_queue.insert(prefetch_queue.end(), blobs.begin(), blobs.end());
        if (!prefetcher.joinable()) {
            // One thread: reads ahead in the background without crowding the game's own reads.
            prefetcher = std::jthread([this](std::stop_token stop) {
                std::vector<u8> scratch(4ULL << 20);
                u64 logged_textures = 0;
                for (;;) {
                    PrefetchBlob blob;
                    {
                        std::unique_lock qk{prefetch_mutex};
                        if (!prefetch_cv.wait_for(qk, stop, std::chrono::seconds(2),
                                                  [this] { return !prefetch_queue.empty(); })) {
                            if (stop.stop_requested()) {
                                return;
                            }
                            if (prefetch_textures != logged_textures) {
                                LOG_INFO(HW_GPU,
                                         "BCn prefetch: {} textures queued from game file reads, "
                                         "{} MiB read ahead in {:.0f} ms",
                                         prefetch_textures, prefetch_bytes >> 20, prefetch_ms);
                                logged_textures = prefetch_textures;
                            }
                            continue;
                        }
                        blob = prefetch_queue.front();
                        prefetch_queue.pop_front();
                    }
                    const auto start = std::chrono::steady_clock::now();
                    for (u64 done = 0; done < blob.size && !stop.stop_requested();) {
                        const u64 chunk = (std::min<u64>)(blob.size - done, scratch.size());
                        if (!packs->Read(blob.pack, blob.offset + done,
                                         std::span{scratch.data(), static_cast<size_t>(chunk)})) {
                            break;
                        }
                        done += chunk;
                    }
                    const auto now = std::chrono::steady_clock::now();
                    std::scoped_lock qk{prefetch_mutex};
                    if (PrefetchTexture& texture = prefetched[blob.id]; --texture.blobs_left == 0) {
                        texture.ready = now;
                    }
                    prefetch_bytes += blob.size;
                    prefetch_ms += std::chrono::duration<double, std::milli>(now - start).count();
                }
            });
        }
    }
    prefetch_cv.notify_one();
}

BcnCache::BcnCache(const std::string& dir_)
    : dir{dir_}, packs{std::make_shared<BcnPacks>(dir_)} {
    Scan();
    LOG_INFO(HW_GPU, "BCn cache: {} textures from {}", entries.size(), dir);
    // Pick up textures converted while the game runs: check the folder every 2 seconds and read
    // the pack index again when it changed.
    watcher = std::jthread([this](std::stop_token stop) {
        RemoveOldLayout();
        for (;;) {
            {
                std::unique_lock lk{watch_mutex};
                watch_cv.wait_for(lk, stop, std::chrono::seconds(2), [] { return false; });
            }
            if (stop.stop_requested()) {
                return;
            }
            std::error_code ec;
            const auto time = std::filesystem::last_write_time(dir, ec);
            if (!ec && time != last_scan_time) {
                const size_t before = [this] {
                    std::shared_lock lk{lock};
                    return entries.size();
                }();
                Scan();
                std::shared_lock lk{lock};
                if (entries.size() != before) {
                    LOG_INFO(HW_GPU, "BCn cache: {} new textures (now {})",
                             entries.size() - before, entries.size());
                }
                if (num_replaced != last_replaced) {
                    LOG_INFO(HW_GPU, "BCn cache: {} textures replaced in the packs",
                             num_replaced - last_replaced);
                    last_replaced = num_replaced;
                }
            }
        }
    });
}

void BcnCache::Scan() {
    std::error_code ec;
    last_scan_time = std::filesystem::last_write_time(dir, ec);
    std::vector<std::unique_ptr<BcnCacheEntry>> found;
    ReadPacks(found);
    std::unique_lock lk{lock};
    for (auto& owned : found) {
        auto& slot = entries[owned->key];
        if (slot) {
            // Replaced in the packs: retire the old entry (images using it get recreated) and
            // drop it from the lookup.
            slot->retired = true;
            const BcnCacheEntry* const old = slot.get();
            if (const auto it = by_levels.find(LevelsKey(old->guest_hashes));
                it != by_levels.end() && it->second == old) {
                by_levels.erase(it);
            }
            for (u32 level = 0; level < old->guest_hashes.size(); ++level) {
                auto [it, end] = by_level.equal_range(LevelKey(level, old->guest_hashes[level]));
                while (it != end) {
                    it = it->second == old ? by_level.erase(it) : std::next(it);
                }
            }
            ++num_replaced; // freed with the last image made from it
        }
        slot = std::move(owned);
        const BcnCacheEntry& e = *slot;
        // Only entries with every level match whole textures.
        if (e.Complete()) {
            by_levels.insert_or_assign(LevelsKey(e.guest_hashes), &e);
        }
        for (u32 level = 0; level < e.levels; ++level) {
            if (e.HasLevel(level)) {
                by_level.emplace(LevelKey(level, e.guest_hashes[level]), &e);
            }
        }
    }
}

void BcnCache::RemoveOldLayout() {
    std::error_code ec;
    std::vector<std::filesystem::path> old;
    for (const auto& file : std::filesystem::directory_iterator(dir, ec)) {
        const std::string name = file.path().filename().string();
        if (file.is_regular_file(ec) &&
            (name.ends_with(".dds") || name.ends_with(".bcn.json") ||
             name.starts_with(".bcn_index"))) {
            old.push_back(file.path());
        }
    }
    if (old.empty()) {
        return;
    }
    // Holding the folder as its writer: a tool converting these files into packs holds it too.
    const auto writer = BcnPackWriter::Open(dir);
    if (!writer) {
        LOG_INFO(HW_GPU, "BCn cache: {} files of the older layout left in place for now",
                 old.size());
        return;
    }
    size_t removed = 0;
    for (const auto& path : old) {
        removed += std::filesystem::remove(path, ec) ? 1 : 0;
    }
    LOG_INFO(HW_GPU, "BCn cache: removed {} files of the older one-file-per-texture layout "
                     "(this version reads packs only)",
             removed);
}

void BcnCache::ReadPacks(std::vector<std::unique_ptr<BcnCacheEntry>>& found) {
    std::error_code ec;
    const auto time = std::filesystem::last_write_time(std::filesystem::path(dir) / BcnPackIndexName, ec);
    const s64 index_time = ec ? -1 : static_cast<s64>(time.time_since_epoch().count());
    if (index_time == pack_index_time) {
        return;
    }
    pack_index_time = index_time;
    auto index = ReadBcnPackIndex(dir);
    if (!index) {
        return;
    }
    for (BcnPackTexture& texture : index->textures) {
        if (!std::ranges::any_of(texture.level_data, &BcnPackLevel::Held)) {
            continue;
        }
        auto owned = std::make_unique<BcnCacheEntry>();
        BcnCacheEntry& entry = *owned;
        entry.key = texture.id;
        entry.format = texture.format;
        entry.srgb = texture.srgb;
        entry.swizzle = texture.swizzle;
        entry.width = texture.width;
        entry.height = texture.height;
        entry.levels = texture.levels;
        entry.layers = texture.layers;
        entry.astc_block_width = texture.astc_block_width;
        entry.astc_block_height = texture.astc_block_height;
        for (BcnPackLevel& level : texture.level_data) {
            entry.level_hashes.push_back(std::move(level.block_hashes));
            entry.guest_hashes.push_back(std::move(level.guest_hashes));
            entry.blobs.push_back(std::move(level.blobs));
        }
        // Unchanged textures keep their entry (and the images made from it).
        {
            std::shared_lock lk{lock};
            if (const auto it = entries.find(entry.key); it != entries.end()) {
                const BcnCacheEntry& old = *it->second;
                if (old.format == entry.format && old.swizzle == entry.swizzle &&
                    old.astc_block_width == entry.astc_block_width &&
                    old.astc_block_height == entry.astc_block_height &&
                    old.guest_hashes == entry.guest_hashes && old.blobs == entry.blobs) {
                    continue;
                }
            }
        }
        found.push_back(std::move(owned));
    }
}

std::shared_ptr<const BcnCacheEntry> BcnCache::Owner(const BcnCacheEntry* entry) const {
    // Only current entries are indexed, and entries are keyed by their key.
    return entries.at(entry->key);
}

std::shared_ptr<const BcnCacheEntry> BcnCache::FindByLevels(
    std::span<const std::vector<u64>> guest_hashes) const {
    const u64 key = LevelsKey(guest_hashes);
    std::shared_lock lk{lock};
    const auto it = by_levels.find(key);
    if (it == by_levels.end() ||
        !std::ranges::equal(it->second->guest_hashes, guest_hashes)) {
        return nullptr;
    }
    return Owner(it->second);
}

std::shared_ptr<const BcnCacheEntry> BcnCache::FindByLevelRange(
    std::span<const std::vector<u64>> guest_hashes, u32 first, u32 end,
    const std::function<bool(const BcnCacheEntry&)>& usable) const {
    if (first >= end || end > guest_hashes.size()) {
        return nullptr;
    }
    std::shared_lock lk{lock};
    auto [it, it_end] = by_level.equal_range(LevelKey(first, guest_hashes[first]));
    const BcnCacheEntry* best = nullptr;
    u32 best_levels = 0;
    for (; it != it_end; ++it) {
        const BcnCacheEntry* const entry = it->second;
        if (entry->guest_hashes.size() != guest_hashes.size()) {
            continue;
        }
        // A level the entry doesn't hold has no hashes, so it never compares equal.
        bool equal = true;
        for (u32 level = first; level < end && equal; ++level) {
            equal = entry->guest_hashes[level] == guest_hashes[level];
        }
        if (!equal || !usable(*entry)) {
            continue;
        }
        const u32 held = static_cast<u32>(std::ranges::count_if(
            entry->guest_hashes, [](const std::vector<u64>& level) { return !level.empty(); }));
        if (best == nullptr || held > best_levels) {
            best = entry;
            best_levels = held;
        }
    }
    return best ? Owner(best) : nullptr;
}

std::vector<std::shared_ptr<const BcnCacheEntry>> BcnCache::FindByLevel(
    u32 level, std::span<const u64> guest_hashes) const {
    std::vector<std::shared_ptr<const BcnCacheEntry>> found;
    const std::vector<u64> hashes(guest_hashes.begin(), guest_hashes.end());
    std::shared_lock lk{lock};
    auto [it, it_end] = by_level.equal_range(LevelKey(level, hashes));
    for (; it != it_end; ++it) {
        if (it->second->HasLevel(level) && it->second->guest_hashes[level] == hashes) {
            found.push_back(Owner(it->second));
        }
    }
    return found;
}

std::shared_ptr<const BcnCacheEntry> BcnCache::Find(u64 key) const {
    std::shared_lock lk{lock};
    const auto it = entries.find(key);
    return it == entries.end() ? nullptr : it->second;
}

bool BcnPayload::Read(u32 pack, u64 offset, std::span<u8> dst) {
    VideoCore::FrameDiag::ScopedTimer timer{VideoCore::FrameDiag::Counter::BcnReadUs};
    VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::BcnReadBytes, dst.size());
    if (!VideoCore::FrameDiag::Enabled()) {
        return packs->Read(pack, offset, dst);
    }
    // Reads of data already in the OS file cache (read ahead, or read before) apart from the
    // ones from disk: the time each takes says which one the fill workers wait on.
    const std::optional<bool> cached = packs->IsCached(pack, offset, dst.size());
    const auto start = std::chrono::steady_clock::now();
    const bool read = packs->Read(pack, offset, dst);
    if (cached && *cached) {
        VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::BcnReadCachedBytes, dst.size());
        VideoCore::FrameDiag::Add(
            VideoCore::FrameDiag::Counter::BcnReadCachedUs,
            static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(
                                 std::chrono::steady_clock::now() - start)
                                 .count()));
    }
    return read;
}

std::atomic<u64>& BcnFillFailures() {
    static std::atomic<u64> failures{0};
    return failures;
}

BcnFillWorkers::BcnFillWorkers(size_t num_threads) {
    for (size_t i = 0; i < num_threads; ++i) {
        threads.emplace_back([this](std::stop_token stop) { Run(stop); });
    }
}

BcnFillWorkers::~BcnFillWorkers() {
    for (auto& thread : threads) {
        thread.request_stop();
    }
    work_cv.notify_all();
    threads.clear(); // joins
}

void BcnFillWorkers::Enqueue(BcnPayload&& file, std::vector<Piece>&& pieces, bool direct_reads,
                             std::string name, std::shared_ptr<std::atomic<bool>> failed) {
    {
        std::scoped_lock lk{mutex};
        const u64 id = next_id++;
        outstanding.insert(id);
        queue.push_back(
            Job{id, std::move(file), std::move(pieces), direct_reads, std::move(name),
                std::move(failed)});
    }
    work_cv.notify_one();
}

u64 BcnFillWorkers::Ticket() const {
    std::scoped_lock lk{mutex};
    return next_id;
}

void BcnFillWorkers::WaitFor(u64 ticket) {
    std::unique_lock lk{mutex};
    if (outstanding.empty() || *outstanding.begin() >= ticket) {
        return;
    }
    VideoCore::FrameDiag::ScopedTimer timer{VideoCore::FrameDiag::Counter::BcnFillWaitUs};
    done_cv.wait(lk, [&] { return outstanding.empty() || *outstanding.begin() >= ticket; });
}

void BcnFillWorkers::Run(std::stop_token stop) {
    std::vector<u8> scratch;
    for (;;) {
        std::optional<Job> job;
        {
            std::unique_lock lk{mutex};
            if (!work_cv.wait(lk, stop, [&] { return !queue.empty(); })) {
                return;
            }
            job.emplace(std::move(queue.front()));
            queue.pop_front();
        }
        // Fails only when a pack vanished, shrank or was damaged.
        bool read = true;
        for (size_t i = 0; read && i < job->pieces.size(); ++i) {
            const Piece& piece = job->pieces[i];
            if (!job->direct_reads && scratch.size() < piece.size) {
                scratch.resize(piece.size);
            }
            u8* const target = job->direct_reads ? piece.destination : scratch.data();
            read = job->file.Read(piece.pack, piece.payload_offset,
                                  std::span<u8>(target, piece.size));
            if (!read) {
                LOG_ERROR(HW_GPU, "BCn cache payload read failed: {}", job->name);
            } else if (XXH3_64bits(target, piece.size) != piece.checksum) {
                LOG_ERROR(HW_GPU, "BCn cache payload damaged (checksum): {} in {}", job->name,
                          BcnPackName(piece.pack));
                read = false;
            } else if (!job->direct_reads) {
                std::memcpy(piece.destination, scratch.data(), piece.size);
            }
        }
        if (!read) {
            // Every piece, the ones read too: the texture is black rather than part of another
            // file, until the image is replaced by the guest's own.
            for (const Piece& piece : job->pieces) {
                std::memset(piece.destination, 0, piece.size);
            }
            job->failed->store(true, std::memory_order_release);
            BcnFillFailures().fetch_add(1, std::memory_order_release);
        }
        {
            std::scoped_lock lk{mutex};
            outstanding.erase(job->id);
        }
        done_cv.notify_all();
    }
}

BcnPayload BcnCache::OpenPayload(const BcnCacheEntry&) const {
    return BcnPayload{packs};
}

void BcnCache::Count(Event event) {
    static constexpr const char* names[] = {"hit at creation", "miss at creation", "refreshed",
                                            "stale (back to ASTC)", "rejected",
                                            "upgraded (ASTC became a cached texture)"};
    const size_t index = static_cast<size_t>(event);
    const u64 count = ++counters[index];
    u64 power = 1;
    while (power < count) {
        power *= 10;
    }
    if (power == count) {
        LOG_INFO(HW_GPU,
                 "BCn cache: {} x{} (hits {}, misses {}, upgraded later {}, refreshed {}, "
                 "stale {})",
                 names[index], count, counters[0].load(), counters[1].load(), counters[5].load(),
                 counters[2].load(), counters[3].load());
    }
}

} // namespace VideoCommon
