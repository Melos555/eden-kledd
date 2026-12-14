// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <shared_mutex>
#include <span>
#include <stop_token>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "video_core/texture_cache/bcn_pack.h"
#include "video_core/texture_cache/image_info.h"
#include "video_core/texture_cache/util.h"

namespace VideoCommon {

/// Sets the running game, whose cache and exports are used.
void SetBcnTitleId(u64 title_id);
/// A game's BCn cache folder: <Eden data>/bcn/<TITLE ID> (or that subfolder of EDEN_BCN_DIR).
[[nodiscard]] std::string BcnCacheDirForTitle(u64 title_id);
/// Where a game's uncached ASTC textures are exported for conversion:
/// <Eden dump folder>/<TITLE ID>/astc (or that subfolder of EDEN_BCN_EXPORT).
[[nodiscard]] std::string BcnExportDirForTitle(u64 title_id);
/// The running game's cache folder when the BCn cache is on (the bcn_cache_enabled setting,
/// which can be set per game, or EDEN_BCN_DIR); empty otherwise.
[[nodiscard]] std::string BcnCacheDir();
/// The running game's export folder when the BCn cache is on (or EDEN_BCN_EXPORT is set); the
/// cache exports the ASTC textures it doesn't have, ready to convert. Empty otherwise.
[[nodiscard]] std::string BcnExportDir();

/// Counts an ASTC texture exported for conversion (see ExportAstcForBcnCache).
void NoteBcnExportSaved();
/// Textures exported in the current burst, for the status bar: like the shaders being built, the
/// count keeps growing while exports keep coming and returns to 0 two seconds after the last one.
/// Called from one thread (the UI).
[[nodiscard]] int BcnExportsSavedRecently();

/// Block-compressed replacements for ASTC textures, prepared offline (see BcnCacheDir).
/// Entries are keyed by the texture's ASTC blocks (see HashAstcBlocks), so an entry only ever
/// replaces exactly the data it was made from.
enum class BcnFormat : u8 { BC1, BC3, BC4, BC5, BC7 };

/// How the entry's sampled channels map back to the texture's RGBA.
enum class BcnSwizzle : u8 {
    RGBA, ///< As stored.
    R001, ///< BC4 holding red only (the format's default mapping).
    RRR1, ///< BC4 holding a grayscale texture: red goes to green and blue too.
    RG01, ///< BC5 holding red and green, blue 0 (the format's default mapping).
    RG11, ///< BC5 holding red and green, blue 1.
    RGB1, ///< Opaque: alpha reads as 1.
};

/// Bytes per 4x4 block.
[[nodiscard]] constexpr u32 BcnBlockBytes(BcnFormat format) {
    return format == BcnFormat::BC1 || format == BcnFormat::BC4 ? 8 : 16;
}

struct BcnCacheEntry {
    u64 key = 0;
    BcnFormat format = BcnFormat::BC7;
    bool srgb = false;
    BcnSwizzle swizzle = BcnSwizzle::RGBA;
    u32 width = 0;
    u32 height = 0;
    u32 levels = 0;
    u32 layers = 0;
    /// The source ASTC block size (0: not recorded by older packs). The same bytes in another
    /// block size are another texture.
    u32 astc_block_width = 0;
    u32 astc_block_height = 0;
    /// Block hashes per level and layer (HashAstcBlocks), to match partly streamed textures.
    /// A level the set doesn't hold has none.
    std::vector<std::vector<u64>> level_hashes;
    /// Guest hashes per level and layer (AnalyzeAstcGuest): how new textures find the entry.
    /// A level the set doesn't hold has none.
    std::vector<std::vector<u64>> guest_hashes;
    /// Where each level's layers are in the folder's packs. Empty for a level not held.
    std::vector<std::vector<BcnBlobRef>> blobs;
    [[nodiscard]] bool HasLevel(u32 level) const {
        return level < guest_hashes.size() && !guest_hashes[level].empty();
    }
    /// Holds every level.
    [[nodiscard]] bool Complete() const {
        for (u32 level = 0; level < levels; ++level) {
            if (!HasLevel(level)) {
                return false;
            }
        }
        return true;
    }
    /// Set when the texture was replaced in the packs (e.g. re-encoded in another format, or
    /// given more levels) while the game runs: images made from this entry must be recreated,
    /// not refreshed from the new data.
    std::atomic<bool> retired{false};
};

/// Reads entries' blobs from the folder's packs (shared by the entries' readers).
class BcnPayload {
public:
    explicit BcnPayload(std::shared_ptr<BcnPacks> packs_) : packs{std::move(packs_)} {}

    /// Reads dst.size() bytes at `offset` in pack `pack`.
    bool Read(u32 pack, u64 offset, std::span<u8> dst);

private:
    std::shared_ptr<BcnPacks> packs;
};

/// Reads BCn payloads into upload staging memory on a few worker threads, so the reads for many
/// textures run in parallel (an SSD is only fast with several requests in flight) while the GPU
/// thread carries on. The GPU commands that copy from the staging memory are recorded right
/// away; WaitFor(Ticket()) is called before those commands are submitted.
/// Fills that failed so far (any image): readers that trust earlier results check it.
[[nodiscard]] std::atomic<u64>& BcnFillFailures();

class BcnFillWorkers {
public:
    struct Piece {
        u32 pack;
        u64 payload_offset;
        u8* destination; ///< In staging memory
        size_t size;
        u64 checksum; ///< XXH3-64 the bytes must have (BcnBlobRef::checksum)
    };

    explicit BcnFillWorkers(size_t num_threads);
    ~BcnFillWorkers();

    /// Queues the reads of one texture's pieces. If they can't be read or their bytes don't
    /// match their checksums, its pieces are filled with zeros (the image stays defined: black,
    /// like a level the guest hasn't streamed) and `failed` is set, for the image to be replaced
    /// by the guest's. direct_reads: the destinations are cached memory, so files are read
    /// straight into them (write-combined memory, slow to read back for the checksums, gets a
    /// read into ordinary memory and one copy instead).
    void Enqueue(BcnPayload&& file, std::vector<Piece>&& pieces, bool direct_reads, std::string name,
                 std::shared_ptr<std::atomic<bool>> failed);
    /// Identifies the work queued so far.
    [[nodiscard]] u64 Ticket() const;
    /// Waits until all work queued before `ticket` was taken is done.
    void WaitFor(u64 ticket);

private:
    struct Job {
        u64 id;
        BcnPayload file;
        std::vector<Piece> pieces;
        bool direct_reads;
        std::string name;
        std::shared_ptr<std::atomic<bool>> failed;
    };
    void Run(std::stop_token stop);

    mutable std::mutex mutex;
    std::condition_variable_any work_cv;
    std::condition_variable done_cv;
    std::deque<Job> queue;
    std::set<u64> outstanding;
    u64 next_id = 0;
    std::vector<std::jthread> threads;
};

/// What the texture cache decided when creating an image: the entry and per-level states
/// (see ImageBase::bcn_levels).
struct BcnCreation {
    std::shared_ptr<const BcnCacheEntry> entry;
    std::vector<u8> level_states;
    /// The levels whose guest data is known to equal the entry's: [first, end).
    u32 verified_first = 0;
    u32 verified_end = 0;
};

/// An entry whose guest data equals a texture's in levels [first, end) (every level, or the
/// ones the texture's views can sample).
struct BcnMatch {
    std::shared_ptr<const BcnCacheEntry> entry;
    u32 first = 0;
    u32 end = 0;
};

class BcnCache {
public:
    /// The cache for BcnCacheDir(), or nullptr when there is none. Changing the folder starts a
    /// new cache; the earlier one is freed when its last user lets go of it. Images own the
    /// entries they were made from, so those outlive their cache.
    static std::shared_ptr<BcnCache> Get();

    ~BcnCache();
    BcnCache(const BcnCache&) = delete;
    BcnCache& operator=(const BcnCache&) = delete;

    [[nodiscard]] std::shared_ptr<const BcnCacheEntry> Find(u64 key) const;
    /// Finds the entry whose levels all have these guest hashes (AnalyzeAstcGuest).
    [[nodiscard]] std::shared_ptr<const BcnCacheEntry> FindByLevels(
        std::span<const std::vector<u64>> guest_hashes) const;

    /// Finds an entry with guest_hashes.size() levels whose levels [first, end) have these guest
    /// hashes (the others aren't compared: the levels a texture's views can't sample). Of those `usable` accepts (levels shared by several entries, a mip
    /// tail say, can belong to textures of another size or format), the one holding the most
    /// levels (level sets may lack some).
    [[nodiscard]] std::shared_ptr<const BcnCacheEntry> FindByLevelRange(
        std::span<const std::vector<u64>> guest_hashes, u32 first, u32 end,
        const std::function<bool(const BcnCacheEntry&)>& usable) const;

    /// The entries (complete or not) that hold this level with these guest hashes.
    [[nodiscard]] std::vector<std::shared_ptr<const BcnCacheEntry>> FindByLevel(
        u32 level, std::span<const u64> guest_hashes) const;
    /// Reads the entry's blobs (opened as they're read, on the reading thread).
    [[nodiscard]] BcnPayload OpenPayload(const BcnCacheEntry& entry) const;

    /// The folder this cache reads (its bcn.src lists the game's source ranges: bcn_source.h).
    [[nodiscard]] const std::string& Dir() const noexcept {
        return dir;
    }

    /// Reads these textures' blobs ahead on a background thread (into the OS file cache), so
    /// they're in memory when the game creates the textures. Each texture once per cache; ids the
    /// cache doesn't hold are skipped. Called when the game reads the data they come from.
    void Prefetch(std::span<const u64> ids);

    /// Where a texture's prefetch stands (diagnostics): never queued, queued and still being
    /// read, or read; with the milliseconds since it was queued and since it was read.
    struct PrefetchStatus {
        enum class Kind { Never, Pending, Ready } kind = Kind::Never;
        double queued_ms_ago = 0.0;
        double ready_ms_ago = 0.0;
    };
    [[nodiscard]] PrefetchStatus GetPrefetchStatus(u64 id);

    /// Counters for the periodic log line.
    enum class Event {
        CreatedHit,
        CreatedMiss,
        Refreshed,
        Stale,
        Rejected,
        Upgraded ///< An ASTC image whose guest data became a cached texture
    };
    void Count(Event event);

private:
    explicit BcnCache(const std::string& dir);

    /// Adds the pack index's textures that are new or changed since it was last read. Textures
    /// converted while the game runs are picked up by a background thread that calls this when
    /// the folder changes.
    void Scan();
    /// Deletes the files of the older one-file-per-texture layout (<key>.dds, <key>.bcn.json and
    /// .bcn_index), which this version doesn't read, unless another program holds the folder
    /// (it may be converting them into packs).
    void RemoveOldLayout();
    /// The pack index's textures that are new or changed since it was last read.
    void ReadPacks(std::vector<std::unique_ptr<BcnCacheEntry>>& found);
    /// The owner of an indexed entry (the lookup maps hold plain pointers to current entries).
    /// Called with the lock held.
    [[nodiscard]] std::shared_ptr<const BcnCacheEntry> Owner(const BcnCacheEntry* entry) const;

    std::string dir;
    /// Entries are only added (never removed or changed), under an exclusive lock; lookups take
    /// a shared one. Entry pointers stay valid as the maps grow.
    mutable std::shared_mutex lock;
    /// Shared with the images made from them: an entry replaced in the packs is dropped from
    /// here and freed when the last such image is.
    std::unordered_map<u64, std::shared_ptr<BcnCacheEntry>> entries;
    /// Entries replaced in the packs so far, for the log.
    size_t num_replaced = 0;
    /// Complete entries by all their levels' guest hashes (LevelsKey), for FindByLevels.
    std::unordered_map<u64, const BcnCacheEntry*> by_levels;
    /// Entries by each of their held levels (LevelKey), for FindByLevelRange.
    std::unordered_multimap<u64, const BcnCacheEntry*> by_level;
    /// Used by Scan only: the folder's last change time.
    std::filesystem::file_time_type last_scan_time{};
    /// The packs' reader, shared with the entries' payloads, and the modification time
    /// of the pack index last read (-1: none yet).
    std::shared_ptr<BcnPacks> packs;
    s64 pack_index_time = -1;
    size_t last_replaced = 0;
    std::atomic<u64> counters[6]{};
    /// Wakes the folder watcher when the cache is destroyed.
    std::mutex watch_mutex;
    std::condition_variable_any watch_cv;

    /// Prefetch: blobs waiting to be read, the textures queued so far, and totals for the log.
    struct PrefetchBlob {
        u32 pack;
        u64 offset;
        u64 size;
        u64 id; ///< the texture it belongs to
    };
    struct PrefetchTexture {
        std::chrono::steady_clock::time_point queued;
        std::chrono::steady_clock::time_point ready;
        u32 blobs_left = 0;
    };
    std::mutex prefetch_mutex;
    std::condition_variable_any prefetch_cv;
    std::deque<PrefetchBlob> prefetch_queue;
    std::unordered_map<u64, PrefetchTexture> prefetched;
    u64 prefetch_textures = 0;
    u64 prefetch_bytes = 0;
    double prefetch_ms = 0.0;
    /// The prefetch reader, started on first use; stopped before the members it uses.
    std::jthread prefetcher;

    /// The folder watcher; declared last, so it's stopped before what it uses is destroyed.
    std::jthread watcher;
};

} // namespace VideoCommon
