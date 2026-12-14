// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "common/common_types.h"

namespace VideoCommon {

/// A game's BCn cache folder holds its textures in a few pack files and one index:
///
///   bcn.idx          the index (below); replaced whole (written aside, then renamed)
///   bcn-NNNN.pack    raw BC blocks, appended; NNNN is the pack's number (decimal, 4+ digits)
///   bcn.lock         held (OS file lock) by the one writer at a time
///
/// A pack holds blobs: one level of one layer of a texture, its BC blocks in row order with no
/// header. A blob is stored once and shared by every texture with the same level (same ASTC
/// block size, sRGB-ness, level size and block hash, encoded in the same BC format and channel
/// mapping with the same encoding description). Packs stay
/// below 4 GiB (offsets are 32-bit; FAT32 limit); a full pack is followed by the next number.
/// Pack numbers are never reused: compaction writes new packs, then the index, then removes the
/// old packs.
///
/// Index (all little-endian, no padding):
///   char[4] "BCNP", u32 version (1)
///   u32 pack count, then per pack: u32 number, u64 size (bytes the index refers to; a pack
///       may be longer, e.g. after an interrupted write)
///   u32 encoding count, then per encoding: u16 size, that many bytes of UTF-8 text. How
///       levels were encoded (settings, encoder and its version), written by the tool that
///       encoded them for its own re-encoding decisions; Eden doesn't interpret it, but blobs
///       are only shared between levels with the same text. Each distinct text once.
///   u32 texture count, then per texture:
///     u64 id, u8 ASTC block width, u8 ASTC block height (texels; one of the ASTC 2D block
///     sizes, 4x4 to 12x12), u32 width, u32 height, u8 levels, u16 layers,
///     u8 BC format (BcnFormat), u8 sRGB, u8 channel mapping (BcnSwizzle),
///     u32 levels held (bit per level), then per held level (ascending):
///       u32 encoding (its number in the encodings above),
///       then per layer: u64 block hash (HashAstcBlocks), u64 guest hash (AnalyzeAstcGuest),
///         u32 pack number, u32 offset, u64 XXH3-64 of the blob's bytes
///   u64 XXH3-64 of every byte before it
/// A blob's size follows from the texture: ceil(w/4) * ceil(h/4) * (8 for BC1/BC4, else 16),
/// w and h being the level's size (the texture's halved per level, at least 1).
enum class BcnFormat : u8;
enum class BcnSwizzle : u8;

inline constexpr const char* BcnPackIndexName = "bcn.idx";
[[nodiscard]] std::string BcnPackName(u32 number);

struct BcnBlobRef {
    u32 pack = 0;
    u64 offset = 0;
    u64 checksum = 0; ///< XXH3-64 of its bytes, checked when read

    [[nodiscard]] bool operator==(const BcnBlobRef&) const = default;
};

struct BcnPackLevel {
    /// Per layer; all empty for a level the texture doesn't hold.
    std::vector<u64> block_hashes;
    std::vector<u64> guest_hashes;
    std::vector<BcnBlobRef> blobs;
    std::string encoding; ///< how it was encoded (the index's encoding text)

    [[nodiscard]] bool Held() const {
        return !blobs.empty();
    }
};

struct BcnPackTexture {
    u64 id = 0;
    u8 astc_block_width = 0;
    u8 astc_block_height = 0;
    u32 width = 0;
    u32 height = 0;
    u32 levels = 0;
    u32 layers = 0;
    BcnFormat format{};
    bool srgb = false;
    BcnSwizzle swizzle{};
    std::vector<BcnPackLevel> level_data; ///< one per level

    [[nodiscard]] bool Complete() const;
};

struct BcnPackIndex {
    std::vector<std::pair<u32, u64>> packs; ///< number, size
    std::vector<BcnPackTexture> textures;
};

/// Bytes of one layer of a level.
[[nodiscard]] u64 BcnLevelBytes(BcnFormat format, u32 width, u32 height, u32 level);

/// The folder's index; nullopt when it has none or it's damaged (then the folder has no packed
/// textures). Textures whose blobs lie outside their packs' sizes are left out.
[[nodiscard]] std::optional<BcnPackIndex> ReadBcnPackIndex(const std::string& dir);

/// Reads blobs from a folder's packs, from any thread: each pack is opened once and read at
/// offsets (no shared file position).
class BcnPacks {
public:
    explicit BcnPacks(std::string dir);
    ~BcnPacks();
    BcnPacks(const BcnPacks&) = delete;
    BcnPacks& operator=(const BcnPacks&) = delete;

    bool Read(u32 pack, u64 offset, std::span<u8> dst);

    /// Whether every page of the range is in the OS file cache (diagnostics; Linux only,
    /// nullopt elsewhere or on failure).
    [[nodiscard]] std::optional<bool> IsCached(u32 pack, u64 offset, u64 size);

private:
    struct Handle;
    Handle* Get(u32 pack);

    std::string dir;
    std::mutex mutex;
    std::unordered_map<u32, std::unique_ptr<Handle>> handles;
};

/// Adds textures to a folder's packs and index. One writer per folder at a time: Open fails
/// while another holds the folder's lock. Writes reach the index on Commit (and on destruction).
/// Thread-safe.
class BcnPackWriter {
public:
    /// nullptr when another writer holds the folder or it can't be written.
    static std::unique_ptr<BcnPackWriter> Open(const std::string& dir);
    ~BcnPackWriter();
    BcnPackWriter(const BcnPackWriter&) = delete;
    BcnPackWriter& operator=(const BcnPackWriter&) = delete;

    [[nodiscard]] std::optional<BcnPackTexture> Find(u64 id) const;

    struct NewLevel {
        u32 level = 0;
        std::vector<u64> block_hashes; ///< per layer
        std::vector<u64> guest_hashes; ///< per layer
        std::vector<std::span<const u8>> blobs; ///< per layer, BcnLevelBytes each
    };
    /// Stores `texture` (its level_data is ignored) with these levels, encoded as `encoding`
    /// describes. With keep_levels, the levels the folder's texture with this id already holds
    /// (same layout, format and mapping) stay, with their own encoding, unless replaced here;
    /// otherwise it holds just these.
    bool Put(const BcnPackTexture& texture, std::span<const NewLevel> levels,
             std::string_view encoding, bool keep_levels);

    /// Makes the textures put so far visible: packs flushed, then the index replaced.
    bool Commit();

private:
    BcnPackWriter() = default;
    struct Lock;
    std::optional<BcnBlobRef> Append(std::span<const u8> blob);
    bool CommitLocked();

    mutable std::mutex mutex;
    std::string dir;
    std::unique_ptr<Lock> lock;
    BcnPackIndex index;
    std::unordered_map<u64, size_t> by_id; ///< index.textures position
    std::unordered_map<u64, BcnBlobRef> blobs; ///< BlobKey -> blob
    std::ofstream pack_out; ///< the current pack, appended to
    u32 current_pack = 0;
    u64 current_size = 0; ///< file size of the current pack
    bool dirty = false;
};

} // namespace VideoCommon
