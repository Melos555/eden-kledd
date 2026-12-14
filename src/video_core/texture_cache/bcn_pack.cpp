// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>

#define XXH_INLINE_ALL
#include <xxhash.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "common/logging.h"
#include "video_core/texture_cache/bcn_cache.h"
#include "video_core/texture_cache/bcn_pack.h"

namespace VideoCommon {
namespace {
namespace fs = std::filesystem;

constexpr char IndexMagic[4] = {'B', 'C', 'N', 'P'};
constexpr u32 IndexVersion = 1;
constexpr const char* LockName = "bcn.lock";
/// Packs stay below 4 GiB: blob offsets are 32-bit, and FAT32 can't hold larger files.
constexpr u64 MaxPackSize = (u64{1} << 32) - 1;

template <typename T>
void Put(std::string& out, T value) {
    out.append(reinterpret_cast<const char*>(&value), sizeof(value));
}

template <typename T>
bool Get(std::string_view& in, T& value) {
    if (in.size() < sizeof(T)) {
        return false;
    }
    std::memcpy(&value, in.data(), sizeof(T));
    in.remove_prefix(sizeof(T));
    return true;
}

u32 LevelSize(u32 size, u32 level) {
    return (std::max)(1U, size >> level);
}

/// Identifies a blob's contents: a level of this texture's ASTC block size and sRGB-ness, of
/// this size and block hash, encoded in its BC format and mapping as `encoding` describes.
u64 BlobKey(const BcnPackTexture& t, u32 level, u64 block_hash, std::string_view encoding) {
    struct {
        u32 width, height;
        u8 block_width, block_height, srgb, format, swizzle, pad[3];
        u64 block_hash, encoding;
    } key{LevelSize(t.width, level),
          LevelSize(t.height, level),
          t.astc_block_width,
          t.astc_block_height,
          static_cast<u8>(t.srgb),
          static_cast<u8>(t.format),
          static_cast<u8>(t.swizzle),
          {},
          block_hash,
          XXH3_64bits(encoding.data(), encoding.size())};
    return XXH3_64bits(&key, sizeof(key));
}

/// The ASTC 2D block sizes.
bool IsAstcBlockSize(u32 width, u32 height) {
    static constexpr std::pair<u32, u32> sizes[]{{4, 4},  {5, 4},   {5, 5},   {6, 5},  {6, 6},
                                                 {8, 5},  {8, 6},   {8, 8},   {10, 5}, {10, 6},
                                                 {10, 8}, {10, 10}, {12, 10}, {12, 12}};
    return std::ranges::find(sizes, std::pair{width, height}) != std::end(sizes);
}

/// The pack numbers of the folder's pack files (indexed or not).
std::vector<u32> PackFiles(const std::string& dir) {
    std::vector<u32> numbers;
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string name = it->path().filename().string();
        if (!name.starts_with("bcn-") || !name.ends_with(".pack") || name.size() <= 9) {
            continue;
        }
        const std::string digits = name.substr(4, name.size() - 9);
        if (!std::ranges::all_of(digits, [](char c) { return c >= '0' && c <= '9'; }) ||
            digits.size() > 9) {
            continue;
        }
        numbers.push_back(static_cast<u32>(std::stoul(digits)));
    }
    return numbers;
}

std::string SerializeIndex(const BcnPackIndex& index) {
    std::string out;
    out.append(IndexMagic, sizeof(IndexMagic));
    Put(out, IndexVersion);
    Put(out, static_cast<u32>(index.packs.size()));
    for (const auto& [number, size] : index.packs) {
        Put(out, number);
        Put(out, size);
    }
    // The distinct encoding descriptions, each stored once.
    std::vector<const std::string*> encodings;
    std::unordered_map<std::string_view, u32> encoding_numbers;
    for (const BcnPackTexture& t : index.textures) {
        for (const BcnPackLevel& level : t.level_data) {
            if (level.Held() &&
                encoding_numbers.emplace(level.encoding, static_cast<u32>(encodings.size()))
                    .second) {
                encodings.push_back(&level.encoding);
            }
        }
    }
    Put(out, static_cast<u32>(encodings.size()));
    for (const std::string* encoding : encodings) {
        Put(out, static_cast<u16>(encoding->size()));
        out += *encoding;
    }
    Put(out, static_cast<u32>(index.textures.size()));
    for (const BcnPackTexture& t : index.textures) {
        Put(out, t.id);
        Put(out, t.astc_block_width);
        Put(out, t.astc_block_height);
        Put(out, t.width);
        Put(out, t.height);
        Put(out, static_cast<u8>(t.levels));
        Put(out, static_cast<u16>(t.layers));
        Put(out, static_cast<u8>(t.format));
        Put(out, static_cast<u8>(t.srgb));
        Put(out, static_cast<u8>(t.swizzle));
        u32 held = 0;
        for (u32 level = 0; level < t.levels; ++level) {
            held |= t.level_data[level].Held() ? 1U << level : 0;
        }
        Put(out, held);
        for (const BcnPackLevel& level : t.level_data) {
            if (!level.Held()) {
                continue;
            }
            Put(out, encoding_numbers.at(level.encoding));
            for (size_t layer = 0; layer < level.blobs.size(); ++layer) {
                Put(out, level.block_hashes[layer]);
                Put(out, level.guest_hashes[layer]);
                Put(out, level.blobs[layer].pack);
                Put(out, static_cast<u32>(level.blobs[layer].offset));
                Put(out, level.blobs[layer].checksum);
            }
        }
    }
    Put(out, static_cast<u64>(XXH3_64bits(out.data(), out.size())));
    return out;
}
} // Anonymous namespace

std::string BcnPackName(u32 number) {
    return std::format("bcn-{:04}.pack", number);
}

bool BcnPackTexture::Complete() const {
    return std::ranges::all_of(level_data, &BcnPackLevel::Held) && level_data.size() == levels;
}

u64 BcnLevelBytes(BcnFormat format, u32 width, u32 height, u32 level) {
    const u64 w = LevelSize(width, level);
    const u64 h = LevelSize(height, level);
    return ((w + 3) / 4) * ((h + 3) / 4) * BcnBlockBytes(format);
}

std::optional<BcnPackIndex> ReadBcnPackIndex(const std::string& dir) {
    std::ifstream file(fs::path(dir) / BcnPackIndexName, std::ios::binary);
    if (!file) {
        return std::nullopt;
    }
    const std::string data((std::istreambuf_iterator<char>(file)), {});
    if (data.size() < sizeof(IndexMagic) + sizeof(u64) ||
        std::memcmp(data.data(), IndexMagic, sizeof(IndexMagic)) != 0) {
        return std::nullopt;
    }
    u64 checksum = 0;
    std::memcpy(&checksum, data.data() + data.size() - sizeof(u64), sizeof(u64));
    if (checksum != XXH3_64bits(data.data(), data.size() - sizeof(u64))) {
        LOG_WARNING(HW_GPU, "BCn cache: {} is damaged (checksum)", BcnPackIndexName);
        return std::nullopt;
    }
    std::string_view in(data.data() + sizeof(IndexMagic),
                        data.size() - sizeof(IndexMagic) - sizeof(u64));
    u32 version = 0, num_packs = 0;
    if (!Get(in, version) || version != IndexVersion || !Get(in, num_packs)) {
        return std::nullopt;
    }
    BcnPackIndex index;
    std::unordered_map<u32, u64> pack_sizes;
    for (u32 i = 0; i < num_packs; ++i) {
        u32 number = 0;
        u64 size = 0;
        if (!Get(in, number) || !Get(in, size)) {
            return std::nullopt;
        }
        index.packs.emplace_back(number, size);
        pack_sizes[number] = size;
    }
    u32 num_encodings = 0;
    if (!Get(in, num_encodings)) {
        return std::nullopt;
    }
    std::vector<std::string> encodings;
    for (u32 i = 0; i < num_encodings; ++i) {
        u16 size = 0;
        if (!Get(in, size) || in.size() < size) {
            return std::nullopt;
        }
        encodings.emplace_back(in.substr(0, size));
        in.remove_prefix(size);
    }
    u32 num_textures = 0;
    if (!Get(in, num_textures)) {
        return std::nullopt;
    }
    for (u32 i = 0; i < num_textures; ++i) {
        BcnPackTexture t;
        u8 levels = 0, format = 0, srgb = 0, swizzle = 0;
        u16 layers = 0;
        u32 held = 0;
        if (!Get(in, t.id) || !Get(in, t.astc_block_width) || !Get(in, t.astc_block_height) ||
            !Get(in, t.width) || !Get(in, t.height) || !Get(in, levels) || !Get(in, layers) ||
            !Get(in, format) || !Get(in, srgb) || !Get(in, swizzle) || !Get(in, held)) {
            return std::nullopt;
        }
        // A record that can't be a texture means the reading is off: the index is damaged.
        if (!IsAstcBlockSize(t.astc_block_width, t.astc_block_height) ||
            format > static_cast<u8>(BcnFormat::BC7) ||
            swizzle > static_cast<u8>(BcnSwizzle::RGB1) || levels == 0 || levels > 32 ||
            layers == 0 || t.width == 0 || t.height == 0 ||
            (levels < 32 && (held >> levels) != 0)) {
            return std::nullopt;
        }
        t.levels = levels;
        t.layers = layers;
        t.format = static_cast<BcnFormat>(format);
        t.srgb = srgb != 0;
        t.swizzle = static_cast<BcnSwizzle>(swizzle);
        t.level_data.resize(levels);
        bool inside = true;
        for (u32 level = 0; level < levels; ++level) {
            if (((held >> level) & 1) == 0) {
                continue;
            }
            BcnPackLevel& data_level = t.level_data[level];
            u32 encoding = 0;
            if (!Get(in, encoding) || encoding >= encodings.size()) {
                return std::nullopt;
            }
            data_level.encoding = encodings[encoding];
            const u64 bytes = BcnLevelBytes(t.format, t.width, t.height, level);
            for (u32 layer = 0; layer < layers; ++layer) {
                u64 block_hash = 0, guest_hash = 0, blob_checksum = 0;
                u32 pack = 0, offset = 0;
                if (!Get(in, block_hash) || !Get(in, guest_hash) || !Get(in, pack) ||
                    !Get(in, offset) || !Get(in, blob_checksum)) {
                    return std::nullopt;
                }
                const auto size = pack_sizes.find(pack);
                inside &= size != pack_sizes.end() && u64{offset} + bytes <= size->second;
                data_level.block_hashes.push_back(block_hash);
                data_level.guest_hashes.push_back(guest_hash);
                data_level.blobs.push_back(BcnBlobRef{pack, offset, blob_checksum});
            }
        }
        if (inside) {
            index.textures.push_back(std::move(t));
        }
    }
    if (!in.empty()) {
        return std::nullopt;
    }
    return index;
}

// Reading.

struct BcnPacks::Handle {
#ifdef _WIN32
    HANDLE file = INVALID_HANDLE_VALUE;
    ~Handle() {
        if (file != INVALID_HANDLE_VALUE) {
            CloseHandle(file);
        }
    }
#else
    int fd = -1;
    ~Handle() {
        if (fd >= 0) {
            close(fd);
        }
    }
#endif
};

BcnPacks::BcnPacks(std::string dir_) : dir{std::move(dir_)} {}

BcnPacks::~BcnPacks() = default;

BcnPacks::Handle* BcnPacks::Get(u32 pack) {
    std::scoped_lock lk{mutex};
    auto& handle = handles[pack];
    if (handle) {
        return handle.get();
    }
    const fs::path path = fs::path(dir) / BcnPackName(pack);
    auto opened = std::make_unique<Handle>();
#ifdef _WIN32
    // Shared for writing and deleting: a converter appends while games read, and compaction
    // removes old packs.
    opened->file = CreateFileW(path.c_str(), GENERIC_READ,
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (opened->file == INVALID_HANDLE_VALUE) {
        return nullptr; // tried again next time
    }
#else
    opened->fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (opened->fd < 0) {
        return nullptr;
    }
#endif
    handle = std::move(opened);
    return handle.get();
}

std::optional<bool> BcnPacks::IsCached(u32 pack, u64 offset, u64 size) {
#ifdef __linux__
    Handle* const handle = Get(pack);
    if (handle == nullptr || size == 0) {
        return std::nullopt;
    }
    const u64 page = static_cast<u64>(sysconf(_SC_PAGESIZE));
    const u64 begin = offset & ~(page - 1);
    const u64 length = offset + size - begin;
    void* const map = mmap(nullptr, length, PROT_READ, MAP_SHARED, handle->fd,
                           static_cast<off_t>(begin));
    if (map == MAP_FAILED) {
        return std::nullopt;
    }
    std::vector<unsigned char> resident((length + page - 1) / page);
    const bool ok = mincore(map, length, resident.data()) == 0;
    munmap(map, length);
    if (!ok) {
        return std::nullopt;
    }
    return std::ranges::all_of(resident, [](unsigned char r) { return (r & 1) != 0; });
#else
    (void)pack;
    (void)offset;
    (void)size;
    return std::nullopt;
#endif
}

bool BcnPacks::Read(u32 pack, u64 offset, std::span<u8> dst) {
    Handle* const handle = Get(pack);
    if (handle == nullptr) {
        return false;
    }
    size_t done = 0;
    while (done < dst.size()) {
        const size_t want = (std::min<size_t>)(dst.size() - done, size_t{1} << 30);
#ifdef _WIN32
        OVERLAPPED overlapped{};
        const u64 at = offset + done;
        overlapped.Offset = static_cast<DWORD>(at);
        overlapped.OffsetHigh = static_cast<DWORD>(at >> 32);
        DWORD read = 0;
        if (!ReadFile(handle->file, dst.data() + done, static_cast<DWORD>(want), &read,
                      &overlapped) ||
            read == 0) {
            return false;
        }
#else
        const ssize_t read =
            pread(handle->fd, dst.data() + done, want, static_cast<off_t>(offset + done));
        if (read <= 0) {
            return false;
        }
#endif
        done += static_cast<size_t>(read);
    }
    return true;
}

// Writing.

struct BcnPackWriter::Lock {
#ifdef _WIN32
    HANDLE file = INVALID_HANDLE_VALUE;
    ~Lock() {
        if (file != INVALID_HANDLE_VALUE) {
            CloseHandle(file); // releases the lock
        }
    }
#else
    int fd = -1;
    ~Lock() {
        if (fd >= 0) {
            close(fd); // releases the lock
        }
    }
#endif
};

std::unique_ptr<BcnPackWriter> BcnPackWriter::Open(const std::string& dir) {
    std::error_code ec;
    fs::create_directories(dir, ec);
    auto lock = std::make_unique<Lock>();
    const fs::path lock_path = fs::path(dir) / LockName;
#ifdef _WIN32
    lock->file = CreateFileW(lock_path.c_str(), GENERIC_READ | GENERIC_WRITE,
                             FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS,
                             FILE_ATTRIBUTE_NORMAL, nullptr);
    OVERLAPPED overlapped{};
    if (lock->file == INVALID_HANDLE_VALUE ||
        !LockFileEx(lock->file, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0,
                    &overlapped)) {
        LOG_WARNING(HW_GPU, "BCn cache: {} is being written by another program", dir);
        return nullptr;
    }
#else
    lock->fd = open(lock_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (lock->fd < 0 || flock(lock->fd, LOCK_EX | LOCK_NB) != 0) {
        LOG_WARNING(HW_GPU, "BCn cache: {} is being written by another program", dir);
        return nullptr;
    }
#endif
    std::unique_ptr<BcnPackWriter> writer{new BcnPackWriter};
    writer->dir = dir;
    writer->lock = std::move(lock);
    if (fs::exists(fs::path(dir) / BcnPackIndexName, ec)) {
        auto index = ReadBcnPackIndex(dir);
        if (!index) {
            // Writing a new index would drop every texture the old one lists.
            LOG_ERROR(HW_GPU, "BCn cache: {} in {} can't be read; not writing to it",
                      BcnPackIndexName, dir);
            return nullptr;
        }
        writer->index = std::move(*index);
    }
    for (size_t i = 0; i < writer->index.textures.size(); ++i) {
        const BcnPackTexture& t = writer->index.textures[i];
        writer->by_id[t.id] = i;
        for (u32 level = 0; level < t.levels; ++level) {
            const BcnPackLevel& data = t.level_data[level];
            for (size_t layer = 0; layer < data.blobs.size(); ++layer) {
                writer->blobs.emplace(BlobKey(t, level, data.block_hashes[layer], data.encoding),
                                      data.blobs[layer]);
            }
        }
    }
    // New blobs go after everything in the last pack (indexed or not): numbers and bytes that
    // may be in use are never reused.
    const std::vector<u32> numbers = PackFiles(dir);
    if (!numbers.empty()) {
        writer->current_pack = *std::ranges::max_element(numbers);
        writer->current_size = fs::file_size(fs::path(dir) / BcnPackName(writer->current_pack), ec);
        if (ec) {
            return nullptr;
        }
    }
    for (const auto& [number, size] : writer->index.packs) {
        writer->current_pack = (std::max)(writer->current_pack, number);
    }
    return writer;
}

BcnPackWriter::~BcnPackWriter() {
    std::scoped_lock lk{mutex};
    CommitLocked();
}

std::optional<BcnPackTexture> BcnPackWriter::Find(u64 id) const {
    std::scoped_lock lk{mutex};
    const auto it = by_id.find(id);
    if (it == by_id.end()) {
        return std::nullopt;
    }
    return index.textures[it->second];
}

std::optional<BcnBlobRef> BcnPackWriter::Append(std::span<const u8> blob) {
    if (current_size + blob.size() > MaxPackSize) {
        if (pack_out.is_open() && !pack_out.flush()) {
            return std::nullopt;
        }
        pack_out.close();
        ++current_pack;
        current_size = 0;
    }
    if (!pack_out.is_open()) {
        pack_out.open(fs::path(dir) / BcnPackName(current_pack), std::ios::binary | std::ios::app);
    }
    if (!pack_out.write(reinterpret_cast<const char*>(blob.data()),
                        static_cast<std::streamsize>(blob.size()))) {
        pack_out.close();
        return std::nullopt;
    }
    const BcnBlobRef ref{current_pack, current_size, XXH3_64bits(blob.data(), blob.size())};
    current_size += blob.size();
    const auto pack = std::ranges::find(index.packs, current_pack,
                                        &std::pair<u32, u64>::first);
    if (pack == index.packs.end()) {
        index.packs.emplace_back(current_pack, current_size);
    } else {
        pack->second = current_size;
    }
    return ref;
}

bool BcnPackWriter::Put(const BcnPackTexture& texture, std::span<const NewLevel> levels,
                        std::string_view encoding, bool keep_levels) {
    if (encoding.size() > (std::numeric_limits<u16>::max)() ||
        !IsAstcBlockSize(texture.astc_block_width, texture.astc_block_height)) {
        return false; // the index stores the encoding's size in 16 bits
    }
    std::scoped_lock lk{mutex};
    BcnPackTexture stored = texture;
    stored.level_data.assign(texture.levels, {});
    const auto existing = by_id.find(texture.id);
    if (keep_levels && existing != by_id.end()) {
        const BcnPackTexture& old = index.textures[existing->second];
        if (old.format == texture.format && old.swizzle == texture.swizzle &&
            old.srgb == texture.srgb && old.astc_block_width == texture.astc_block_width &&
            old.astc_block_height == texture.astc_block_height && old.levels == texture.levels &&
            old.layers == texture.layers && old.width == texture.width &&
            old.height == texture.height) {
            stored.level_data = old.level_data;
        }
    }
    for (const NewLevel& level : levels) {
        const u64 bytes = BcnLevelBytes(texture.format, texture.width, texture.height, level.level);
        if (level.level >= texture.levels || level.blobs.size() != texture.layers ||
            level.block_hashes.size() != texture.layers ||
            level.guest_hashes.size() != texture.layers ||
            std::ranges::any_of(level.blobs, [&](auto blob) { return blob.size() != bytes; })) {
            return false;
        }
        BcnPackLevel data{.block_hashes = level.block_hashes,
                          .guest_hashes = level.guest_hashes,
                          .encoding = std::string(encoding)};
        for (u32 layer = 0; layer < texture.layers; ++layer) {
            const u64 key = BlobKey(texture, level.level, level.block_hashes[layer], encoding);
            if (const auto known = blobs.find(key); known != blobs.end()) {
                data.blobs.push_back(known->second);
                continue;
            }
            const auto ref = Append(level.blobs[layer]);
            if (!ref) {
                return false;
            }
            blobs.emplace(key, *ref);
            data.blobs.push_back(*ref);
        }
        stored.level_data[level.level] = std::move(data);
    }
    if (existing != by_id.end()) {
        index.textures[existing->second] = std::move(stored);
    } else {
        by_id[texture.id] = index.textures.size();
        index.textures.push_back(std::move(stored));
    }
    dirty = true;
    return true;
}

bool BcnPackWriter::Commit() {
    std::scoped_lock lk{mutex};
    return CommitLocked();
}

bool BcnPackWriter::CommitLocked() {
    if (!dirty) {
        return true;
    }
    // The blobs first, then the index that makes them visible.
    if (pack_out.is_open() && !pack_out.flush()) {
        return false;
    }
    const std::string data = SerializeIndex(index);
    const fs::path path = fs::path(dir) / BcnPackIndexName;
    const fs::path tmp = fs::path(path).concat(".tmp");
    {
        std::ofstream file(tmp, std::ios::binary | std::ios::trunc);
        if (!file.write(data.data(), static_cast<std::streamsize>(data.size())) || !file.flush()) {
            return false;
        }
    }
    std::error_code ec;
    fs::rename(tmp, path, ec);
    if (ec) {
        fs::remove(tmp, ec);
        return false;
    }
    dirty = false;
    return true;
}

} // namespace VideoCommon
