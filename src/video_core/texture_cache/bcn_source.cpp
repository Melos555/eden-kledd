// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <span>
#include <tuple>

#define XXH_INLINE_ALL
#include <xxhash.h>

#include "common/logging.h"
#include "video_core/texture_cache/bcn_source.h"

namespace VideoCommon {
namespace {

class Reader {
public:
    explicit Reader(std::span<const u8> data_) : data{data_} {}

    template <typename T>
    bool Get(T& value) {
        if (data.size() - pos < sizeof(T)) {
            return false;
        }
        std::memcpy(&value, data.data() + pos, sizeof(T));
        pos += sizeof(T);
        return true;
    }
    bool GetString(size_t size, std::string& out) {
        if (data.size() - pos < size) {
            return false;
        }
        out.assign(reinterpret_cast<const char*>(data.data() + pos), size);
        pos += size;
        return true;
    }
    [[nodiscard]] size_t Position() const {
        return pos;
    }

private:
    std::span<const u8> data;
    size_t pos = 0;
};

std::optional<BcnSourceMap> Parse(std::span<const u8> bytes) {
    if (bytes.size() < 4 + 4 + 4 + 4 + 8 ||
        XXH3_64bits(bytes.data(), bytes.size() - sizeof(u64)) !=
            [&] {
                u64 stored;
                std::memcpy(&stored, bytes.data() + bytes.size() - sizeof(u64), sizeof(u64));
                return stored;
            }()) {
        return std::nullopt;
    }
    Reader reader{bytes.first(bytes.size() - sizeof(u64))};
    char magic[4];
    u32 version;
    if (!reader.Get(magic) || std::memcmp(magic, "BCNS", 4) != 0 || !reader.Get(version) ||
        version != 1) {
        return std::nullopt;
    }
    BcnSourceMap map;
    // Counts are checked against the bytes left before anything is allocated from them (a
    // checksum detects changed bytes, not impossible counts).
    const size_t body_size = bytes.size() - sizeof(u64);
    const auto remaining = [&] { return body_size - reader.Position(); };
    u32 file_count;
    if (!reader.Get(file_count) || file_count > remaining() / (sizeof(u16) + sizeof(u64))) {
        return std::nullopt;
    }
    map.files.reserve(file_count);
    for (u32 i = 0; i < file_count; ++i) {
        u16 path_size;
        BcnSourceMap::File file;
        if (!reader.Get(path_size) || !reader.GetString(path_size, file.path) ||
            !reader.Get(file.size)) {
            return std::nullopt;
        }
        map.files.push_back(std::move(file));
    }
    u32 range_count;
    if (!reader.Get(range_count) || range_count > remaining() / (4 + 8 + 8 + 4 + 8)) {
        return std::nullopt;
    }
    map.ranges.reserve(range_count);
    for (u32 i = 0; i < range_count; ++i) {
        BcnSourceMap::Range range;
        u32 texture_count;
        if (!reader.Get(range.file) || !reader.Get(range.offset) || !reader.Get(range.length) ||
            !reader.Get(texture_count)) {
            return std::nullopt;
        }
        if (range.file >= map.files.size() || range.length == 0 || texture_count == 0 ||
            range.offset > map.files[range.file].size ||
            range.length > map.files[range.file].size - range.offset) {
            return std::nullopt;
        }
        if (!map.ranges.empty()) {
            const BcnSourceMap::Range& previous = map.ranges.back();
            if (std::tie(range.file, range.offset) < std::tie(previous.file, previous.offset)) {
                return std::nullopt;
            }
        }
        if (texture_count > remaining() / sizeof(u64)) {
            return std::nullopt;
        }
        range.ids.resize(texture_count);
        for (u64& id : range.ids) {
            if (!reader.Get(id)) {
                return std::nullopt;
            }
        }
        map.ranges.push_back(std::move(range));
    }
    if (reader.Position() != bytes.size() - sizeof(u64)) {
        return std::nullopt; // trailing bytes
    }
    return map;
}

} // Anonymous namespace

std::optional<BcnSourceMap> ReadBcnSourceMap(const std::string& dir) {
    const std::filesystem::path path = std::filesystem::path(dir) / "bcn.src";
    std::ifstream file{path, std::ios::binary};
    if (!file) {
        return std::nullopt;
    }
    const std::vector<u8> bytes{std::istreambuf_iterator<char>(file),
                                std::istreambuf_iterator<char>()};
    std::optional<BcnSourceMap> map = Parse(bytes);
    if (!map) {
        LOG_WARNING(HW_GPU, "BCn source ranges: {} doesn't validate, ignored", path.string());
    }
    return map;
}

} // namespace VideoCommon
