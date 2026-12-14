// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <variant>
#include <vector>

#include <rdo_bc_encoder.h>
#define XXH_INLINE_ALL
#include <xxhash.h>

#include "common/logging.h"
#include "common/settings.h"
#include "video_core/surface.h"
#include "video_core/texture_cache/bcn_cache.h"
#include "video_core/texture_cache/bcn_convert.h"
#include "video_core/texture_cache/image_info.h"
#include "video_core/texture_cache/level_set.h"
#include "video_core/texture_cache/util.h"
#include "video_core/textures/astc.h"
#include "video_core/vulkan_common/vulkan_instance.h"
#include "video_core/vulkan_common/vulkan_library.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace VideoCommon {
namespace {
namespace fs = std::filesystem;
using VideoCore::Surface::PixelFormat;

// Same thresholds as the offline cache builder, so both make the same choices.
constexpr double BalancedPsnr = 40.0;
constexpr double CompactPsnr = 38.0;
constexpr double LowRateBpp = 4.5; // ASTC bits per pixel below which Balanced tries BC1
constexpr int QualityPolicy = 3;

enum class Format { BC1, BC3, BC4, BC5, BC7 };

constexpr u32 BlockBytes(Format format) {
    return format == Format::BC1 || format == Format::BC4 ? 8 : 16;
}

std::string TargetFormats(const BcnGpuFormats& formats) {
    std::string key;
    for (const auto& [supported, name] :
         {std::pair{formats.bc1, "BC1"}, std::pair{formats.bc3, "BC3"},
          std::pair{formats.bc4, "BC4"}, std::pair{formats.bc5, "BC5"},
          std::pair{formats.bc7, "BC7"}}) {
        if (supported) {
            key += key.empty() ? name : std::string(",") + name;
        }
    }
    return key;
}

constexpr const char* ModeName(BcnConvertMode mode) {
    switch (mode) {
    case BcnConvertMode::Quality:
        return "quality";
    case BcnConvertMode::Balanced:
        return "balanced";
    case BcnConvertMode::Compact:
        return "compact";
    case BcnConvertMode::Smallest:
        return "smallest";
    }
    return "balanced";
}

std::string FormatName(Format format, bool srgb) {
    switch (format) {
    case Format::BC1:
        return srgb ? "BC1_UNORM_SRGB" : "BC1_UNORM";
    case Format::BC3:
        return srgb ? "BC3_UNORM_SRGB" : "BC3_UNORM";
    case Format::BC4:
        return "BC4_UNORM";
    case Format::BC5:
        return "BC5_UNORM";
    case Format::BC7:
        return srgb ? "BC7_UNORM_SRGB" : "BC7_UNORM";
    }
    return {};
}

std::optional<std::string> ReadFile(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        return std::nullopt;
    }
    return std::string(std::istreambuf_iterator<char>(file), {});
}

struct Slice {
    u32 width;
    u32 height;
    const u8* pixels;
};

/// What the texture's channels hold, over every level and layer.
struct Classification {
    bool opaque = true;
    bool single = true; ///< green and blue 0
    bool gray = true;   ///< red == green == blue
    std::optional<u8> blue; ///< blue is this constant 0 or 255 everywhere
};

Classification Classify(std::span<const Slice> slices) {
    Classification c;
    bool blue_constant = true;
    std::optional<u8> blue;
    for (const Slice& slice : slices) {
        const size_t pixels = size_t{slice.width} * slice.height;
        for (size_t i = 0; i < pixels; ++i) {
            const u8* const p = slice.pixels + i * 4;
            c.opaque &= p[3] == 255;
            c.single &= p[1] == 0 && p[2] == 0;
            c.gray &= p[0] == p[1] && p[1] == p[2];
            if (!blue) {
                blue = p[2];
            } else {
                blue_constant &= *blue == p[2];
            }
        }
    }
    if (blue_constant && blue && (*blue == 0 || *blue == 255)) {
        c.blue = blue;
    }
    return c;
}

/// Encodes each slice in order; `squared` and `samples` collect the RGB error when measuring.
bool EncodeSlices(Format format, int bc7_effort, int bc1_level, std::span<const Slice> slices,
                  std::vector<u8>& payload, double* squared, u64* samples,
                  const std::stop_token& stop) {
    for (const Slice& slice : slices) {
        if (stop.stop_requested()) {
            return false;
        }
        rdo_bc::rdo_bc_params params;
        switch (format) {
        case Format::BC1:
            params.m_dxgi_format = DXGI_FORMAT_BC1_UNORM;
            break;
        case Format::BC3:
            params.m_dxgi_format = DXGI_FORMAT_BC3_UNORM;
            break;
        case Format::BC4:
            params.m_dxgi_format = DXGI_FORMAT_BC4_UNORM;
            break;
        case Format::BC5:
            params.m_dxgi_format = DXGI_FORMAT_BC5_UNORM;
            break;
        case Format::BC7:
            params.m_dxgi_format = DXGI_FORMAT_BC7_UNORM;
            break;
        }
        params.m_bc1_quality_level = bc1_level;
        params.m_bc7_uber_level = bc7_effort;
        params.m_rdo_multithreading = false; // textures are spread over threads instead
        utils::image_u8 image(slice.width, slice.height);
        std::memcpy(image.get_pixels().data(), slice.pixels, size_t{slice.width} * slice.height * 4);
        rdo_bc::rdo_bc_encoder encoder;
        if (!encoder.init(image, params) || !encoder.encode()) {
            return false;
        }
        const size_t size = size_t{(slice.width + 3) / 4} * ((slice.height + 3) / 4) *
                            BlockBytes(format);
        if (encoder.get_total_blocks_size_in_bytes() != size) {
            return false;
        }
        const u8* const blocks = static_cast<const u8*>(encoder.get_blocks());
        payload.insert(payload.end(), blocks, blocks + size);
        if (squared) {
            utils::image_u8 unpacked;
            if (!encoder.unpack_blocks(unpacked)) {
                return false;
            }
            for (u32 y = 0; y < slice.height; ++y) {
                for (u32 x = 0; x < slice.width; ++x) {
                    const u8* const a = slice.pixels + (size_t{y} * slice.width + x) * 4;
                    const auto& b = unpacked(x, y);
                    for (u32 c = 0; c < 3; ++c) {
                        const double diff = double(a[c]) - double(b.m_c[c]);
                        *squared += diff * diff;
                    }
                    *samples += 3;
                }
            }
        }
    }
    return true;
}

enum class Outcome { Converted, Cached, Incomplete, Unsupported, Failed, Cancelled };

struct Result {
    Outcome outcome = Outcome::Failed;
    Format format = Format::BC7;
    u64 bytes = 0;
    /// A level set whose ASTC data may still be needed: more levels can come, and its format
    /// may then change (re-encoding every level).
    bool keep_export = false;
};

struct Choice {
    Format format;
    const char* swizzle;
    std::optional<double> psnr; ///< BC1's, when it was measured
};

int Bc7Effort(const BcnConvertOptions& options) {
    return options.bc7_effort >= 0 ? (std::min)(options.bc7_effort, 6) : 4;
}

int Bc1Level(const BcnConvertOptions& options) {
    return std::clamp(options.bc1_level, 0, 18);
}

/// The format and channel mapping for a texture of these slices (decoded from ASTC format
/// `astc`). Measuring BC1 encodes the slices: then `payload` holds them in the chosen format,
/// else it's left empty.
std::variant<Choice, Outcome> ChooseFormat(std::span<const Slice> slices,
                                           PixelFormat astc, const BcnConvertOptions& options,
                                           std::vector<u8>& payload,
                                           const std::stop_token& stop) {
    const bool srgb = VideoCore::Surface::IsPixelFormatSRGB(astc);
    const Classification c = Classify(slices);
    const int effort = Bc7Effort(options);
    const int bc1_level = Bc1Level(options);

    // BC4/BC5 where they hold the texture exactly (no sRGB variants), then BC1 where the mode
    // allows it and it holds up, else BC7.
    const BcnGpuFormats& gpu = options.formats;
    // Two-channel data (normal maps) is never BC1 while there's another choice.
    const bool two_channel = !c.single && !c.gray && c.blue.has_value();
    std::optional<std::pair<Format, const char*>> choice;
    if (!srgb && c.opaque) {
        if (c.single && gpu.bc4) {
            choice.emplace(Format::BC4, "r001");
        } else if (c.gray && !c.single && gpu.bc4) {
            choice.emplace(Format::BC4, "rrr1");
        } else if (two_channel && gpu.bc5) {
            choice.emplace(Format::BC5, *c.blue == 0 ? "rg01" : "rg11");
        }
    }
    std::optional<double> psnr;
    if (!choice && !gpu.bc7) {
        // BC3 stores colour exactly like BC1 plus a separate alpha block, so opaque textures
        // are BC1 (half the size, same look) and the rest BC3.
        if (c.opaque && gpu.bc1 && (!two_channel || !gpu.bc3)) {
            choice.emplace(Format::BC1, "rgb1");
        } else if (gpu.bc3) {
            choice.emplace(Format::BC3, "rgba");
        } else {
            return Outcome::Unsupported;
        }
    }
    if (!choice) {
        const double source_bpp =
            128.0 / (double(VideoCore::Surface::DefaultBlockWidth(astc)) *
                     VideoCore::Surface::DefaultBlockHeight(astc));
        bool try_bc1 = c.opaque && !two_channel && gpu.bc1;
        switch (options.mode) {
        case BcnConvertMode::Quality:
            try_bc1 = false;
            break;
        case BcnConvertMode::Balanced:
            try_bc1 &= source_bpp < LowRateBpp;
            break;
        default:
            break;
        }
        const double needed =
            options.mode == BcnConvertMode::Balanced ? BalancedPsnr : CompactPsnr;
        const auto measure_bc1 = [&](int level) -> std::optional<double> {
            double squared = 0;
            u64 samples = 0;
            payload.clear();
            if (!EncodeSlices(Format::BC1, effort, level, slices, payload, &squared, &samples,
                              stop)) {
                return std::nullopt;
            }
            return squared == 0 ? std::numeric_limits<double>::infinity()
                                : 10.0 * std::log10((255.0 * 255.0) / (squared / double(samples)));
        };
        if (try_bc1 && options.mode != BcnConvertMode::Smallest && bc1_level > 0) {
            // A quick BC1 pass predicts the result: textures well below the bar go straight to
            // BC7. Measured on 1064 opaque Metroid Prime 4 textures, level 10 gains 0.9 dB
            // (median) over level 0, 2.1 dB at the 95th percentile; skipping below bar - 2.5 dB
            // saves 21% of the level-10 time (Balanced) and sends 1 texture of 669 that would
            // pass to BC7 instead (it gained 5 dB). Wider margins up to 4 dB miss the same ones
            // and save less; such a miss only costs size (BC7 looks better).
            const auto quick = measure_bc1(0);
            if (!quick) {
                return stop.stop_requested() ? Outcome::Cancelled : Outcome::Failed;
            }
            if (*quick < needed - 2.5) {
                try_bc1 = false;
                psnr = quick;
                payload.clear();
            }
        }
        if (try_bc1) {
            psnr = measure_bc1(bc1_level);
            if (!psnr) {
                return stop.stop_requested() ? Outcome::Cancelled : Outcome::Failed;
            }
            if (options.mode == BcnConvertMode::Smallest || *psnr >= needed) {
                choice.emplace(Format::BC1, "rgb1");
            } else {
                payload.clear();
            }
        }
        if (!choice) {
            choice.emplace(Format::BC7, "rgba");
        }
    }
    return Choice{.format = choice->first, .swizzle = choice->second, .psnr = psnr};
}

// Level sets (see AstcLevelSet).

/// A saved level, decoded.
struct DecodedLevel {
    u32 level = 0;
    u32 width = 0;
    u32 height = 0;
    std::vector<u8> rgba;          ///< each layer's RGBA8, one after another
    std::vector<u64> block_hashes; ///< per layer (HashAstcBlocks)
    std::vector<u64> guest_hashes; ///< per layer (AnalyzeAstcGuest)

    [[nodiscard]] std::vector<Slice> Slices() const {
        std::vector<Slice> slices;
        const size_t layer_bytes = size_t{width} * height * 4;
        for (size_t offset = 0; offset < rgba.size(); offset += layer_bytes) {
            slices.push_back(Slice{width, height, rgba.data() + offset});
        }
        return slices;
    }
};

/// Decodes a level set's levels from its assembled guest memory. A level whose data isn't the
/// one saved (its guest hashes differ) or isn't whole valid ASTC is left out.
std::vector<DecodedLevel> DecodeSetLevels(const AstcLevelSet& set, std::span<const u8> guest) {
    const ImageInfo& info = set.info;
    const auto analysis = AnalyzeAstcGuest(info, guest);
    if (!analysis) {
        return {};
    }
    std::vector<u8> unswizzled(CalculateUnswizzledSizeBytes(info));
    const auto copies = UnswizzleBlockLinearImage(info, guest, unswizzled);
    const Extent2D tile{VideoCore::Surface::DefaultBlockWidth(info.format),
                        VideoCore::Surface::DefaultBlockHeight(info.format)};
    const u32 layers = static_cast<u32>(info.resources.layers);
    std::vector<DecodedLevel> decoded;
    for (const AstcSetLevel& saved : set.levels) {
        const AstcLevelState& state = analysis->levels[saved.level];
        if (!state.complete || state.layer_hashes != saved.guest_hashes ||
            saved.level >= copies.size()) {
            LOG_WARNING(HW_GPU, "BCn conversion: level {} of set {:016x} isn't the saved one",
                        saved.level, set.id);
            continue;
        }
        const BufferImageCopy& copy = copies[saved.level];
        DecodedLevel& level = decoded.emplace_back();
        level.level = saved.level;
        level.width = copy.image_extent.width;
        level.height = copy.image_extent.height;
        level.guest_hashes = saved.guest_hashes;
        const size_t layer_bytes = copy.buffer_size / layers;
        for (u32 layer = 0; layer < layers; ++layer) {
            level.block_hashes.push_back(XXH3_64bits(
                unswizzled.data() + copy.buffer_offset + layer * layer_bytes, layer_bytes));
        }
        level.rgba.resize(size_t{level.width} * level.height * layers * 4);
        Tegra::Texture::ASTC::Decompress(std::span<const u8>(unswizzled).subspan(copy.buffer_offset),
                                         level.width, level.height, layers * copy.image_extent.depth,
                                         tile.width, tile.height, level.rgba);
    }
    return decoded;
}

/// The formats that suit any texture (no later level can need another): BC7, or BC3 where the
/// GPU has no BC7.
bool SuitsAnyTexture(Format format, const BcnGpuFormats& gpu) {
    return format == Format::BC7 || (format == Format::BC3 && !gpu.bc7);
}

std::optional<BcnSwizzle> SwizzleFromName(std::string_view name) {
    static constexpr std::pair<std::string_view, BcnSwizzle> names[] = {
        {"rgba", BcnSwizzle::RGBA}, {"r001", BcnSwizzle::R001}, {"rrr1", BcnSwizzle::RRR1},
        {"rg01", BcnSwizzle::RG01}, {"rg11", BcnSwizzle::RG11}, {"rgb1", BcnSwizzle::RGB1}};
    for (const auto& [text, swizzle] : names) {
        if (text == name) {
            return swizzle;
        }
    }
    return std::nullopt;
}

const char* SwizzleName(BcnSwizzle swizzle) {
    static constexpr const char* names[] = {"rgba", "r001", "rrr1", "rg01", "rg11", "rgb1"};
    return names[static_cast<size_t>(swizzle)];
}

/// Converts the levels of `set` (its guest memory assembled in `guest`) that the packed texture
/// with the same id lacks. Its format was chosen at its first conversion from the levels known
/// then; while it isn't one that suits any texture, the levels known now (the set's ASTC data,
/// kept for this) choose again, and a different choice re-encodes the whole texture.
Result ConvertLevels(const AstcLevelSet& set, std::span<const u8> guest,
                     const BcnConvertOptions& options, BcnPackWriter& writer,
                     const std::stop_token& stop) {
    const ImageInfo& info = set.info;
    std::optional<BcnPackTexture> cached = options.reencode ? std::nullopt : writer.Find(set.id);
    if (cached && (cached->width != info.size.width || cached->height != info.size.height ||
                   cached->levels != static_cast<u32>(info.resources.levels) ||
                   cached->layers != static_cast<u32>(info.resources.layers))) {
        cached.reset(); // another layout under this id: replaced
    }
    const auto lacks = [&](u32 level) { return !cached || !cached->level_data[level].Held(); };
    if (std::ranges::none_of(set.levels, [&](const AstcSetLevel& l) { return lacks(l.level); })) {
        return {.outcome = Outcome::Cached,
                .keep_export = !SuitsAnyTexture(static_cast<Format>(cached->format),
                                                options.formats) &&
                               !cached->Complete()};
    }
    std::vector<DecodedLevel> levels = DecodeSetLevels(set, guest);
    if (stop.stop_requested()) {
        return {.outcome = Outcome::Cancelled};
    }
    if (std::ranges::none_of(levels, [&](const DecodedLevel& l) { return lacks(l.level); })) {
        return {.outcome = Outcome::Incomplete};
    }
    std::vector<Slice> all_slices;
    for (const DecodedLevel& level : levels) {
        const auto slices = level.Slices();
        all_slices.insert(all_slices.end(), slices.begin(), slices.end());
    }
    // The format: the packed texture's while it suits these levels too.
    bool rewrite = !cached.has_value();
    std::optional<Choice> choice;
    if (cached) {
        choice = Choice{.format = static_cast<Format>(cached->format),
                        .swizzle = SwizzleName(cached->swizzle)};
    }
    if (!cached || !SuitsAnyTexture(choice->format, options.formats)) {
        std::vector<u8> scratch;
        const auto chosen = ChooseFormat(all_slices, info.format, options, scratch, stop);
        if (const Outcome* const outcome = std::get_if<Outcome>(&chosen)) {
            return {.outcome = *outcome};
        }
        const Choice& now = std::get<Choice>(chosen);
        if (!cached || now.format != choice->format ||
            std::string_view{now.swizzle} != choice->swizzle) {
            if (cached) {
                LOG_INFO(HW_GPU, "BCn conversion: {:016x} goes from {} to {} with its new levels",
                         set.id, FormatName(choice->format, cached->srgb),
                         FormatName(now.format, cached->srgb));
            }
            rewrite = true;
            choice = now;
        }
    }
    const Format format = choice->format;
    const int effort = Bc7Effort(options);
    const int bc1_level = Bc1Level(options);

    // Encode the levels (all of them when re-encoding, else the new ones), a blob per layer.
    std::vector<std::vector<u8>> encoded;
    std::vector<BcnPackWriter::NewLevel> new_levels;
    u64 bytes = 0;
    for (const DecodedLevel& level : levels) {
        if (!rewrite && !lacks(level.level)) {
            continue;
        }
        new_levels.push_back(BcnPackWriter::NewLevel{
            .level = level.level,
            .block_hashes = level.block_hashes,
            .guest_hashes = level.guest_hashes,
        });
        for (const Slice& slice : level.Slices()) {
            std::vector<u8>& blob = encoded.emplace_back();
            if (!EncodeSlices(format, effort, bc1_level, std::span(&slice, 1), blob, nullptr,
                              nullptr, stop)) {
                return {.outcome = stop.stop_requested() ? Outcome::Cancelled : Outcome::Failed};
            }
            bytes += blob.size();
        }
    }
    // The spans point into `encoded`, complete now.
    size_t next_blob = 0;
    for (BcnPackWriter::NewLevel& level : new_levels) {
        for (size_t layer = 0; layer < level.block_hashes.size(); ++layer) {
            level.blobs.push_back(encoded[next_blob++]);
        }
    }
    const BcnPackTexture texture{
        .id = set.id,
        .astc_block_width = static_cast<u8>(VideoCore::Surface::DefaultBlockWidth(info.format)),
        .astc_block_height =
            static_cast<u8>(VideoCore::Surface::DefaultBlockHeight(info.format)),
        .width = info.size.width,
        .height = info.size.height,
        .levels = static_cast<u32>(info.resources.levels),
        .layers = static_cast<u32>(info.resources.layers),
        .format = static_cast<BcnFormat>(format),
        .srgb = VideoCore::Surface::IsPixelFormatSRGB(info.format),
        .swizzle = *SwizzleFromName(choice->swizzle),
    };
    // The settings in the keys the Texture Workshop uses for its cache entries.
    const std::string encoding = std::format(
        "{{\"source\": \"eden runtime export\", \"mode\": \"{}\", \"encoder\": \"bc7enc_rdo\", "
        "\"quality_policy\": {}, \"bc7_effort\": {}, \"bc1_level\": {}, "
        "\"target_formats\": \"{}\"}}",
        ModeName(options.mode), QualityPolicy, effort, bc1_level, TargetFormats(options.formats));
    if (!writer.Put(texture, new_levels, encoding, !rewrite)) {
        return {};
    }
    bool complete = true;
    for (u32 level = 0; level < texture.levels; ++level) {
        complete &= std::ranges::any_of(new_levels, [&](const auto& l) { return l.level == level; }) ||
                    (!rewrite && !lacks(level));
    }
    return {.outcome = Outcome::Converted,
            .format = format,
            .bytes = bytes,
            .keep_export = !SuitsAnyTexture(format, options.formats) && !complete};
}

/// A level set export (<id>.astc.json + <id>.astc).
Result ConvertSet(const fs::path& json_path, const std::string& json_text,
                  const BcnConvertOptions& options, BcnPackWriter& writer,
                  const std::stop_token& stop) {
    const auto set = ParseAstcLevelSet(json_text);
    if (!set) {
        return {.outcome = Outcome::Incomplete};
    }
    const auto data = ReadFile(fs::path(json_path).replace_extension()); // <id>.astc
    const auto guest =
        data ? AssembleAstcLevelSet(
                   *set, std::span(reinterpret_cast<const u8*>(data->data()), data->size()))
             : std::nullopt;
    if (!guest) {
        return {.outcome = Outcome::Incomplete};
    }
    return ConvertLevels(*set, *guest, options, writer, stop);
}

/// An export: a level set (<id>.astc.json + <id>.astc).
Result ConvertOne(const fs::path& json_path, const BcnConvertOptions& options,
                  BcnPackWriter& writer, const std::stop_token& stop) {
    const auto json = ReadFile(json_path);
    if (!json || ClassifyAstcExportJson(*json) != AstcExportKind::LevelSet) {
        return {.outcome = Outcome::Incomplete};
    }
    return ConvertSet(json_path, *json, options, writer, stop);
}

/// The level set exports in `dir`. Exports of the older whole-texture kind (an .astc.json with
/// "eden_format" and no "level_set", and its .astc) are deleted with remove_old (this version
/// doesn't read them), and left out; other files are left alone.
std::vector<fs::path> ListExports(const std::string& dir, bool remove_old) {
    std::vector<fs::path> list;
    std::error_code ec;
    size_t removed = 0;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string name = it->path().filename().string();
        if (name.size() <= 10 || !name.ends_with(".astc.json")) {
            continue;
        }
        const auto json = ReadFile(it->path());
        if (!json) {
            continue;
        }
        const AstcExportKind kind = ClassifyAstcExportJson(*json);
        if (kind == AstcExportKind::LevelSet) {
            list.push_back(it->path());
        } else if (kind == AstcExportKind::OldWholeTexture && remove_old) {
            // The JSON first: data without its JSON is never read.
            std::error_code remove_ec;
            if (fs::remove(it->path(), remove_ec)) {
                fs::remove(fs::path(it->path()).replace_extension(), remove_ec);
                ++removed;
            }
        }
    }
    if (removed > 0) {
        LOG_INFO(HW_GPU, "BCn conversion: removed {} exports of the older whole-texture kind",
                 removed);
    }
    std::ranges::sort(list);
    return list;
}

/// The packed textures of a cache folder, by id.
struct PackedTextures {
    std::optional<BcnPackIndex> index;
    std::unordered_map<u64, const BcnPackTexture*> by_id;

    explicit PackedTextures(const std::string& cache_dir)
        : index{cache_dir.empty() ? std::nullopt : ReadBcnPackIndex(cache_dir)} {
        if (index) {
            for (const BcnPackTexture& texture : index->textures) {
                by_id[texture.id] = &texture;
            }
        }
    }
    [[nodiscard]] const BcnPackTexture* Find(u64 id) const {
        const auto it = by_id.find(id);
        return it != by_id.end() ? it->second : nullptr;
    }
};

/// Megapixels of a level set export's saved levels (all layers), and whether the cache already
/// has every one of them.
struct ExportState {
    double mpx = 0;
    bool cached = false;
};
ExportState InspectExport(const fs::path& json_path, const PackedTextures& packed) {
    const auto json = ReadFile(json_path);
    if (!json) {
        return {};
    }
    const auto set = ParseAstcLevelSet(*json);
    if (!set) {
        return {};
    }
    const BcnPackTexture* const texture = packed.Find(set->id);
    ExportState state{.cached = true};
    for (const AstcSetLevel& level : set->levels) {
        const Extent3D size = MipSize(set->info.size, level.level);
        state.mpx += double(size.width) * size.height * set->info.resources.layers / 1e6;
        state.cached &= texture != nullptr && level.level < texture->levels &&
                        texture->level_data[level.level].Held();
    }
    return state;
}

u32 WorkerThreads(const BcnConvertOptions& options) {
    const u32 cores = (std::max)(1U, std::thread::hardware_concurrency());
    return options.threads ? options.threads : (std::max)(1U, cores - 1);
}
} // Anonymous namespace

double EstimateConvertSeconds(double mpx, const BcnConvertOptions& options) {
    // Thread-seconds per megapixel on a Ryzen 7 8700G (MP4 textures): ASTC decode and BC7 by
    // effort. Modes that store some textures as BC1 come out faster; this stays on the safe side.
    static constexpr double Decode = 0.06;
    static constexpr std::array<double, 7> Bc7 = {0.14, 0.30, 0.48, 0.65, 0.82, 2.6, 5.3};
    const int effort = options.bc7_effort >= 0 ? (std::min)(options.bc7_effort, 6) : 4;
    const double rate = Decode + (options.formats.bc7 ? Bc7[effort] : 0.5);
    return mpx * rate / WorkerThreads(options);
}

BcnGpuInfo QueryBcnGpuFormats() try {
    Vulkan::vk::InstanceDispatch dld;
    const auto library = Vulkan::OpenLibrary();
    if (!library || !library->IsOpen()) {
        return {};
    }
    const Vulkan::vk::Instance instance =
        Vulkan::CreateInstance(*library, dld, VK_API_VERSION_1_1);
    const std::vector<VkPhysicalDevice> devices = instance.EnumeratePhysicalDevices();
    const size_t index = Settings::values.vulkan_device.GetValue();
    if (index >= devices.size()) {
        return {};
    }
    const Vulkan::vk::PhysicalDevice device(devices[index], dld);
    BcnGpuInfo info{.known = true, .device_name = device.GetProperties().deviceName};
    const bool bc = device.GetFeatures().textureCompressionBC == VK_TRUE;
    const auto supports = [&](std::initializer_list<VkFormat> variants) {
        constexpr VkFormatFeatureFlags wanted =
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
        return bc && std::ranges::all_of(variants, [&](VkFormat format) {
                   return (device.GetFormatProperties(format).optimalTilingFeatures & wanted) ==
                          wanted;
               });
    };
    info.formats = BcnGpuFormats{
        .bc1 = supports({VK_FORMAT_BC1_RGBA_UNORM_BLOCK, VK_FORMAT_BC1_RGBA_SRGB_BLOCK}),
        .bc3 = supports({VK_FORMAT_BC3_UNORM_BLOCK, VK_FORMAT_BC3_SRGB_BLOCK}),
        .bc4 = supports({VK_FORMAT_BC4_UNORM_BLOCK}),
        .bc5 = supports({VK_FORMAT_BC5_UNORM_BLOCK}),
        .bc7 = supports({VK_FORMAT_BC7_UNORM_BLOCK, VK_FORMAT_BC7_SRGB_BLOCK}),
    };
    return info;
} catch (const Vulkan::vk::Exception& e) {
    LOG_WARNING(HW_GPU, "BCn conversion: can't query the GPU's formats: {}", e.what());
    return {};
}

BcnExportSummary ScanAstcExports(const std::string& export_dir, const std::string& cache_dir) {
    BcnExportSummary summary;
    std::error_code ec;
    const PackedTextures packed(cache_dir);
    for (const fs::path& json : ListExports(export_dir, false)) {
        ++summary.textures;
        const u64 size = fs::file_size(fs::path(json).replace_extension(), ec);
        summary.bytes += ec ? 0 : size;
        const auto [mpx, cached] = InspectExport(json, packed);
        summary.cached += cached;
        summary.mpx += mpx;
        summary.pending_mpx += cached ? 0 : mpx;
    }
    summary.cache_textures = packed.index ? packed.index->textures.size() : 0;
    for (fs::directory_iterator it(cache_dir, ec), end; !cache_dir.empty() && !ec && it != end;
         it.increment(ec)) {
        if (it->path().extension() == ".pack") {
            const u64 size = it->file_size(ec);
            summary.cache_bytes += ec ? 0 : size;
            ec.clear();
        }
    }
    return summary;
}

BcnConvertStatus ConvertAstcExports(const BcnConvertOptions& options,
                                    const std::function<void(const BcnConvertStatus&)>& progress,
                                    std::stop_token stop) {
    const std::vector<fs::path> exports = ListExports(options.export_dir, true);
    BcnConvertStatus status{.total = exports.size()};
    const std::unique_ptr<BcnPackWriter> writer = BcnPackWriter::Open(options.cache_dir);
    if (!writer) {
        LOG_WARNING(HW_GPU, "BCn conversion: can't write to {}", options.cache_dir);
        return status;
    }
    // Pixels to process, for progress estimates (entries the cache has are skipped).
    std::vector<double> export_mpx(exports.size());
    const PackedTextures packed(options.cache_dir);
    for (size_t i = 0; i < exports.size(); ++i) {
        const auto [mpx, cached] = InspectExport(exports[i], packed);
        export_mpx[i] = cached && !options.reencode ? 0 : mpx;
        status.total_mpx += export_mpx[i];
    }
    std::mutex mutex;
    std::atomic<size_t> next{0};
    // The textures converted so far become visible to a running game every few seconds; their
    // exports are deleted after that.
    auto last_commit = std::chrono::steady_clock::now();
    std::vector<fs::path> to_delete;
    const auto commit_and_delete = [&] {
        if (!writer->Commit()) {
            return;
        }
        for (const fs::path& json : to_delete) {
            // The JSON first: Eden adds a level set's new levels to its files only while the
            // JSON is there (and starts them again once it's gone).
            std::error_code ec;
            status.deleted += fs::remove(json, ec) ? 1 : 0;
            fs::remove(fs::path(json).replace_extension(), ec); // <key>.astc
        }
        to_delete.clear();
    };
    const auto worker = [&] {
        for (size_t i; !stop.stop_requested() && (i = next++) < exports.size();) {
            Result result;
            try {
                result = ConvertOne(exports[i], options, *writer, stop);
            } catch (const std::exception& e) {
                LOG_ERROR(HW_GPU, "BCn conversion of {} failed: {}", exports[i].string(),
                          e.what());
            }
            if (result.outcome == Outcome::Cancelled) {
                break;
            }
            std::scoped_lock lock{mutex};
            // Deleted once the index lists what was converted (at the next commit).
            if (options.delete_converted && !result.keep_export &&
                (result.outcome == Outcome::Converted || result.outcome == Outcome::Cached)) {
                to_delete.push_back(exports[i]);
            }
            if (std::chrono::steady_clock::now() - last_commit >= std::chrono::seconds(2)) {
                commit_and_delete();
                last_commit = std::chrono::steady_clock::now();
            }
            ++status.processed;
            status.processed_mpx += export_mpx[i];
            switch (result.outcome) {
            case Outcome::Converted:
                ++status.converted;
                status.written_bytes += result.bytes;
                switch (result.format) {
                case Format::BC1:
                    ++status.bc1;
                    break;
                case Format::BC3:
                    ++status.bc3;
                    break;
                case Format::BC4:
                    ++status.bc4;
                    break;
                case Format::BC5:
                    ++status.bc5;
                    break;
                case Format::BC7:
                    ++status.bc7;
                    break;
                }
                break;
            case Outcome::Cached:
                ++status.already_cached;
                break;
            case Outcome::Incomplete:
                ++status.incomplete;
                break;
            case Outcome::Unsupported:
                ++status.unsupported;
                break;
            case Outcome::Failed:
            case Outcome::Cancelled:
                ++status.failed;
                break;
            }
            if (progress) {
                progress(status);
            }
        }
    };
    const u32 num_threads = WorkerThreads(options);
    {
        std::vector<std::jthread> threads;
        for (u32 t = 0; t < num_threads; ++t) {
            threads.emplace_back(worker);
        }
    }
    commit_and_delete();
    LOG_INFO(HW_GPU,
             "BCn conversion ({}): {} of {} exports, {} converted (BC1 {}, BC3 {}, BC4 {}, BC5 {}, "
             "BC7 {}), {} already cached, {} incomplete, {} unsupported, {} failed, {} deleted",
             TargetFormats(options.formats), status.processed, status.total, status.converted,
             status.bc1, status.bc3, status.bc4, status.bc5, status.bc7, status.already_cached,
             status.incomplete, status.unsupported, status.failed, status.deleted);
    return status;
}

void ConvertExportsAtStart(const BcnGpuFormats& formats,
                           const std::function<void(size_t, size_t)>& progress,
                           std::stop_token stop) {
    if (!Settings::values.bcn_convert_on_start.GetValue()) {
        return;
    }
    const std::string cache_dir = BcnCacheDir();
    const std::string export_dir = BcnExportDir();
    if (cache_dir.empty() || export_dir.empty() || !formats.Any()) {
        return;
    }
    if (ScanAstcExports(export_dir, cache_dir).pending_mpx == 0) {
        return; // nothing new
    }
    const BcnConvertOptions options{
        .export_dir = export_dir,
        .cache_dir = cache_dir,
        .mode = static_cast<BcnConvertMode>(
            std::min<u32>(Settings::values.bcn_convert_mode.GetValue(), 3)),
        .bc7_effort = Settings::values.bcn_convert_bc7_effort.GetValue(),
        .formats = formats,
        .delete_converted = !Settings::values.bcn_convert_keep_exports.GetValue(),
    };
    ConvertAstcExports(
        options,
        [&progress](const BcnConvertStatus& status) {
            if (progress) {
                progress(status.processed, status.total);
            }
        },
        stop);
}

} // namespace VideoCommon
