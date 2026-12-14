// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/common_types.h"
#include "video_core/texture_cache/image_info.h"

namespace VideoCommon {

/// The saved levels of one ASTC texture (a "level set"). Levels are saved one by one, once a
/// shader has read them since they were last written, so a texture a game streams in over time
/// (its sharpest levels last) gains levels in its set as they're drawn, and levels that are
/// never loaded are never saved.
///
/// In the export folder: <id>.astc holds each saved level's layers as the guest's block-linear
/// bytes, appended as they're saved; <id>.astc.json holds the texture's layout and, per saved
/// level, each layer's offset in <id>.astc and guest hash (AnalyzeAstcGuest). The JSON is
/// replaced last (written aside and renamed), so it only lists data that's in the file.
/// The converter encodes the levels the cache's texture with the same id (in its packs) doesn't
/// hold yet, in that texture's format. This is the only kind of export.
struct AstcSetLevel {
    u32 level = 0;
    std::vector<u64> guest_hashes; ///< per layer
    std::vector<u64> offsets;      ///< per layer, in <id>.astc
};

struct AstcLevelSet {
    u64 id = 0;
    ImageInfo info;
    std::vector<AstcSetLevel> levels; ///< ascending level numbers

    [[nodiscard]] const AstcSetLevel* Find(u32 level) const;
};

/// A new set's id: from the texture's layout and its largest saved level's guest hashes, so a
/// texture gets the same id wherever it's saved first that way.
[[nodiscard]] u64 AstcLevelSetId(const ImageInfo& info, u32 level,
                                 std::span<const u64> guest_hashes);

/// What an .astc.json is: a level set's, or a whole-texture export of an older version (which
/// this version deletes; diagnostics write those too, elsewhere: WriteAstcGuestExport).
/// Unknown for a file that doesn't parse or is neither.
enum class AstcExportKind { LevelSet, OldWholeTexture, Unknown };
[[nodiscard]] AstcExportKind ClassifyAstcExportJson(std::string_view json);

/// Parses a level set's JSON; nullopt if it isn't one or doesn't describe a 2D ASTC texture.
[[nodiscard]] std::optional<AstcLevelSet> ParseAstcLevelSet(std::string_view json);

/// The texture's guest memory with the set's levels in place and zeros elsewhere, from
/// <id>.astc's bytes; nullopt if a listed level lies outside them.
[[nodiscard]] std::optional<std::vector<u8>> AssembleAstcLevelSet(const AstcLevelSet& set,
                                                                  std::span<const u8> data);

/// Saves the levels in read_levels (a bit per level: those shaders read since the texture was
/// last written) that hold whole, valid ASTC data, into the texture's level set in `dir`, on a
/// background thread. The texture's set (in the export folder or the BCn cache) is one holding
/// some of these levels, every level it has in common with them equal (the one with the most in
/// common); a new set if there's none. Levels the set already holds aren't saved again.
void SaveAstcLevels(const ImageInfo& info, std::span<const u8> guest, u32 read_levels,
                    const std::string& dir);

} // namespace VideoCommon
