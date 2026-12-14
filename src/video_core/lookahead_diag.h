// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <vector>

#include "common/common_types.h"

/// EDEN_LOOKAHEAD_DIAG=1: how far ahead new graphics pipelines could be seen. At each pipeline
/// cache miss the GPU thread is processing some command list while the game may have submitted
/// later ones already; a later miss of the same frame whose command list was submitted by then
/// could have been found (and translated in parallel) by reading ahead. Logged per frame with
/// several misses, and in totals.
namespace VideoCore::LookaheadDiag {

[[nodiscard]] bool Enabled();
/// The game submitted a command list (any thread).
void NoteSubmitted();
/// The GPU thread starts processing the next submitted command list.
void NoteProcessing();
/// The shader address registers (program region, each stage's offset; 0 for disabled stages).
struct ShaderState {
    u64 region{};
    std::array<u32, 6> offsets{};
    std::array<bool, 6> enabled{};
};
/// What reading ahead in the command list being processed found: shader addresses written to
/// the shader registers directly (macros can write them too, unseen: counted).
struct ScanResult {
    std::vector<u64> addresses;
    u64 words{};
    u64 macro_calls{};
};
using ScanFn = ScanResult (*)(void* pusher, const ShaderState& state);
/// The command processor whose commands are executing now (GPU thread).
void SetScanner(void* pusher, ScanFn scan);
/// A graphics pipeline cache miss (GPU thread), with its shader registers.
void NoteMiss(const ShaderState& state);
/// A frame was presented (GPU thread).
void EndFrame();
/// Maxwell3D is executing a macro (GPU thread).
void SetInMacro(bool in_macro);
/// A write to a shader address register (program region, a stage's enable or offset).
void NoteShaderRegisterWrite();

} // namespace VideoCore::LookaheadDiag
