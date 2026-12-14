// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <atomic>
#include <unordered_set>
#include <cstdlib>
#include <vector>

#include "common/common_types.h"
#include "common/logging.h"
#include "video_core/lookahead_diag.h"

namespace VideoCore::LookaheadDiag {
namespace {
std::atomic<u64> submitted{0};
u64 processing{0}; ///< GPU thread only

struct Miss {
    u64 list;      ///< The command list being processed
    u64 submitted; ///< Lists submitted by then
    std::array<u64, 6> shaders; ///< Its stages' shader addresses (0: none)
};
std::vector<Miss> misses; ///< This frame's, GPU thread only

bool in_macro{};
u64 shader_writes_direct{};
u64 shader_writes_macro{};
void* scan_pusher{};
ScanFn scan_fn{};
std::unordered_set<u64> seen_shaders;  ///< in any miss so far
std::unordered_set<u64> found_shaders; ///< this frame's read ahead, at its first miss
ScanResult last_scan;

struct ShaderTotals {
    u64 new_shaders{}; ///< new shaders of misses after a frame's first
    u64 found{};       ///< ...found by reading ahead at the frame's first miss
    u64 words{};
    u64 macro_calls{};
    u64 scans{};
} shader_totals;

struct Totals {
    u64 frames{};        ///< frames with two misses or more
    u64 later{};         ///< their misses after the first
    u64 at_first{};      ///< ...in a list submitted at the frame's first miss
    u64 same_list{};     ///< ...of those, in the first miss's own list
    u64 at_earlier{};    ///< ...in a list submitted at some earlier miss of the frame
    u64 burst_frames{};  ///< frames with eight misses or more
    u64 burst_later{};
    u64 burst_at_earlier{};
    u64 presented{};
} totals;
} // Anonymous namespace

bool Enabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("EDEN_LOOKAHEAD_DIAG");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
}

void NoteSubmitted() {
    if (Enabled()) {
        submitted.fetch_add(1, std::memory_order_release);
    }
}

void NoteProcessing() {
    if (Enabled()) {
        ++processing;
    }
}

void SetInMacro(bool value) {
    in_macro = value;
}

void NoteShaderRegisterWrite() {
    ++(in_macro ? shader_writes_macro : shader_writes_direct);
}

void SetScanner(void* pusher, ScanFn scan) {
    scan_pusher = pusher;
    scan_fn = scan;
}

void NoteMiss(const ShaderState& state) {
    if (!Enabled()) {
        return;
    }
    Miss miss{processing, submitted.load(std::memory_order_acquire), {}};
    for (size_t i = 0; i < state.offsets.size(); ++i) {
        miss.shaders[i] = state.enabled[i] ? state.region + state.offsets[i] : 0;
    }
    if (misses.empty() && scan_fn != nullptr) {
        last_scan = scan_fn(scan_pusher, state);
        found_shaders.clear();
        found_shaders.insert(last_scan.addresses.begin(), last_scan.addresses.end());
        ++shader_totals.scans;
        shader_totals.words += last_scan.words;
        shader_totals.macro_calls += last_scan.macro_calls;
    }
    misses.push_back(miss);
}

void EndFrame() {
    if (!Enabled()) {
        return;
    }
    ++totals.presented;
    // New shaders (in no earlier miss) of the misses after the frame's first, and how many reading
    // ahead at the first miss found.
    u64 frame_new = 0, frame_found = 0;
    for (size_t i = 0; i < misses.size(); ++i) {
        for (const u64 shader : misses[i].shaders) {
            if (shader == 0 || !seen_shaders.insert(shader).second || i == 0) {
                continue;
            }
            ++frame_new;
            frame_found += found_shaders.contains(shader) ? 1 : 0;
        }
    }
    shader_totals.new_shaders += frame_new;
    shader_totals.found += frame_found;
    if (misses.size() >= 2) {
        const Miss first{misses.front()};
        u64 at_first = 0, same_list = 0, at_earlier = 0;
        u64 seen = first.submitted; // the furthest list submitted at some earlier miss
        for (size_t i = 1; i < misses.size(); ++i) {
            const Miss& miss{misses[i]};
            at_first += miss.list <= first.submitted ? 1 : 0;
            same_list += miss.list == first.list ? 1 : 0;
            at_earlier += miss.list <= seen ? 1 : 0;
            seen = (std::max)(seen, miss.submitted);
        }
        const u64 later = misses.size() - 1;
        ++totals.frames;
        totals.later += later;
        totals.at_first += at_first;
        totals.same_list += same_list;
        totals.at_earlier += at_earlier;
        if (misses.size() >= 8) {
            ++totals.burst_frames;
            totals.burst_later += later;
            totals.burst_at_earlier += at_earlier;
            LOG_INFO(HW_GPU,
                     "Lookahead: frame {}: {} new pipelines; of the {} after the first, {} were in "
                     "lists already submitted at the first ({} in its own list), {} at some "
                     "earlier miss; lists at the first miss: processing {}, submitted {} | new "
                     "shaders after the first {}, found reading ahead {} ({} shader addresses in "
                     "{} words read, {} macro calls); shader register writes so far: {} direct, "
                     "{} from macros",
                     totals.presented, misses.size(), later, at_first, same_list, at_earlier,
                     first.list, first.submitted, frame_new, frame_found,
                     last_scan.addresses.size(), last_scan.words, last_scan.macro_calls,
                     shader_writes_direct, shader_writes_macro);
        }
    }
    misses.clear();
    if (totals.presented % 1800 == 0 && totals.frames != 0) {
        const auto pct = [](u64 part, u64 whole) {
            return whole == 0 ? 0.0 : 100.0 * f64(part) / f64(whole);
        };
        LOG_INFO(HW_GPU,
                 "Lookahead totals: {} frames with several new pipelines, {} misses after a "
                 "frame's first: {:.0f}% visible at the first miss ({:.0f}% in its own list), "
                 "{:.0f}% at some earlier miss; bursts of 8+: {} frames, {:.0f}% visible",
                 totals.frames, totals.later, pct(totals.at_first, totals.later),
                 pct(totals.same_list, totals.later), pct(totals.at_earlier, totals.later),
                 totals.burst_frames, pct(totals.burst_at_earlier, totals.burst_later));
        LOG_INFO(HW_GPU,
                 "Lookahead shaders: {} new after a frame's first miss, {:.0f}% found reading "
                 "ahead ({} scans, {} words, {} macro calls); shader register writes: {} direct, "
                 "{} from macros",
                 shader_totals.new_shaders, pct(shader_totals.found, shader_totals.new_shaders),
                 shader_totals.scans, shader_totals.words, shader_totals.macro_calls,
                 shader_writes_direct, shader_writes_macro);
    }
}

} // namespace VideoCore::LookaheadDiag
