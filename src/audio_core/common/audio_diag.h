// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

// Diagnostics for audio clicks, enabled with EDEN_AUDIO_DIAG=1. Once a second it logs:
//  - host callbacks: how many, their size in frames, and frames filled because the queue was empty
//  - renders: how many, and the gaps between them (bursts show as many gaps under 1 ms)
//  - game updates: how many, and the most renders that happened between two of them
//  - voices that ran out of wave buffers: mid-stream (the game didn't refill in time) versus
//    after a buffer marked as the end of its stream

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <mutex>

#include "common/common_types.h"
#include "common/logging.h"

namespace AudioCore::Diag {

inline bool Enabled() {
    static const bool enabled = std::getenv("EDEN_AUDIO_DIAG") != nullptr;
    return enabled;
}

struct Counters {
    std::atomic<u64> callbacks{};
    std::atomic<u64> callback_min{~0ULL};
    std::atomic<u64> callback_max{};
    std::atomic<u64> underrun_callbacks{};
    std::atomic<u64> underrun_frames{};
    std::atomic<u64> queued_min{~0ULL};
    std::atomic<u64> renders{};
    std::atomic<u64> gap_under_1ms{};
    std::atomic<u64> gap_1_to_4ms{};
    std::atomic<u64> gap_4_to_6ms{};
    std::atomic<u64> gap_over_6ms{};
    std::atomic<u64> gap_max_us{};
    std::atomic<u64> updates{};
    std::atomic<u64> renders_since_update{};
    std::atomic<u64> renders_per_update_max{};
    std::atomic<u64> dry_mid_stream{};
    std::atomic<u64> dry_after_stream_end{};
    std::atomic<u64> dry_samples{};
    std::atomic<u64> loops_finite{};
    std::atomic<u64> loops_infinite{};
    std::atomic<u64> loop_len_min{~0ULL};
    std::atomic<u64> loop_len_max{};
};

inline Counters& Get() {
    static Counters counters;
    return counters;
}

inline void AtomicMax(std::atomic<u64>& target, u64 value) {
    u64 current = target.load(std::memory_order_relaxed);
    while (value > current && !target.compare_exchange_weak(current, value)) {
    }
}

inline void AtomicMin(std::atomic<u64>& target, u64 value) {
    u64 current = target.load(std::memory_order_relaxed);
    while (value < current && !target.compare_exchange_weak(current, value)) {
    }
}

inline void Report() {
    using Clock = std::chrono::steady_clock;
    static std::mutex mutex;
    static const Clock::time_point start = Clock::now();
    static Clock::time_point last = start;
    std::scoped_lock lock{mutex};
    const Clock::time_point now = Clock::now();
    if (now - last < std::chrono::seconds{1}) {
        return;
    }
    last = now;
    Counters& c = Get();
    const u64 callback_min = c.callback_min.exchange(~0ULL);
    const u64 queued_min = c.queued_min.exchange(~0ULL);
    const u64 loop_len_min = c.loop_len_min.exchange(~0ULL);
    LOG_INFO(Audio,
             "AudioDiag t={:.1f}s callbacks={} frames={}-{} underruns={} ({} frames) "
             "min_queued={} | renders={} gaps <1ms={} 1-4={} 4-6={} >6={} max={:.1f}ms | "
             "updates={} max_renders_per_update={} | voices dry: mid-stream={} after-end={} "
             "({} samples silenced) | buffer replays: counted={} endless={} length={}-{}",
             std::chrono::duration<double>(now - start).count(), c.callbacks.exchange(0),
             callback_min == ~0ULL ? 0 : callback_min, c.callback_max.exchange(0),
             c.underrun_callbacks.exchange(0), c.underrun_frames.exchange(0),
             queued_min == ~0ULL ? 0 : queued_min, c.renders.exchange(0),
             c.gap_under_1ms.exchange(0), c.gap_1_to_4ms.exchange(0), c.gap_4_to_6ms.exchange(0),
             c.gap_over_6ms.exchange(0), c.gap_max_us.exchange(0) / 1000.0,
             c.updates.exchange(0), c.renders_per_update_max.exchange(0),
             c.dry_mid_stream.exchange(0), c.dry_after_stream_end.exchange(0),
             c.dry_samples.exchange(0), c.loops_finite.exchange(0), c.loops_infinite.exchange(0),
             loop_len_min == ~0ULL ? 0 : loop_len_min, c.loop_len_max.exchange(0));
}

/// Host audio callback of a render stream that has received data.
inline void OnCallback(u64 frames, u64 underrun_frames, u64 queued_at_start) {
    Counters& c = Get();
    c.callbacks++;
    AtomicMin(c.callback_min, frames);
    AtomicMax(c.callback_max, frames);
    AtomicMin(c.queued_min, queued_at_start);
    if (underrun_frames > 0) {
        c.underrun_callbacks++;
        c.underrun_frames += underrun_frames;
    }
    Report();
}

/// A render cycle starts (called from the DSP thread only).
inline void OnRender() {
    using Clock = std::chrono::steady_clock;
    static Clock::time_point last{};
    const Clock::time_point now = Clock::now();
    Counters& c = Get();
    c.renders++;
    c.renders_since_update++;
    if (last != Clock::time_point{}) {
        const u64 gap_us = static_cast<u64>(
            std::chrono::duration_cast<std::chrono::microseconds>(now - last).count());
        AtomicMax(c.gap_max_us, gap_us);
        if (gap_us < 1000) {
            c.gap_under_1ms++;
        } else if (gap_us < 4000) {
            c.gap_1_to_4ms++;
        } else if (gap_us <= 6000) {
            c.gap_4_to_6ms++;
        } else {
            c.gap_over_6ms++;
        }
    }
    last = now;
}

/// The game updated the first renderer session (RequestUpdate).
inline void OnUpdate() {
    Counters& c = Get();
    c.updates++;
    AtomicMax(c.renders_per_update_max, c.renders_since_update.exchange(0));
}

/// A playing voice found no valid wave buffer while decoding.
inline void OnVoiceDry(bool after_stream_end, u64 silenced_samples) {
    Counters& c = Get();
    (after_stream_end ? c.dry_after_stream_end : c.dry_mid_stream)++;
    c.dry_samples += silenced_samples;
}

/// A voice's wave buffer looped back to replay (finite loop count or endless).
inline void OnLoop(bool endless, u64 length) {
    Counters& c = Get();
    (endless ? c.loops_infinite : c.loops_finite)++;
    AtomicMin(c.loop_len_min, length);
    AtomicMax(c.loop_len_max, length);
}

} // namespace AudioCore::Diag
