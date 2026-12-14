// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <deque>
#include <optional>
#include <span>

#include "common/common_types.h"
#include "video_core/texture_cache/types.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;
class MemoryAllocator;
class Scheduler;

/// Read feedback (EDEN_READ_FEEDBACK): shaders store 1 to the slot of each texture array element
/// they read (Shader::Info::uses_read_feedback). Each draw stage gets zeroed slots in a
/// host-visible ring; once the GPU is done with them, the elements that were read are reported.
class ReadFeedback {
public:
    /// Consecutive slots [first, end) holding one image view's descriptor.
    struct Run {
        u32 first;
        u32 end;
        VideoCommon::ImageId image;
        u64 image_serial;
        u32 levels; ///< mask of the levels the view can sample

        bool operator==(const Run&) const = default;
    };
    struct Slice {
        VkBuffer buffer;
        VkDeviceAddress address;
        VkDeviceSize offset;
        VkDeviceSize size;
    };
    struct Stats {
        u64 stages;    ///< draw stages given slots
        u64 shared;    ///< draw stages that reused the previous stage's slots
        u64 runs;      ///< array views recorded
        u64 runs_read; ///< of those, views a shader read
        u64 ring_full; ///< draw stages left without slots (they don't report: no reads confirmed)
        u64 draws_feedback; ///< draws of pipelines with plain variants that used the feedback one
        u64 draws_plain;    ///< ...that used the plain one
        u64 switches;       ///< ...that used another variant than the pipeline's previous draw
    };

    /// assume_read: every reported view counts as read (EDEN_READ_FEEDBACK=all).
    explicit ReadFeedback(const Device& device, MemoryAllocator& allocator, Scheduler& scheduler,
                          bool assume_read);
    ~ReadFeedback();

    /// Zeroed slots for one draw stage, recorded with the views they cover and the draw's place in
    /// the texture cache's access order; nullopt when the ring has no free space. A stage with
    /// the same slots and views as the previous one shares its slots when no guest write came in
    /// between (last_write_seq): a read through either is a read of the same images' same data.
    std::optional<Slice> Allocate(u32 slots, u64 access_seq, u64 last_write_seq,
                                  std::span<const Run> runs);

    /// Slots whose writes nobody reads, for a draw stage Allocate had no room for.
    [[nodiscard]] Slice Sink(u32 slots) const;

    /// Whether slots are handed out yet (from the first frame boundary on).
    [[nodiscard]] bool Ready() const noexcept {
        return cleared;
    }

    /// Makes shader writes so far visible to the host once the GPU passes this point. Called
    /// outside of render passes, once per frame.
    void CoverPending();

    /// Reports each run of a finished draw stage that a shader read: on_read(run, access_seq).
    template <typename F>
    void Collect(F&& on_read) {
        while (!pending.empty()) {
            const Pending& front = pending.front();
            if (front.covered_tick == 0 || !IsFree(front.covered_tick)) {
                break;
            }
            const u32* const slots = SlotsAt(front.offset);
            for (u32 i = 0; i < front.num_runs; ++i) {
                const Run& run = runs[i];
                bool read = assume_read;
                for (u32 slot = run.first; slot < run.end && !read; ++slot) {
                    read = slots[slot] != 0;
                }
                if (read) {
                    ++stats.runs_read;
                    on_read(run, front.access_seq);
                }
            }
            runs.erase(runs.begin(), runs.begin() + front.num_runs);
            pending.pop_front();
            // The oldest pending slice starts the occupied space (it may be at the ring's start).
            tail = pending.empty() ? 0 : pending.front().offset;
        }
        if (pending.empty()) {
            head = 0;
        }
    }

    /// Counters since the last call.
    [[nodiscard]] Stats TakeStats();

    /// Counts a draw of a pipeline with plain variants (see GraphicsPipeline::ConfigureDraw).
    void CountDraw(bool plain, bool switched) noexcept {
        ++(plain ? stats.draws_plain : stats.draws_feedback);
        stats.switches += switched;
    }

private:
    struct Pending {
        VkDeviceSize offset;
        VkDeviceSize size;
        u32 slots;
        u32 num_runs;     ///< its runs are the next num_runs of `runs`
        u64 access_seq;
        u64 covered_tick; ///< tick of the barrier after it (0 until one is recorded)
    };

    [[nodiscard]] bool IsFree(u64 tick) const;
    [[nodiscard]] const u32* SlotsAt(VkDeviceSize offset);
    [[nodiscard]] Slice SliceAt(const Pending& slice) const;

    const Device& device;
    Scheduler& scheduler;
    vk::Buffer buffer;   ///< the slots shaders write (device memory), then the sink
    vk::Buffer readback; ///< their copies for the CPU
    VkDeviceAddress address{};
    VkDeviceSize capacity{};
    VkDeviceSize alignment{};
    VkDeviceSize head{}; ///< where the next slice starts
    VkDeviceSize tail{}; ///< start of the oldest pending slice's space
    std::deque<Pending> pending;
    std::deque<Run> runs; ///< the pending slices' runs, in order
    Stats stats{};
    bool assume_read{}; ///< EDEN_READ_FEEDBACK=all
    bool cleared{};     ///< the slots' first clear is recorded
};

} // namespace Vulkan
