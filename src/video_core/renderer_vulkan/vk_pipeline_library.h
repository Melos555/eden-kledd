// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "common/common_types.h"
#include "common/thread_worker.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;

/// Settings::values.use_pipeline_libraries, or EDEN_PIPELINE_LIBRARIES overriding it: pipelines
/// built while playing link graphics pipeline libraries (VK_EXT_graphics_pipeline_library). =1 (and
/// the setting) builds each one's optimized pipeline in the background and swaps it in; =boot
/// leaves that to the next boot, whose cache load builds them optimized; =0 turns them off.
enum class PipelineLibraryMode {
    Off,
    InSession,
    NextBoot,
};

[[nodiscard]] PipelineLibraryMode RequestedPipelineLibraryMode();

/// EDEN_PIPELINE_LIBRARIES_AT_BOOT=1 (testing): the pipeline cache's pipelines are built from
/// libraries at boot too, so every pipeline a game has goes through them; =half: every other one
/// (by key hash), mixing them with whole pipelines as a session with new pipelines does.
[[nodiscard]] bool PipelineLibrariesAtBootTest(u64 key_hash);

/// The four graphics pipeline library parts.
enum class PipelineLibraryPart : u32 {
    VertexInput,
    PreRasterization,
    FragmentShader,
    FragmentOutput,
};

/// Graphics pipeline libraries by key (PipelineLibraryKeys), shared by the pipelines built while
/// playing, and the worker building their optimized pipelines at idle priority.
class PipelineLibraryCache {
public:
    explicit PipelineLibraryCache(PipelineLibraryMode mode);
    ~PipelineLibraryCache();

    PipelineLibraryCache(const PipelineLibraryCache&) = delete;
    PipelineLibraryCache& operator=(const PipelineLibraryCache&) = delete;

    /// The library of `part` with `key`, created by `create` the first time (callers asking for
    /// it meanwhile wait). Null if creating it failed.
    [[nodiscard]] VkPipeline Get(PipelineLibraryPart part, u64 key,
                                 const std::function<vk::Pipeline()>& create);

    [[nodiscard]] bool OptimizesInSession() const noexcept {
        return mode == PipelineLibraryMode::InSession;
    }

    /// Runs `job` on the optimizing worker (idle priority).
    void QueueOptimization(std::function<void()> job);

    /// Stops the optimizing worker, dropping queued jobs (before pipelines are destroyed).
    void StopOptimizing();

    /// Counters for the log: libraries created and reused, links, optimized pipelines.
    struct Stats {
        std::array<std::atomic<u64>, 4> created{};
        std::array<std::atomic<u64>, 4> reused{};
        std::atomic<u64> linked{};
        std::atomic<u64> optimized{};
        std::atomic<u64> swapped{};
        std::atomic<u64> fallbacks{};
        std::atomic<u64> create_us{};
        std::atomic<u64> link_us{};
        std::atomic<u64> optimize_us{};
    };
    Stats stats;

    void LogStats() const;

private:
    struct Entry {
        std::once_flag once;
        vk::Pipeline pipeline;
    };

    PipelineLibraryMode mode;
    std::mutex mutex;
    std::array<std::unordered_map<u64, std::unique_ptr<Entry>>, 4> libraries;
    std::unique_ptr<Common::ThreadWorker> optimizer;
};

} // namespace Vulkan
