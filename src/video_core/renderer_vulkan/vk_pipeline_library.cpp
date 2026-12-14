// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cstdlib>
#include <string_view>

#ifdef __linux__
#include <sched.h>
#endif

#include "common/logging.h"
#include "common/settings.h"
#include "common/thread.h"
#include "video_core/renderer_vulkan/vk_pipeline_library.h"

namespace Vulkan {

PipelineLibraryMode RequestedPipelineLibraryMode() {
    const char* const value = std::getenv("EDEN_PIPELINE_LIBRARIES");
    if (value == nullptr || value[0] == '\0') {
        return Settings::values.use_pipeline_libraries.GetValue() ? PipelineLibraryMode::InSession
                                                                  : PipelineLibraryMode::Off;
    }
    if (value[0] == '0') {
        return PipelineLibraryMode::Off;
    }
    return std::string_view{value} == "boot" ? PipelineLibraryMode::NextBoot
                                             : PipelineLibraryMode::InSession;
}

bool PipelineLibrariesAtBootTest(u64 key_hash) {
    static const int mode = [] {
        const char* const value = std::getenv("EDEN_PIPELINE_LIBRARIES_AT_BOOT");
        if (value == nullptr) {
            return 0;
        }
        return value[0] == '1' ? 1 : std::string_view{value} == "half" ? 2 : 0;
    }();
    return mode == 1 || (mode == 2 && (key_hash & 1) != 0);
}

PipelineLibraryCache::PipelineLibraryCache(PipelineLibraryMode mode_) : mode{mode_} {
    if (mode != PipelineLibraryMode::InSession) {
        return;
    }
    optimizer = std::make_unique<Common::ThreadWorker>(1, "PipelineOptimizer");
    optimizer->QueueWork([] {
        // Only time no other thread wants: the optimized pipelines are not needed to play.
#ifdef __linux__
        const sched_param param{};
        if (sched_setscheduler(0, SCHED_IDLE, &param) != 0) {
            Common::SetCurrentThreadPriority(Common::ThreadPriority::Low);
        }
#else
        Common::SetCurrentThreadPriority(Common::ThreadPriority::Low);
#endif
    });
}

PipelineLibraryCache::~PipelineLibraryCache() {
    StopOptimizing();
}

VkPipeline PipelineLibraryCache::Get(PipelineLibraryPart part, u64 key,
                                     const std::function<vk::Pipeline()>& create) {
    const size_t index = static_cast<size_t>(part);
    Entry* entry;
    bool fresh;
    {
        std::scoped_lock lock{mutex};
        auto [it, inserted] = libraries[index].try_emplace(key);
        if (inserted) {
            it->second = std::make_unique<Entry>();
        }
        entry = it->second.get();
        fresh = inserted;
    }
    try {
        std::call_once(entry->once, [&] { entry->pipeline = create(); });
    } catch (const vk::Exception& exception) {
        LOG_ERROR(Render_Vulkan, "Pipeline library creation failed: {}", exception.what());
        return VK_NULL_HANDLE;
    }
    ++(fresh ? stats.created : stats.reused)[index];
    return *entry->pipeline;
}

void PipelineLibraryCache::QueueOptimization(std::function<void()> job) {
    if (optimizer) {
        optimizer->QueueWork(std::move(job));
    }
}

void PipelineLibraryCache::StopOptimizing() {
    optimizer.reset();
}

void PipelineLibraryCache::LogStats() const {
    const auto ms = [](const std::atomic<u64>& us) { return f64(us.load()) / 1000.0; };
    LOG_INFO(Render_Vulkan,
             "Pipeline libraries: created/reused vertex input {}/{}, pre-rasterization {}/{}, "
             "fragment shader {}/{}, fragment output {}/{} ({:.1f} ms); {} linked ({:.1f} ms), "
             "{} fell back to monolithic; {} optimized ({:.1f} ms), {} swapped in",
             stats.created[0].load(), stats.reused[0].load(), stats.created[1].load(),
             stats.reused[1].load(), stats.created[2].load(), stats.reused[2].load(),
             stats.created[3].load(), stats.reused[3].load(), ms(stats.create_us),
             stats.linked.load(), ms(stats.link_us), stats.fallbacks.load(),
             stats.optimized.load(), ms(stats.optimize_us), stats.swapped.load());
}

} // namespace Vulkan
