// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <chrono>
#include <cstdlib>
#include <string_view>
#include <deque>
#include <format>
#include <mutex>
#include <string>

#include "common/thread_cpu.h"
#include "common/watchdog.h"

#include "common/logging.h"
#include "video_core/frame_diag.h"

#include <renderdoc_app.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace VideoCore::FrameDiag {
namespace {
std::array<std::atomic<u64>, static_cast<size_t>(Counter::Count)> counters{};

// One per Counter, in order (a missing one would be a null name: checked below).
constexpr std::array ShortNames{
    "guestwait", "gpuwait", "pipes", "pipe_ms", "compute", "img_new", "img_up", "img_up_kib",
    "astc", "bcn", "bcn_kib", "bcn_read_ms", "buf_up_kib", "create_ms", "bcn_lookup_ms",
    "alloc_ms", "refresh_ms", "bcn_up_ms", "bcn_wait_ms", "bcn_open_ms", "bcn_refresh_ms",
    "track_ms", "storage_added", "rescale_up", "rescale_down", "blits", "copies", "passes", "feedback", "img_down",
    "buf_down_kib", "snapshots", "alias_kib", "unswizzle_ms", "snap_reuse", "snap_after_write",
    "tfb_passes", "tfb_bytes", "huge_draws", "tex_inval", "sparse_scan_ms", "sparse_bind_ms",
    "sparse_up_ms", "restore_ms", "reregister_ms", "wide_clip_rt", "guest_stalls",
    "guest_stall_ms", "bcn_staging_ms", "bcn_staging_new", "upload_staging_ms", "upload_read_ms", "bcn_zero_ms", "prefetch_ready", "prefetch_pending",
    "prefetch_never", "prefetch_lead_ms_sum", "bcn_cached_kib", "bcn_cached_read_ms", "gc_deleted", "gc_downloads", "gc_ms", "vram_mib", "uploads_skipped", "alias_copies_skipped",
    "compute_pipe_ms", "build_waits", "build_wait_ms", "skipped_draws", "translate_ms", "emit_ms",
    "object_ms"};
static_assert(ShortNames.size() == static_cast<size_t>(Counter::Count),
              "every frame diag counter needs a short name");

struct FrameRecord {
    u64 frame;
    double ms;
    std::array<u64, static_cast<size_t>(Counter::Count)> values;
};
/// Never destroyed: the watchdog thread may log them while the process exits.
struct RecentFrames {
    std::mutex mutex;
    std::deque<FrameRecord> frames;
};
RecentFrames& Recent() {
    static RecentFrames* const recent_frames = new RecentFrames;
    return *recent_frames;
}

bool IsMicroseconds(size_t i) {
    const std::string_view name = ShortNames[i];
    return name.ends_with("_ms") || name == "guestwait" || name == "gpuwait";
}
bool IsBytes(size_t i) {
    return std::string_view{ShortNames[i]}.ends_with("_kib");
}

/// Logs the recent frames (watchdog report); non-zero counts only.
std::string LogRecentFrames() {
    RecentFrames& recent_frames{Recent()};
    std::unique_lock lock{recent_frames.mutex, std::try_to_lock};
    if (!lock) {
        return "busy";
    }
    const std::deque<FrameRecord>& recent{recent_frames.frames};
    for (const FrameRecord& record : recent) {
        std::string line = std::format("frame {} {:.1f} ms:", record.frame, record.ms);
        for (size_t i = 0; i < record.values.size(); ++i) {
            const u64 value = record.values[i];
            if (value == 0) {
                continue;
            }
            if (IsMicroseconds(i)) {
                line += std::format(" {} {:.1f}", ShortNames[i], value / 1000.0);
            } else if (IsBytes(i)) {
                line += std::format(" {} {}", ShortNames[i], value / 1024);
            } else {
                line += std::format(" {} {}", ShortNames[i], value);
            }
        }
        LOG_INFO(HW_GPU, "FrameDiag: {}", line);
    }
    return std::format("logged the last {} frames", recent.size());
}

double ThresholdMs() {
    static const double threshold = [] {
        const char* const env = std::getenv("EDEN_FRAME_DIAG");
        if (env == nullptr) {
            return -1.0;
        }
        const double value = std::atof(env);
        return value > 0.0 ? value : 20.0;
    }();
    return threshold;
}
} // Anonymous namespace

bool Enabled() {
    return ThresholdMs() > 0.0;
}

double SlowFrameMs() {
    return ThresholdMs();
}

namespace {
thread_local bool is_gpu_thread = false;
} // Anonymous namespace

void SetGpuThread() {
    is_gpu_thread = true;
}

bool IsGpuThread() {
    return is_gpu_thread;
}

bool GpuTimingPerPass() {
    static const bool per_pass = [] {
        const char* const env = std::getenv("EDEN_GPU_TIMING");
        return env != nullptr && std::string_view{env} == "passes";
    }();
    return per_pass;
}

void Add(Counter counter, u64 value) {
    if (Enabled()) {
        counters[static_cast<size_t>(counter)].fetch_add(value, std::memory_order_relaxed);
    }
}

void EndFrame() {
    if (!Enabled()) {
        return;
    }
    static auto last = std::chrono::steady_clock::now();
    static u64 frame = 0;
    const auto now = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(now - last).count();
    last = now;
    ++frame;
    std::array<u64, static_cast<size_t>(Counter::Count)> v{};
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = counters[i].exchange(0, std::memory_order_relaxed);
    }
    {
        static const u64 provider = Common::Watchdog::AddState("Recent frames", LogRecentFrames);
        (void)provider;
        RecentFrames& recent_frames{Recent()};
        std::scoped_lock lock{recent_frames.mutex};
        std::deque<FrameRecord>& recent{recent_frames.frames};
        recent.push_back(FrameRecord{frame, ms, v});
        if (recent.size() > 600) {
            recent.pop_front();
        }
    }
    {
        // Guest stalls (the whole guest suspended waiting for a GPU syncpoint) don't have to make
        // frames slow, but emulated time stands still during them: summarised every 600 frames.
        static u64 stalls = 0;
        static u64 stall_us = 0;
        static u64 frames = 0;
        stalls += v[static_cast<size_t>(Counter::GuestStalls)];
        stall_us += v[static_cast<size_t>(Counter::GuestStallUs)];
        if (++frames >= 600) {
            if (stalls > 0) {
                LOG_INFO(HW_GPU, "Guest stalls: {} in the last {} frames, {:.1f} ms in total",
                         stalls, frames, stall_us / 1000.0);
            }
            stalls = 0;
            stall_us = 0;
            frames = 0;
        }
    }
    {
        // Which threads are busy: one thread at 100% of a core can limit the frame rate while the
        // process as a whole looks idle. Once a second.
        static auto last_sample = now;
        if (now - last_sample >= std::chrono::seconds(1)) {
            last_sample = now;
            if (const std::string line = Common::ThreadCpu::Sample(); !line.empty()) {
                LOG_INFO(HW_GPU, "{}", line);
            }
        }
    }
    if (ms < ThresholdMs()) {
        return;
    }
    const auto c = [&v](Counter counter) { return v[static_cast<size_t>(counter)]; };
    LOG_INFO(HW_GPU,
             "SlowFrame {} {:.1f} ms | waiting: game {:.1f} ms, host GPU {:.1f} ms | pipelines "
             "{} ({:.1f} ms: translate {:.1f}, emit {:.1f}, object {:.1f}) compute {} ({:.1f} ms) | waited for builds {} ({:.1f} ms) skipped draws {} | images new {} uploads {} ({} KiB) astc {} bcn {} "
             "(read {} KiB, {:.1f} ms) | buffers {} KiB | create {:.1f} ms (lookup {:.1f}, alloc "
             "{:.1f}) refresh {:.1f} ms (staging {:.1f}, guest read {:.1f}; bcn upload {:.1f}: staging {:.1f} ms, {} new, zero fill {:.1f} ms; submit waited for reads {:.1f}; prefetch: {} read, {} still reading, {} never queued, average lead {:.0f} ms; reads of cached data {} KiB in {:.1f} ms) | bcn refresh {:.1f} ms (open {:.1f}), track {:.1f} ms | rescale up {} down {} | blits {} "
             "copies {} | render passes {} feedback {} | downloads: images {}, buffers {} KiB | "
             "depth snapshots {} | image copy {} KiB | unswizzle {:.1f} ms | sparse: scan {:.1f} "
             "bind {:.1f} upload {:.1f} ms, restore pages {:.1f} ms, reregister {:.1f} ms | "
             "guest stalls {} ({:.1f} ms) | skipped: uploads {} alias copies {} | gc: removed {} "
             "(downloaded {}) {:.1f} ms, vram {} MiB",
             frame, ms, c(Counter::GuestWaitUs) / 1000.0, c(Counter::GpuWaitUs) / 1000.0,
             c(Counter::GraphicsPipelines), c(Counter::GraphicsPipelineUs) / 1000.0,
             c(Counter::ShaderTranslateUs) / 1000.0, c(Counter::ShaderEmitUs) / 1000.0,
             c(Counter::PipelineObjectUs) / 1000.0,
             c(Counter::ComputePipelines), c(Counter::ComputePipelineUs) / 1000.0,
             c(Counter::PipelineBuildWaits), c(Counter::PipelineBuildWaitUs) / 1000.0,
             c(Counter::SkippedDraws), c(Counter::ImagesCreated), c(Counter::ImageUploads),
             c(Counter::ImageUploadBytes) / 1024, c(Counter::AstcDecodes), c(Counter::BcnUploads),
             c(Counter::BcnReadBytes) / 1024, c(Counter::BcnReadUs) / 1000.0,
             c(Counter::BufferUploadBytes) / 1024, c(Counter::JoinImagesUs) / 1000.0,
             c(Counter::BcnLookupUs) / 1000.0, c(Counter::ImageAllocUs) / 1000.0,
             c(Counter::RefreshUs) / 1000.0, c(Counter::UploadStagingUs) / 1000.0,
             c(Counter::UploadReadUs) / 1000.0, c(Counter::BcnUploadUs) / 1000.0,
             c(Counter::BcnStagingUs) / 1000.0, c(Counter::BcnStagingCreated),
             c(Counter::BcnZeroUs) / 1000.0,
             c(Counter::BcnFillWaitUs) / 1000.0,
             c(Counter::BcnPrefetchReady), c(Counter::BcnPrefetchPending),
             c(Counter::BcnPrefetchNever),
             (c(Counter::BcnPrefetchReady) + c(Counter::BcnPrefetchPending))
                 ? static_cast<double>(c(Counter::BcnPrefetchLeadMs)) /
                       static_cast<double>(c(Counter::BcnPrefetchReady) +
                                           c(Counter::BcnPrefetchPending))
                 : 0.0,
             c(Counter::BcnReadCachedBytes) / 1024, c(Counter::BcnReadCachedUs) / 1000.0, c(Counter::BcnRefreshUs) / 1000.0,
             c(Counter::BcnOpenUs) / 1000.0, c(Counter::TrackUs) / 1000.0,
             c(Counter::RescaleUps), c(Counter::RescaleDowns), c(Counter::Blits),
             c(Counter::ImageCopies), c(Counter::RenderPasses), c(Counter::FeedbackBarriers),
             c(Counter::ImageDownloads), c(Counter::BufferDownloadBytes) / 1024,
             c(Counter::AttachmentSnapshots), c(Counter::AliasCopyBytes) / 1024,
             c(Counter::UnswizzleUs) / 1000.0, c(Counter::SparseScanUs) / 1000.0,
             c(Counter::SparseBindUs) / 1000.0, c(Counter::SparseUploadUs) / 1000.0,
             c(Counter::RestorePagesUs) / 1000.0, c(Counter::ReregisterUs) / 1000.0,
             c(Counter::GuestStalls), c(Counter::GuestStallUs) / 1000.0,
             c(Counter::UploadsSkippedForAliases), c(Counter::AliasCopiesSkipped),
             c(Counter::GcDeletions), c(Counter::GcDownloads), c(Counter::GcUs) / 1000.0,
             c(Counter::VramMiB));
}

void RequestCapture(std::string_view reason) {
    static const bool enabled = std::getenv("EDEN_ORB_CAPTURE") != nullptr;
    if (!enabled) {
        return;
    }
    // RenderDoc's in-app API, when Eden runs under RenderDoc (it is loaded already).
    static RENDERDOC_API_1_6_0* const api = []() -> RENDERDOC_API_1_6_0* {
        pRENDERDOC_GetAPI get_api = nullptr;
#ifdef _WIN32
        if (HMODULE mod = GetModuleHandleA("renderdoc.dll")) {
            get_api = reinterpret_cast<pRENDERDOC_GetAPI>(
                reinterpret_cast<void*>(GetProcAddress(mod, "RENDERDOC_GetAPI")));
        }
#else
        if (void* mod = dlopen("librenderdoc.so", RTLD_NOW | RTLD_NOLOAD)) {
            get_api = reinterpret_cast<pRENDERDOC_GetAPI>(dlsym(mod, "RENDERDOC_GetAPI"));
        }
#endif
        RENDERDOC_API_1_6_0* result = nullptr;
        if (get_api == nullptr ||
            get_api(eRENDERDOC_API_Version_1_6_0, reinterpret_cast<void**>(&result)) != 1) {
            return nullptr;
        }
        return result;
    }();
    using Clock = std::chrono::steady_clock;
    static std::mutex capture_mutex;
    static Clock::time_point last{};
    std::scoped_lock lock{capture_mutex};
    const auto now = Clock::now();
    if (api == nullptr) {
        LOG_INFO(HW_GPU, "Capture wanted ({}), but Eden isn't running under RenderDoc", reason);
        return;
    }
    if (last != Clock::time_point{} && now - last < std::chrono::minutes(1)) {
        LOG_INFO(HW_GPU, "Capture wanted ({}), skipped: one was taken less than a minute ago",
                 reason);
        return;
    }
    last = now;
    api->TriggerCapture();
    LOG_INFO(HW_GPU, "RenderDoc capture of the next frame requested: {}", reason);
}

} // namespace VideoCore::FrameDiag
