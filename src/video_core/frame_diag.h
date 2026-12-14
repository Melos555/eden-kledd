// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <string_view>

#include <atomic>
#include <chrono>

#include "common/common_types.h"

/// Slow frame diagnostics (EDEN_FRAME_DIAG=<ms>, default 20): counts what the video core does in
/// each frame and logs one line for every frame that took longer than the threshold. The counts
/// of the last 600 frames are also kept and logged with every watchdog report (Ctrl+F12), to
/// look at frames around a rare glitch (use a high threshold, e.g. 1000, for only that).
namespace VideoCore::FrameDiag {

enum class Counter : u32 {
    GuestWaitUs,      ///< GPU thread idle, waiting for the game's command lists
    GpuWaitUs,        ///< CPU waiting for the host GPU to finish work
    GraphicsPipelines,
    GraphicsPipelineUs, ///< Time spent creating graphics pipelines on the calling thread
    ComputePipelines,
    ImagesCreated,
    ImageUploads,
    ImageUploadBytes,
    AstcDecodes,
    BcnUploads,
    BcnReadBytes,
    BcnReadUs,
    BufferUploadBytes,
    JoinImagesUs,     ///< Creating texture cache images (includes the two below)
    BcnLookupUs,      ///< Reading, unswizzling and hashing new ASTC textures to find cache entries
    ImageAllocUs,     ///< Creating the host images
    RefreshUs,        ///< Uploading image contents (ASTC and BCn)
    BcnUploadUs,      ///< Recording BCn uploads (staging copy)
    BcnFillWaitUs,    ///< Submits waiting for BCn reads still in flight
    BcnOpenUs,        ///< Opening BCn payload files
    BcnRefreshUs,     ///< Whole BCn image refreshes
    TrackUs,          ///< Tracking new images' guest pages
    StorageUsageAdded, ///< Render targets given storage usage when first bound as storage images
    RescaleUps,       ///< Images copied to their upscaled version (resolution scaling)
    RescaleDowns,     ///< Images copied back down to native resolution
    Blits,            ///< 2D engine blits and blit-based format conversions
    ImageCopies,      ///< Image-to-image copies and reinterpretations
    RenderPasses,     ///< Render passes ended (includes breaks for copies and barriers)
    FeedbackBarriers, ///< Draws that sample a bound render target (render pass break)
    ImageDownloads,   ///< Images read back from the host GPU to guest memory
    BufferDownloadBytes, ///< Buffer data read back from the host GPU to guest memory
    AttachmentSnapshots, ///< Copies of a depth-stencil attachment sampled by a draw writing it
    AliasCopyBytes,      ///< Data copied between overlapping images (aliases, joined images)
    UnswizzleUs,         ///< Unswizzling guest images on the CPU for uploads
    SnapshotReuses,      ///< Draws reusing the depth snapshot of their framebuffer pass
    StaleSnapshotReuses, ///< Of those, ones after depth was written (without a texture cache
                         ///< invalidation, so still what the guest GPU would sample)
    TfbPasses,           ///< Transform feedback passes started
    TfbBytes,            ///< Transform feedback byte counts reported to the game
    HugeDraws,           ///< Draws of 16M+ vertices
    TextureInvalidations, ///< Guest texture data cache invalidations and tiled cache barriers
    SparseScanUs,        ///< Finding which pages of sparse images are mapped
    SparseBindUs,        ///< Binding and unbinding sparse image tiles
    SparseUploadUs,      ///< Uploading the mapped pages of sparse images
    RestorePagesUs,      ///< Restoring released pages of images being refreshed
    ReregisterUs,        ///< Re-registering remapped sparse images
    WideClipTargets,     ///< Render targets that couldn't use the smaller same-layout image
    GuestStalls,         ///< Times the whole guest was suspended waiting for a GPU syncpoint
    GuestStallUs,        ///< Time the guest spent suspended so (emulated time stood still)
    BcnStagingUs,        ///< Getting staging buffers for BCn uploads (part of BcnUploadUs)
    BcnStagingCreated,   ///< Staging buffers newly created, for any upload (none free in the pool)
    UploadStagingUs,     ///< Getting staging buffers for whole-image uploads (RefreshContents)
    UploadReadUs,        ///< Reading guest data into them (UploadImageContents)
    BcnZeroUs,           ///< Zero-filling the levels a BCn upload has no data for
    BcnPrefetchReady,    ///< BCn uploads whose blobs the prefetch had read already
    BcnPrefetchPending,  ///< ...that the prefetch had queued but not read yet
    BcnPrefetchNever,    ///< ...that no game file read had queued
    BcnPrefetchLeadMs,   ///< Sum over the first two: milliseconds since they were queued
    BcnReadCachedBytes,  ///< BCn reads whose pages were all in the OS file cache (Linux)
    BcnReadCachedUs,     ///< ...and their time
    GcDeletions,         ///< Images the garbage collector removed
    GcDownloads,         ///< ...of which downloaded to guest memory first
    GcUs,                ///< Time in the garbage collector (downloads and their GPU waits included)
    VramMiB,             ///< Device memory in use, added once per frame (texture cache TickFrame)
    UploadsSkippedForAliases, ///< Image uploads skipped: alias copies overwrite every texel
    AliasCopiesSkipped,  ///< Alias copies skipped: a later one overwrites the whole image
    ComputePipelineUs,   ///< Time spent creating compute pipelines on the calling thread
    PipelineBuildWaits,  ///< Draws and dispatches recorded before their pipeline was built
    PipelineBuildWaitUs, ///< ...the time the Vulkan worker waited for the builds
    SkippedDraws,        ///< Draws skipped while their pipeline builds (async shaders)
    ShaderTranslateUs,   ///< ...of GraphicsPipelineUs: decoding and optimising guest shaders
    ShaderEmitUs,        ///< ...of GraphicsPipelineUs: SPIR-V emission and shader modules
    PipelineObjectUs,    ///< ...of GraphicsPipelineUs: the pipeline object (layouts, build queue)
    Count,
};

[[nodiscard]] bool Enabled();
/// Frames (and GPU submissions) at least this long are logged.
[[nodiscard]] double SlowFrameMs();
/// Marks the calling thread as the GPU thread: its waits for the host GPU are what slow a frame
/// (other threads wait for the GPU as part of their normal work).
void SetGpuThread();
[[nodiscard]] bool IsGpuThread();
/// Per submission GPU timing with each render pass (EDEN_GPU_TIMING=passes): costly, so only
/// when asked for; otherwise submissions are timed as a whole.
[[nodiscard]] bool GpuTimingPerPass();

/// EDEN_ORB_CAPTURE=1 while running under RenderDoc: asks RenderDoc to capture the next frame
/// (at most once a minute, a capture freezes the game for a while), for rare glitches that
/// follow an event Eden can see. Logged either way.
void RequestCapture(std::string_view reason);
void Add(Counter counter, u64 value = 1);
/// Called once per presented frame (on the GPU thread).
void EndFrame();

/// Adds the scope's duration in microseconds to a counter.
class ScopedTimer {
public:
    explicit ScopedTimer(Counter counter_)
        : counter{counter_}, start{Enabled() ? std::chrono::steady_clock::now()
                                             : std::chrono::steady_clock::time_point{}} {}
    ~ScopedTimer() {
        if (start != std::chrono::steady_clock::time_point{}) {
            Add(counter, static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(
                                              std::chrono::steady_clock::now() - start)
                                              .count()));
        }
    }

private:
    Counter counter;
    std::chrono::steady_clock::time_point start;
};

} // namespace VideoCore::FrameDiag
