// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <limits>
#include <numeric>
#include <optional>
#include <algorithm>
#include <format>
#include <bit>
#include <cstring>
#include <mutex>
#include <set>
#include <tuple>
#include "common/cityhash.h"
#include "common/container/unordered_map.h"
#include <boost/container/small_vector.hpp>

#include "common/alignment.h"
#include "common/settings.h"
#include "common/slot_vector.h"
#include "video_core/control/channel_state.h"
#include "video_core/dirty_flags.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/guest_memory.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/host1x/vic_diag.h"
#include "video_core/texture_cache/accelerated_swizzle.h"
#include "video_core/texture_cache/bcn_cache.h"
#include "video_core/texture_cache/level_set.h"
#include "video_core/frame_diag.h"
#include "video_core/texture_cache/image_view_base.h"
#include "video_core/texture_cache/samples_helper.h"
#include "video_core/texture_cache/texture_cache_base.h"
#include "video_core/texture_cache/util.h"
#include "video_core/textures/decoders.h"

namespace VideoCommon {

/// Texture view types the surface model's shaders handle as part of a larger image (the views of
/// single-layer images: a 2D array has one layer; a 3D view keeps the depth).
inline bool IsSurfaceViewType(ImageViewType type) {
    return type == ImageViewType::e2D || type == ImageViewType::e2DArray ||
           type == ImageViewType::e3D;
}


using Tegra::Texture::TICEntry;
using Tegra::Texture::TSCEntry;
using VideoCore::Surface::GetFormatType;
using VideoCore::Surface::PixelFormat;
using VideoCore::Surface::SurfaceType;
using namespace Common::Literals;

template <class P>
TextureCache<P>::TextureCache(Runtime& runtime_, Tegra::MaxwellDeviceMemoryManager& device_memory_)
    : runtime{runtime_}, device_memory{device_memory_} {
    // Configure null sampler
    TSCEntry sampler_descriptor{};
    sampler_descriptor.min_filter.Assign(Tegra::Texture::TextureFilter::Linear);
    sampler_descriptor.mag_filter.Assign(Tegra::Texture::TextureFilter::Linear);
    sampler_descriptor.mipmap_filter.Assign(Tegra::Texture::TextureMipmapFilter::Linear);
    sampler_descriptor.cubemap_anisotropy.Assign(1);

    // These values were chosen based on typical peak swizzle data sizes seen in some titles
    constexpr size_t SWIZZLE_DATA_BUFFER_INITIAL_CAPACITY = 8_MiB;
    constexpr size_t UNSWIZZLE_DATA_BUFFER_INITIAL_CAPACITY = 1_MiB;
    swizzle_data_buffer.resize_destructive(SWIZZLE_DATA_BUFFER_INITIAL_CAPACITY);
    unswizzle_data_buffer.resize_destructive(UNSWIZZLE_DATA_BUFFER_INITIAL_CAPACITY);

    // Make sure the first index is reserved for the null resources
    // This way the null resource becomes a compile time constant
    void(slot_images.insert(NullImageParams{}));
    void(slot_image_views.insert(runtime, NullImageViewParams{}));
    void(slot_samplers.insert(runtime, sampler_descriptor));

    if constexpr (HAS_DEVICE_MEMORY_INFO) {
        const s64 device_local_memory = static_cast<s64>(runtime.GetDeviceLocalMemory());
        const s64 min_spacing_expected = device_local_memory - 1_GiB;
        const s64 min_spacing_critical = device_local_memory - 512_MiB;
        const s64 mem_threshold = (std::min)(device_local_memory, TARGET_THRESHOLD);
        const s64 min_vacancy_expected = (6 * mem_threshold) / 10;
        const s64 min_vacancy_critical = (2 * mem_threshold) / 10;
        expected_memory = static_cast<u64>(
            (std::max)((std::min)(device_local_memory - min_vacancy_expected, min_spacing_expected),
                     DEFAULT_EXPECTED_MEMORY));
        critical_memory = static_cast<u64>(
            (std::max)((std::min)(device_local_memory - min_vacancy_critical, min_spacing_critical),
                     DEFAULT_CRITICAL_MEMORY));
        minimum_memory = static_cast<u64>((device_local_memory - mem_threshold) / 2);
    } else {
        expected_memory = DEFAULT_EXPECTED_MEMORY + 512_MiB;
        critical_memory = DEFAULT_CRITICAL_MEMORY + 1_GiB;
        minimum_memory = 0;
    }

    const bool gpu_unswizzle_enabled = Settings::values.gpu_unswizzle_enabled.GetValue();

    if (gpu_unswizzle_enabled) {
        switch (Settings::values.gpu_unswizzle_texture_size.GetValue()) {
            case Settings::GpuUnswizzleSize::VerySmall:    gpu_unswizzle_maxsize = 16_MiB; break;
            case Settings::GpuUnswizzleSize::Small:        gpu_unswizzle_maxsize = 32_MiB; break;
            case Settings::GpuUnswizzleSize::Normal:       gpu_unswizzle_maxsize = 128_MiB; break;
            case Settings::GpuUnswizzleSize::Large:        gpu_unswizzle_maxsize = 256_MiB; break;
            case Settings::GpuUnswizzleSize::VeryLarge:    gpu_unswizzle_maxsize = 512_MiB; break;
            default:                                       gpu_unswizzle_maxsize = 128_MiB; break;
        }

        switch (Settings::values.gpu_unswizzle_stream_size.GetValue()) {
            case Settings::GpuUnswizzle::VeryLow: swizzle_chunk_size = 4_MiB; break;
            case Settings::GpuUnswizzle::Low:     swizzle_chunk_size = 8_MiB; break;
            case Settings::GpuUnswizzle::Normal:  swizzle_chunk_size = 16_MiB; break;
            case Settings::GpuUnswizzle::Medium:  swizzle_chunk_size = 32_MiB; break;
            case Settings::GpuUnswizzle::High:    swizzle_chunk_size = 64_MiB; break;
            default:                              swizzle_chunk_size = 16_MiB;
        }

        switch (Settings::values.gpu_unswizzle_chunk_size.GetValue()) {
            case Settings::GpuUnswizzleChunk::VeryLow: swizzle_slices_per_batch = 32; break;
            case Settings::GpuUnswizzleChunk::Low:     swizzle_slices_per_batch = 64; break;
            case Settings::GpuUnswizzleChunk::Normal:  swizzle_slices_per_batch = 128; break;
            case Settings::GpuUnswizzleChunk::Medium:  swizzle_slices_per_batch = 256; break;
            case Settings::GpuUnswizzleChunk::High:    swizzle_slices_per_batch = 512; break;
            default:                                   swizzle_slices_per_batch = 128;
        }
    } else {
        gpu_unswizzle_maxsize = 0;
        swizzle_chunk_size = 0;
        swizzle_slices_per_batch = 0;
    }
}

template <class P>
void TextureCache<P>::RunGarbageCollector() {
    VideoCore::FrameDiag::ScopedTimer gc_timer{VideoCore::FrameDiag::Counter::GcUs};
    bool high_priority_mode = false;
    bool aggressive_mode = false;
    u64 ticks_to_destroy = 0;
    size_t num_iterations = 0;
    const auto Configure = [&](bool allow_aggressive) {
        high_priority_mode = total_used_memory >= expected_memory;
        aggressive_mode = allow_aggressive && total_used_memory >= critical_memory;
        // The ladder: only genuinely idle images (120 ticks) when healthy, younger
        // under pressure. The per-image protections hold until the critical level.
        ticks_to_destroy = aggressive_mode ? 10ULL : high_priority_mode ? 25ULL : 120ULL;
        num_iterations = aggressive_mode ? 40 : (high_priority_mode ? 20 : 10);
    };
    // Real device memory pressure, measured only when a large sparse image is up for collection.
    std::optional<bool> heap_pressure;
    const auto HeapPressure = [this, &heap_pressure] {
        if (!heap_pressure) {
            heap_pressure = runtime.GetDeviceMemoryUsage() + HEAP_PRESSURE_HEADROOM >=
                            runtime.GetDeviceLocalMemory();
        }
        return *heap_pressure;
    };
    const auto Cleanup = [this, &num_iterations, &high_priority_mode, &aggressive_mode,
                          &HeapPressure](ImageId image_id) {
        if (num_iterations == 0) {
            return true;
        }
        --num_iterations;
        auto& image = slot_images[image_id];
        // Images that are kept end this sweep when the budget is spent: the resumable sweep has
        // already moved past them, and continues with the next image on a later frame.
        if (True(image.flags & ImageFlagBits::IsDecoding) || image.eviction_pending) {
            return num_iterations == 0;
        }
        // Large sparse images take hundreds of milliseconds to rebuild when they aren't sparse
        // resident, and are often in use again moments later (a volume the game stops sampling
        // for a few frames). Keep them while the device has room, and under real pressure until
        // they go unused for a while. Large by their guest size, which is what rebuilding costs:
        // a sparse resident one accounts only its resident pages, but binding all of it to zeros
        // again takes the driver tens of milliseconds.
        if (True(image.flags & ImageFlagBits::Sparse) &&
            image.guest_size_bytes >= LARGE_IMAGE_BYTES &&
            (image.last_use_tick + LARGE_IMAGE_IDLE_FRAMES > frame_tick || !HeapPressure())) {
            return num_iterations == 0;
        }
        // Not when an alias drawn to later covers it whole: its data is the surface's newest, and
        // this image's is stale (dynamic resolution leaves an image per size behind).
        const bool superseded =
            std::ranges::any_of(image.aliased_images, [&](const AliasedImage& aliased) {
                const ImageBase& other = slot_images[aliased.id];
                return other.modification_tick > image.modification_tick &&
                       True(other.flags & ImageFlagBits::GpuModified) &&
                       AliasCopyCovers(image, aliased);
            });
        const bool must_download = IsDownloadable(image) &&
                                   False(image.flags & ImageFlagBits::BadOverlap) && !superseded;
        // Strong protections: costly images keep until critical, downloads until the
        // high-priority level. This is what keeps games like Hades 2 from thrashing.
        if ((!aggressive_mode && True(image.flags & ImageFlagBits::CostlyLoad)) ||
            (!high_priority_mode && must_download)) {
            return num_iterations == 0;
        }
        VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::GcDeletions);
        if (must_download && image.CanSplitDepthStencil()) {
            // Depth and stencil downloaded apart (and from the scaled image when rescaled):
            // the generic download overlaps them and, rescaled, can lose the stencil.
            VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::GcDownloads);
            DownloadDepthStencil(image);
        } else if (must_download) {
            VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::GcDownloads);
            constexpr bool async_eviction = requires { runtime.IsTickFree(u64{}); };
            auto map = runtime.DownloadStagingBuffer(image.unswizzled_size_bytes, async_eviction);
            const ImageInfo layout = image.DownloadLayout();
            auto copies = FullDownloadCopies(layout);
            image.DownloadMemory(map, copies);
            GcDownload download{
                .gpu_addr = image.gpu_addr,
                .layout = layout,
                .copies = std::move(copies),
                .data = map.mapped_span,
            };
            if constexpr (requires { runtime.IsTickFree(u64{}); }) {
                // Removed once the GPU is done with the download (FinishPendingEvictions), with
                // no wait now; until then the image stays registered, so reads of its memory
                // take the usual path.
                image.eviction_pending = true;
                pending_evictions.push_back(PendingEviction{
                    .id = image_id,
                    .serial = image.serial,
                    .tick = runtime.CurrentTick(),
                    .modification_tick = image.modification_tick,
                    .last_use_tick = image.last_use_tick,
                    .download = std::move(download),
                    .staging = std::move(map),
                });
                return num_iterations == 0;
            } else {
                // Written to guest memory after one wait for all of them (below).
                gc_downloads.push_back(std::move(download));
            }
        }
        if (True(image.flags & ImageFlagBits::Tracked)) {
            UntrackImage(image, image_id);
        }
        UnregisterImage(image_id);
        DeleteImage(image_id, image.scale_tick > frame_tick + 5);
        if (aggressive_mode && total_used_memory < critical_memory) {
            num_iterations >>= 2;
            aggressive_mode = false;
        } else if (high_priority_mode && total_used_memory < expected_memory) {
            num_iterations >>= 1;
            high_priority_mode = false;
        }
        return num_iterations == 0;
    };
    Configure(false);
    // The resumable sweep: each stale image is visited once and the sweep continues on
    // later frames. No storm, no re-scanning protected images, no budget bookkeeping.
    lru_cache.ForEachItemBelowResumable(frame_tick - ticks_to_destroy, Cleanup);
    if (total_used_memory >= critical_memory) {
        Configure(true);
        lru_cache.ForEachItemBelowResumable(frame_tick - ticks_to_destroy, Cleanup);
    }
    // One wait for every download of the sweep, then their data goes to guest memory in the
    // order they were taken (the deleted images live on until the GPU is done with them).
    if (!gc_downloads.empty()) {
        runtime.Finish();
        for (const GcDownload& download : gc_downloads) {
            SwizzleImage(*gpu_memory, download.gpu_addr, download.layout, download.copies,
                         download.data, swizzle_data_buffer);
        }
        gc_downloads.clear();
    }
}

template <class P>
void TextureCache<P>::FinishPendingEvictions() {
    if constexpr (requires { runtime.IsTickFree(u64{}); }) {
        std::erase_if(pending_evictions, [this](PendingEviction& pending) {
            if (!runtime.IsTickFree(pending.tick)) {
                return false;
            }
            const ImageId id = pending.id;
            const auto release = [&] {
                if (pending.staging) {
                    runtime.FreeDeferredStagingBuffer(*pending.staging);
                }
            };
            if (id.index >= image_serials.size() || image_serials[id.index] != pending.serial) {
                release();
                return true; // removed since
            }
            Image& image = slot_images[id];
            image.eviction_pending = false;
            // Used, written by the GPU or by the CPU since: kept (the collector may come back).
            if (image.last_use_tick != pending.last_use_tick ||
                image.modification_tick != pending.modification_tick ||
                True(image.flags & ImageFlagBits::CpuModified)) {
                release();
                return true;
            }
            const GcDownload& download = pending.download;
            SwizzleImage(*gpu_memory, download.gpu_addr, download.layout, download.copies,
                         download.data, swizzle_data_buffer);
            release();
            if (True(image.flags & ImageFlagBits::Tracked)) {
                UntrackImage(image, id);
            }
            UnregisterImage(id);
            DeleteImage(id, image.scale_tick > frame_tick + 5);
            return true;
        });
    }
}

template <class P>
void TextureCache<P>::NoteSampled(ImageViewId id) {
    if (!id) {
        return;
    }
    const ImageViewBase& view = slot_image_views[id];
    if (view.IsBuffer() || !view.image_id) {
        return;
    }
    ImageBase& image = slot_images[view.image_id];
    const s32 end =
        (std::min)(view.range.base.level + view.range.extent.levels, image.info.resources.levels);
    for (s32 level = view.range.base.level; level < end; ++level) {
        image.levels_read_since_write |= 1U << level;
    }
}

template <class P>
void TextureCache<P>::NoteFeedbackRead(ImageId id, u64 serial, u64 seq, u32 levels) {
    if (!id || id.index >= image_serials.size() || image_serials[id.index] != serial) {
        return; // deleted since the draw
    }
    ImageBase& image = slot_images[id];
    // Levels the guest wrote after the draw read them don't count.
    for (u32 level = 0; level < MAX_MIP_LEVELS; ++level) {
        if (((levels >> level) & 1) && seq >= image.level_write_seq[level]) {
            image.levels_read_since_write |= 1U << level;
        }
    }
}

template <class P>
void TextureCache<P>::TickFrame() {
    // GPU table model: reads in the new frame prepare again (LRU touch, frame-bound state).
    MarkAllTextureTables();
    table_diag.frames += table_diag.enabled;
    descriptor_tracker->NoteFrameEnd();
    // If we can obtain the memory info, use it instead of the estimate.
    if (runtime.CanReportMemoryUsage()) {
        total_used_memory = runtime.GetDeviceMemoryUsage();
    }
    FinishPendingEvictions();
    if (total_used_memory > minimum_memory) {
        RunGarbageCollector();
    }
    if (VideoCore::FrameDiag::Enabled()) {
        VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::VramMiB, total_used_memory >> 20);
    }
    sentenced_images.Tick();
    sentenced_framebuffers.Tick();
    sentenced_image_view.Tick();
    TickAsyncDecode();
    TickAsyncUnswizzle();
    if constexpr (requires { runtime.GetReadFeedback(); }) {
        if (auto* const feedback = runtime.GetReadFeedback()) {
            feedback->CoverPending();
            feedback->Collect([this](const auto& run, u64 seq) {
                NoteFeedbackRead(run.image, run.image_serial, seq, run.levels);
            });
            static auto last_log = std::chrono::steady_clock::now();
            if (const auto now = std::chrono::steady_clock::now();
                ReadFeedbackDiag() && now - last_log >= std::chrono::seconds(5)) {
                last_log = now;
                const auto stats = feedback->TakeStats();
                LOG_INFO(HW_GPU,
                         "Read feedback: {} draw stages ({} more shared them), {} array views "
                         "carried, {} read, {} without slots; settled textures so far: {} read, "
                         "{} never read | draws: {} feedback, {} plain, {} variant switches | "
                         "export candidates {}",
                         stats.stages, stats.shared, stats.runs, stats.runs_read,
                         stats.ring_full, settled_read, settled_unread, stats.draws_feedback,
                         stats.draws_plain, stats.switches, astc_export_candidates.size());
            }
        }
    }
    ExportStableAstc();

    runtime.TickFrame();
    ++frame_tick;

    if constexpr (IMPLEMENTS_ASYNC_DOWNLOADS) {
        for (auto& buffer : async_buffers_death_ring) {
            runtime.FreeDeferredStagingBuffer(buffer);
        }
        async_buffers_death_ring.clear();
    }
}

template <class P>
const typename P::ImageView& TextureCache<P>::GetImageView(ImageViewId id) const noexcept {
    return slot_image_views[id];
}

template <class P>
typename P::ImageView& TextureCache<P>::GetImageView(ImageViewId id) noexcept {
    return slot_image_views[id];
}

template <class P>
typename P::ImageView& TextureCache<P>::GetImageView(u32 index) noexcept {
    // Not compute!
    const auto image_view_id = VisitImageView(index, false);
    return slot_image_views[image_view_id];
}

template <class P>
void TextureCache<P>::MarkModification(ImageId id) noexcept {
    MarkModification(slot_images[id]);
}

template <class P>
void TextureCache<P>::ReplacePendingCompressed() {
    if constexpr (requires(Image& image) { image.KeepReadableWhileBound(); }) {
        for (const ImageId id : uncompress_pending) {
            Image& image = slot_images[id];
            if (image.KeepReadableWhileBound()) {
                NoteWriteRecorded(image, "uncompressed for reads while bound");
                InvalidateScale(image);
            }
        }
    }
    uncompress_pending.clear();
}

template <class P>
void TextureCache<P>::FillImageViews(std::span<ImageViewInOut> views, bool compute, bool blacklist) {
    if (!uncompress_pending.empty()) {
        ReplacePendingCompressed();
    }
    bool has_blacklisted = false;
    do {
        has_deleted_images = false;
        if (blacklist) {
            has_blacklisted = false;
        }
        ImageViewId previous{};
        for (ImageViewInOut& view : views) {
            if (view.copy_previous) {
                view.id = previous;
                continue;
            }
            view.id = VisitImageView(view.index, compute);
            if (!view.logical_ok || (compute && !view.storage)) {
                // A binding that can't read part of a larger image gets the texture's own.
                const ImageViewId logical_id = view.id;
                view.id = ExactImageView(view.id);
                if (view.id != logical_id && VideoCore::FrameDiag::Enabled()) {
                    // Which bindings fall back, each kind logged at its 1st, 10th, 100th... time.
                    const ImageViewBase& exact = slot_image_views[view.id];
                    static std::map<std::tuple<bool, u32, u32, u32, u32>, u64> fallbacks;
                    const std::tuple key{compute, static_cast<u32>(exact.format), exact.size.width,
                                         exact.size.height, u32{view.logical_reason}};
                    const u64 count = ++fallbacks[key];
                    if (fallbacks.size() < 256 && (count == 1 || count == 10 || count == 100 ||
                                                   count == 1000 || count == 10000)) {
                        LOG_INFO(HW_GPU,
                                 "Surface model fallback (x{}): {} binding (reason {:x}: textures 1 "
                                 "array, 2 not 2D, 4 MSAA, 8 stage; 0x80 image binding, 0x40 "
                                 "storage, 0x10 array, low bits type) reads format {} {}x{} "
                                 "through an image of its own",
                                 count, compute ? "compute" : "graphics", view.logical_reason,
                                 exact.format, exact.size.width, exact.size.height);
                    }
                }
            }
            if (view.storage && view.blacklist && view.id && view.id != NULL_IMAGE_VIEW_ID &&
                IsSurfaceModelEnabled()) {
                // Written by the shader (a 3D volume a compute pass fills): texture views decided
                // on smaller images of its surface are decided again (as for render targets).
                const ImageId written_id = slot_image_views[view.id].image_id;
                if (!slot_images[written_id].aliased_images.empty()) {
                    DropSurfaceOwnViews(written_id);
                    if (has_deleted_images) {
                        continue;
                    }
                }
            }
            if constexpr (requires(Image& image) { image.AddStorageUsage(); }) {
                if (view.storage && view.id && view.id != NULL_IMAGE_VIEW_ID) {
                    Image& image = slot_images[slot_image_views[view.id].image_id];
                    if (image.AddStorageUsage()) {
                        // Its contents are copied into the new host image by work recorded now:
                        // a readback must not run apart from it (CanDownloadApart).
                        NoteWriteRecorded(image, "storage usage upgrade");
                        // Its views were made on the replaced host image: drop them and resolve
                        // again (has_deleted_images).
                        static u64 added = 0;
                        if (++added <= 64) {
                            LOG_INFO(HW_GPU, "Storage usage added to a render target: {}x{} {}",
                                     image.info.size.width, image.info.size.height,
                                     image.info.format);
                        }
                        InvalidateScale(image);
                        view.id = {};
                        continue;
                    }
                }
            }
            previous = view.id;
            if (blacklist) {
                if (view.blacklist && view.id != NULL_IMAGE_VIEW_ID) {
                    const ImageViewBase& image_view = slot_image_views[view.id];
                    auto& image = slot_images[image_view.image_id];
                    has_blacklisted |= ScaleDown(image);
                    image.scale_rating = 0;
                }
            }
        }
    } while (has_deleted_images || (blacklist && has_blacklisted));
}

template <class P>
bool TextureCache<P>::DepthWrittenInPass() const noexcept {
    if constexpr (requires { runtime.RenderPassEnds(); }) {
        return depth_clear_unseen || depth_write_pass == runtime.RenderPassEnds();
    }
    return true;
}

template <class P>
bool TextureCache<P>::SamplesBoundAttachment(std::span<const ImageViewInOut> views) const {
    if (rt_active_mask == 0) {
        return false;
    }
    const u32 depth_bit = 1u << NUM_RT;
    for (const auto& view : views) {
        if (!view.id || view.id == NULL_IMAGE_VIEW_ID) {
            continue;
        }
        const ImageId image_id = slot_image_views[view.id].image_id;
        for (size_t i = 0; i < NUM_RT; ++i) {
            if ((rt_active_mask & (1u << i)) && image_id == rt_image_id[i]) {
                return true;
            }
        }
        if ((rt_active_mask & depth_bit) && image_id == rt_depth_image_id) {
            return true;
        }
    }
    return false;
}

template <class P>
bool TextureCache<P>::DeferTextureBarrier() {
    if constexpr (requires { runtime.RenderPassEnds(); }) {
        // Draws reading through the GPU texture table are seen through their headers
        // (TableReadsBoundAttachment).
        if (!Settings::values.barrier_feedback_loops.GetValue()) {
            return false;
        }
        texture_barrier_pass = runtime.RenderPassEnds();
        return true;
    }
    return false;
}

template <class P>
void TextureCache<P>::NoteDrawDepthStencilWrite(bool writes) noexcept {
    if constexpr (requires { runtime.RenderPassEnds(); }) {
        if (writes) {
            depth_write_pass = runtime.RenderPassEnds();
        }
    }
}

template <class P>
void TextureCache<P>::CheckFeedbackLoop(std::span<const ImageViewInOut> views) {
    CheckFeedbackLoopImpl(views);
    NoteColorTargetReads(views);
    if constexpr (requires { runtime.RenderPassEnds(); }) {
        // A deferred texture barrier of this render pass, before the first draw that samples
        // what the earlier ones may have written.
        if (texture_barrier_pass == runtime.RenderPassEnds() &&
            (SamplesBoundAttachment(views) || TableReadsBoundAttachment())) {
            runtime.BarrierFeedbackLoop();
            depth_clear_unseen = false;
        }
    }
}

template <class P>
void TextureCache<P>::NoteColorTargetReads(std::span<const ImageViewInOut> views) {
    if constexpr (requires(Image& image) { image.KeepReadableWhileBound(); }) {
        feedback_read_this_draw = false;
        feedback_read_slots = 0;
        const u32 color_mask = rt_active_mask & ((1u << NUM_RT) - 1);
        if (color_mask == 0) {
            return;
        }
        bool found = false;
        const auto note = [&](ImageViewId id) {
            if (!id || id == NULL_IMAGE_VIEW_ID) {
                return;
            }
            const ImageViewBase& read_view = slot_image_views[id];
            const ImageId image_id = read_view.image_id;
            for (size_t i = 0; i < NUM_RT; ++i) {
                if ((color_mask & (1u << i)) == 0 || rt_image_id[i] != image_id) {
                    continue;
                }
                // Only a view including a subresource being rendered can read it: a view of
                // other levels or layers only (mip chain generation) reads separate
                // subresources. A view including it may or may not read it (which texels a
                // shader reads isn't known), so it counts as a read.
                const ImageViewId target_id = render_targets.color_buffer_ids[i];
                if (target_id && target_id != NULL_IMAGE_VIEW_ID) {
                    const SubresourceRange& a = read_view.range;
                    const SubresourceRange& b = slot_image_views[target_id].range;
                    const bool levels = a.base.level < b.base.level + b.extent.levels &&
                                        b.base.level < a.base.level + a.extent.levels;
                    const bool layers = a.base.layer < b.base.layer + b.extent.layers &&
                                        b.base.layer < a.base.layer + a.extent.layers;
                    if (!levels || !layers) {
                        continue;
                    }
                }
                feedback_read_slots |= 1u << i;
                Image& image = slot_images[image_id];
                if constexpr (requires { image.HasFeedbackLoopUsage(); }) {
                    if (image.HasFeedbackLoopUsage()) {
                        // Rendered in the feedback loop layout until the targets change: later
                        // draws of the pass write what this one read (a new pass first).
                        feedback_rt_mask |= 1u << i;
                        feedback_read_this_draw = true;
                        continue;
                    }
                }
                if (!image.read_while_attached) {
                    image.read_while_attached = true;
                    uncompress_pending.push_back(image_id);
                    found = true;
                    // Later images of the surface (other sizes, recreations) start uncompressed.
                    const bool new_surface =
                        uncompressed_surfaces.insert(SurfaceKey(image.gpu_addr, image.info.format))
                            .second;
                    static u64 replaced = 0;
                    ++replaced;
                    if (new_surface && uncompressed_surfaces.size() <= 256) {
                        LOG_INFO(HW_GPU,
                                 "Render target sampled while bound: {}x{} {} ({} levels, {} "
                                 "layers) at {:#x} kept uncompressed ({} surfaces, {} images "
                                 "replaced so far)",
                                 image.info.size.width, image.info.size.height,
                                 image.info.format, image.info.resources.levels,
                                 image.info.resources.layers, image.gpu_addr,
                                 uncompressed_surfaces.size(), replaced);
                    } else if (!new_surface && (replaced & (replaced - 1)) == 0) {
                        LOG_INFO(HW_GPU,
                                 "Render target sampled while bound: image {}x{} {} of a known "
                                 "surface replaced ({} images replaced so far)",
                                 image.info.size.width, image.info.size.height,
                                 image.info.format, replaced);
                    }
                }
                return;
            }
        };
        for (const ImageViewInOut& view : views) {
            if (!view.storage) {
                note(view.id);
            }
        }
        for (const u32 index : table_reads) {
            note(channel_state->graphics_image_table.entries[index].table_view);
        }
        if (found) {
            // This draw still reads the image as it is: earlier draws' writes are made visible
            // (and decompressed for reading) by the barrier. The image is replaced before the
            // next draw resolves its textures (ReplacePendingCompressed), when no resolved view
            // of it is in use: with feedback loop usage (later passes sampling it render it in
            // the feedback loop layout), or storage usage without the extension.
            runtime.BarrierFeedbackLoop();
        }
    }
}

template <class P>
void TextureCache<P>::CheckFeedbackLoopImpl(std::span<const ImageViewInOut> views) {
    if (!Settings::values.barrier_feedback_loops.GetValue()) {
        return;
    }

    if (render_targets_serial == last_feedback_loop_serial &&
        texture_bindings_serial == last_feedback_texture_serial) {
        // Only when depth was written since the render pass began (ending it is the barrier):
        // draws that only read it need no barrier each.
        if (last_feedback_loop_result && DepthWrittenInPass()) {
            runtime.BarrierFeedbackLoop();
            depth_clear_unseen = false;
        }
        return;
    }

    if (rt_active_mask == 0) {
        last_feedback_loop_serial = render_targets_serial;
        last_feedback_texture_serial = texture_bindings_serial;
        last_feedback_loop_result = false;
        return;
    }
    const u32 depth_bit = 1u << NUM_RT;
    const bool depth_active = (rt_active_mask & depth_bit) != 0;

    const bool requires_barrier = [&] {
        for (const auto& view : views) {
            if (!view.id) {
                continue;
            }

            {
                bool is_continue = false;
                for (size_t i = 0; i < 8; ++i)
                    is_continue |= (rt_active_mask & (1u << i)) && view.id == render_targets.color_buffer_ids[i];
                if (is_continue)
                    continue;
            }

            if (depth_active && view.id == render_targets.depth_buffer_id)
                continue;

            const ImageId view_image_id = slot_image_views[view.id].image_id;
            {
                bool is_continue = false;
                for (size_t i = 0; i < 8; ++i)
                    is_continue |= (rt_active_mask & (1u << i)) && view_image_id == rt_image_id[i];
                if (is_continue)
                    continue;
            }
            if (depth_active && view_image_id == rt_depth_image_id) {
                return true;
            }
        }

        return false;
    }();

    last_feedback_loop_serial = render_targets_serial;
    last_feedback_texture_serial = texture_bindings_serial;
    last_feedback_loop_result = requires_barrier;
    if (requires_barrier && DepthWrittenInPass()) {
        runtime.BarrierFeedbackLoop();
        depth_clear_unseen = false;
    }
}

template <class P>
typename P::Sampler* TextureCache<P>::GetSampler(u32 index, bool compute) {
    return &slot_samplers[GetSamplerId(index, compute)];
}

template <class P>
SamplerId TextureCache<P>::GetSamplerId(u32 index, bool compute) {
    bool trusted = false;
    if (compute) {
        return ResolveSamplerId(index, true, trusted);
    }
    auto& table = channel_state->graphics_sampler_table;
    if (index > table.current_limit) {
        return ResolveSamplerId(index, false, trusted);
    }
    const bool flagged = table.NeedsAttention(index);
    const SamplerId model = table.entries[index].model_id;
    const SamplerId id = ResolveSamplerId(index, false, trusted);
    if (!flagged) {
        if (verify_model) {
            ++model_checks;
            if (id != model) {
                NoteModelMismatch(true, index, model.index, id.index);
            }
        }
    } else {
        if (trusted) {
            table.ClearAttention(index);
            table.entries[index].model_id = id;
        }
        // The slot map follows every resolution of a flagged entry: an untrusted one stays
        // flagged and is resolved again by the next draw that reads it.
        if constexpr (requires { runtime.gpu_table; }) {
            if (runtime.gpu_table) {
                const u32 base = runtime.TableSamplerBase(id, slot_samplers[id]);
                runtime.gpu_table->SetSamplerEntry(current_channel_id, index,
                                                   base == runtime.gpu_table->NO_SLOT ? 0 : base);
            }
        }
    }
    return id;
}

template <class P>
void TextureCache<P>::TableDepthReads(std::vector<std::pair<u32, ImageViewId>>& out) const {
    out.clear();
    const ImageId depth_image = ActiveDepthImage();
    if (!depth_image || depth_image.index >= image_states.size()) {
        return;
    }
    const ImageState& state = image_states[depth_image.index];
    if (state.num_referrers == 0 && !state.referrers_overflow) {
        // No texture header resolved to it (AddReferrer), so no read can be of it.
        return;
    }
    const auto& table = channel_state->graphics_image_table;
    for (const u32 index : table_reads) {
        const ImageViewId id = table.entries[index].table_view;
        if (!id || id == render_targets.depth_buffer_id ||
            slot_image_views[id].image_id != depth_image) {
            continue;
        }
        if (std::ranges::find(out, index, &std::pair<u32, ImageViewId>::first) == out.end()) {
            out.emplace_back(index, id);
        }
    }
}

template <class P>
void TextureCache<P>::TableImageReads(ImageId image_id,
                                      std::vector<std::pair<u32, ImageViewId>>& out) const {
    out.clear();
    if (!image_id || image_id.index >= image_states.size()) {
        return;
    }
    const ImageState& state = image_states[image_id.index];
    if (state.num_referrers == 0 && !state.referrers_overflow) {
        return; // no texture header resolved to it (AddReferrer)
    }
    const auto& table = channel_state->graphics_image_table;
    for (const u32 index : table_reads) {
        const ImageViewId id = table.entries[index].table_view;
        if (!id || slot_image_views[id].image_id != image_id) {
            continue;
        }
        if (std::ranges::find(out, index, &std::pair<u32, ImageViewId>::first) == out.end()) {
            out.emplace_back(index, id);
        }
    }
}

template <class P>
bool TextureCache<P>::TableReadsBoundAttachment() const {
    if (rt_active_mask == 0 || table_reads.empty()) {
        return false;
    }
    // The bound images any texture header resolved to (AddReferrer): only those can be read.
    boost::container::static_vector<ImageId, NUM_RT + 1> images;
    const auto add = [&](ImageId id) {
        if (id && id.index < image_states.size()) {
            const ImageState& state = image_states[id.index];
            if (state.num_referrers != 0 || state.referrers_overflow) {
                images.push_back(id);
            }
        }
    };
    for (size_t i = 0; i < NUM_RT; ++i) {
        if (rt_active_mask & (1u << i)) {
            add(rt_image_id[i]);
        }
    }
    if (rt_active_mask & (1u << NUM_RT)) {
        add(rt_depth_image_id);
    }
    if (images.empty()) {
        return false;
    }
    const auto& table = channel_state->graphics_image_table;
    for (const u32 index : table_reads) {
        const ImageViewId id = table.entries[index].table_view;
        if (id && id != NULL_IMAGE_VIEW_ID &&
            std::ranges::find(images, slot_image_views[id].image_id) != images.end()) {
            return true;
        }
    }
    return false;
}

template <class P>
std::optional<u32> TextureCache<P>::TablePublish() {
    if constexpr (requires { runtime.gpu_table; }) {
        const u32 null_texture = runtime.TableTextureEntry(
            NULL_IMAGE_VIEW_ID, slot_image_views[NULL_IMAGE_VIEW_ID],
            slot_image_views[NULL_IMAGE_VIEW_ID], false,
            [this](SamplerId sampler_id) -> Sampler& { return slot_samplers[sampler_id]; });
        const u32 null_base = runtime.TableSamplerBase(NULL_SAMPLER_ID,
                                                       slot_samplers[NULL_SAMPLER_ID]);
        const u32 null_sampler = null_base == runtime.gpu_table->NO_SLOT ? 0 : null_base;
        const u32 texture_limit = channel_state->graphics_image_table.current_limit;
        const u32 sampler_limit = channel_state->graphics_sampler_table.current_limit;
        const auto publish = [&] {
            return runtime.gpu_table->Publish(CurrentChannelId(), texture_limit, sampler_limit,
                                              null_texture, null_sampler, runtime.CurrentTick());
        };
        if (const auto version = publish()) {
            return version;
        }
        // The map buffer is full of versions the GPU may still read: wait for them.
        runtime.CollectTable(true);
        return publish();
    } else {
        return std::nullopt;
    }
}

template <class P>
void TextureCache<P>::NoteModelMismatch(bool sampler, u32 index, u32 model, u32 actual) {
    ++model_mismatches;
    static u32 logged = 0;
    if (logged++ < 50) {
        LOG_WARNING(HW_GPU, "GPU table model: {} header {} holds {} but resolves to {}",
                    sampler ? "sampler" : "texture", index, model, actual);
    }
}

template <class P>
SamplerId TextureCache<P>::ResolveSamplerId(u32 index, bool compute, bool& trusted) {
    auto& table = compute ? channel_state->compute_sampler_table : channel_state->graphics_sampler_table;
    if (index > table.current_limit) {
        LOG_DEBUG(HW_GPU, "Invalid sampler index={}", index);
        return NULL_SAMPLER_ID;
    }
    const bool diag = table_diag.enabled && !compute;
    const bool same_generation = diag && table.entries[index].generation == table.generation;
    auto const [entry, is_new] = table.Read(*gpu_memory, index);
    if (diag) {
        ++table_diag.tsc_reads;
        if (is_new && same_generation) {
            ++table_diag.tsc_content_changes;
            table_diag.draw_saw_change = true;
        }
        MarkTableDiagUse(table_diag.used_tsc, index);
    }
    if (is_new) {
        ++descriptor_entry_changes;
        entry.id = FindSampler(entry.descriptor, compute);
    }
    trusted = entry.header_epoch != 0;
    return entry.id;
}

template <class P>
const typename P::Sampler& TextureCache<P>::GetSampler(SamplerId id) const noexcept {
    return slot_samplers[id];
}

template <class P>
typename P::Sampler& TextureCache<P>::GetSampler(SamplerId id) noexcept {
    return slot_samplers[id];
}

template <class P>
void TextureCache<P>::DescriptorCacheInvalidated(bool sampler) {
    ++(sampler ? sampler_invalidations : header_invalidations);
    for (size_t c : active_channel_ids) {
        auto& channel_info = channel_storage[c];
        if (sampler) {
            channel_info.graphics_sampler_table.InvalidateHeaders();
            channel_info.compute_sampler_table.InvalidateHeaders();
        } else {
            channel_info.graphics_image_table.InvalidateHeaders();
            channel_info.compute_image_table.InvalidateHeaders();
        }
    }
}

template <class P>
typename TextureCache<P>::DescriptorTableStats TextureCache<P>::TakeDescriptorTableStats() {
    DescriptorTableStats stats{};
    for (size_t c : active_channel_ids) {
        auto& channel_info = channel_storage[c];
        auto& tic = channel_info.graphics_image_table;
        auto& tsc = channel_info.graphics_sampler_table;
        stats.tic_memory_reads += std::exchange(tic.memory_reads, 0);
        stats.tic_trusted_reads += std::exchange(tic.trusted_reads, 0);
        stats.tsc_memory_reads += std::exchange(tsc.memory_reads, 0);
        stats.tsc_trusted_reads += std::exchange(tsc.trusted_reads, 0);
        stats.remaps += std::exchange(tic.remaps, 0) + std::exchange(tsc.remaps, 0);
    }
    stats.page_writes = std::exchange(descriptor_tracker->page_writes, 0);
    stats.prepared_reads = std::exchange(prepared_reads, 0);
    stats.model_checks = std::exchange(model_checks, 0);
    stats.model_mismatches = std::exchange(model_mismatches, 0);
    stats.model_flagged = std::exchange(model_flagged, 0);
    stats.model_cleared = std::exchange(model_cleared, 0);
    stats.model_mapping_changes = std::exchange(model_mapping_changes, 0);
    for (size_t c : active_channel_ids) {
        auto& channel_info = channel_storage[c];
        stats.trusted_mismatches +=
            std::exchange(channel_info.graphics_image_table.trusted_mismatches, 0) +
            std::exchange(channel_info.graphics_sampler_table.trusted_mismatches, 0);
    }
    stats.unprepared_reads = std::exchange(unprepared_reads, 0);
    stats.header_invalidations = std::exchange(header_invalidations, 0);
    stats.sampler_invalidations = std::exchange(sampler_invalidations, 0);
    stats.tracked_pages = descriptor_tracker->tracked;
    return stats;
}

template <class P>
void TextureCache<P>::SynchronizeDescriptors(bool compute) {
    const std::pair<u64, u64> mapping{gpu_memory->MappingGeneration(),
                                      device_memory.MappingGeneration()};
    // GPU table model: a BCn fill failing makes its image's entries need the full path.
    if (const u64 failures = BcnFillFailures().load(std::memory_order_acquire);
        failures != seen_fill_failures) {
        seen_fill_failures = failures;
        MarkAllTextureTables();
    }
    // A header whose texture memory wasn't mapped resolves to no view, and to one once it is:
    // mapping changes make those entries need the full path. Entries with a view are flagged
    // through their image: a GPU remap of its memory marks it (UnmapGPUMemory ->
    // ImageNeedsCheck), an unmap deletes it (Invalidate).
    if (mapping != model_mapping) {
        model_mapping = mapping;
        for (const size_t c : active_channel_ids) {
            channel_storage[c].graphics_image_table.MarkUnresolvedAttention();
        }
        ++model_mapping_changes;
    }
    // Compute launches carry their cache invalidations in the launch descriptor (not decoded):
    // their tables are read on every use.
    const std::shared_ptr<DescriptorTableTracker> no_tracker;
    const auto& graphics_tracker = header_tracking ? descriptor_tracker : no_tracker;
    if (compute) {
        const bool linked_tsc = kepler_compute->launch_description.linked_tsc;
        const u32 tic_limit = kepler_compute->regs.tic.limit;
        const u32 tsc_limit = linked_tsc ? tic_limit : kepler_compute->regs.tsc.limit;
        bool bindings_changed = false;
        if (channel_state->compute_sampler_table.Synchronize(*gpu_memory, kepler_compute->regs.tsc.Address(), tsc_limit, mapping, no_tracker, false))
            bindings_changed = true;
        if (channel_state->compute_image_table.Synchronize(*gpu_memory, kepler_compute->regs.tic.Address(), tic_limit, mapping, no_tracker, false))
            bindings_changed = true;
        if (bindings_changed) {
            ++texture_bindings_serial;
        }
    } else {
        const bool linked_tsc = maxwell3d->regs.sampler_binding == Tegra::Engines::Maxwell3D::Regs::SamplerBinding::ViaHeaderBinding;
        const u32 tic_limit = maxwell3d->regs.tex_header.limit;
        const u32 tsc_limit = linked_tsc ? tic_limit : maxwell3d->regs.tex_sampler.limit;
        bool bindings_changed = false;
        if (channel_state->graphics_sampler_table.Synchronize(*gpu_memory, maxwell3d->regs.tex_sampler.Address(), tsc_limit, mapping, graphics_tracker, header_tracking))
            bindings_changed = true;
        if (channel_state->graphics_image_table.Synchronize(*gpu_memory, maxwell3d->regs.tex_header.Address(), tic_limit, mapping, graphics_tracker, header_tracking))
            bindings_changed = true;
        if (bindings_changed) {
            ++texture_bindings_serial;
        }
    }
}

template <class P>
bool TextureCache<P>::RescaleRenderTargets() {
    auto& flags = maxwell3d->dirty.flags;
    u32 scale_rating = 0;
    bool rescaled = false;
    std::array<ImageId, NUM_RT> tmp_color_images{};
    ImageId tmp_depth_image{};
    do {
        flags[Dirty::RenderTargets] = false;

        has_deleted_images = false;
        // Render target control is used on all render targets, so force look ups when this one is
        // up
        const bool force = flags[Dirty::RenderTargetControl];
        flags[Dirty::RenderTargetControl] = false;

        scale_rating = 0;
        bool any_rescaled = false;
        bool can_rescale = true;
        const auto check_rescale = [&](ImageViewId view_id, ImageId& id_save) {
            if (view_id != NULL_IMAGE_VIEW_ID && view_id != ImageViewId{}) {
                const auto& view = slot_image_views[view_id];
                const auto image_id = view.image_id;
                id_save = image_id;
                auto& image = slot_images[image_id];
                can_rescale &= ImageCanRescale(image);
                any_rescaled |= True(image.flags & ImageFlagBits::Rescaled) ||
                                GetFormatType(image.info.format) != SurfaceType::ColorTexture;
                scale_rating = std::max<u32>(scale_rating, image.scale_tick <= frame_tick
                                                               ? image.scale_rating + 1U
                                                               : image.scale_rating);
            } else {
                id_save = CORRUPT_ID;
            }
        };
        for (size_t index = 0; index < NUM_RT; ++index) {
            ImageViewId& color_buffer_id = render_targets.color_buffer_ids[index];
            if (flags[Dirty::ColorBuffer0 + index] || force) {
                flags[Dirty::ColorBuffer0 + index] = false;
                BindRenderTarget(&color_buffer_id, FindColorBuffer(index));
            }
            check_rescale(color_buffer_id, tmp_color_images[index]);
        }
        if (flags[Dirty::ZetaBuffer] || force) {
            flags[Dirty::ZetaBuffer] = false;
            BindRenderTarget(&render_targets.depth_buffer_id, FindDepthBuffer());
        }
        check_rescale(render_targets.depth_buffer_id, tmp_depth_image);

        if (can_rescale) {
            rescaled = any_rescaled || scale_rating >= 2;
            const auto scale_up = [this](ImageId image_id) {
                if (image_id != CORRUPT_ID) {
                    Image& image = slot_images[image_id];
                    ScaleUp(image);
                }
            };
            if (rescaled) {
                for (size_t index = 0; index < NUM_RT; ++index) {
                    scale_up(tmp_color_images[index]);
                }
                scale_up(tmp_depth_image);
                scale_rating = 2;
            }
        } else {
            rescaled = false;
            const auto scale_down = [this](ImageId image_id) {
                if (image_id != CORRUPT_ID) {
                    Image& image = slot_images[image_id];
                    ScaleDown(image);
                }
            };
            for (size_t index = 0; index < NUM_RT; ++index) {
                scale_down(tmp_color_images[index]);
            }
            scale_down(tmp_depth_image);
            scale_rating = 1;
        }
    } while (has_deleted_images);
    const auto set_rating = [this, scale_rating](ImageId image_id) {
        if (image_id != CORRUPT_ID) {
            Image& image = slot_images[image_id];
            image.scale_rating = scale_rating;
            if (image.scale_tick <= frame_tick) {
                image.scale_tick = frame_tick + 1;
            }
        }
    };
    for (size_t index = 0; index < NUM_RT; ++index) {
        set_rating(tmp_color_images[index]);
    }
    set_rating(tmp_depth_image);

    return rescaled;
}

template <class P>
void TextureCache<P>::UpdateRenderTargets(bool is_clear) {
    preparing_clear = is_clear; // only read while write_source is RenderTarget, i.e. in here
    using namespace VideoCommon::Dirty;
    auto& flags = maxwell3d->dirty.flags;
    if (!flags[Dirty::RenderTargets]) {
        for (size_t index = 0; index < NUM_RT; ++index) {
            ImageViewId& color_buffer_id = render_targets.color_buffer_ids[index];
            write_source = WriteSource::RenderTarget;
            PrepareImageView(color_buffer_id, true, is_clear && ClearOverwrites(color_buffer_id, index));
            write_source = WriteSource::Unknown;
        }
        const ImageViewId depth_buffer_id = render_targets.depth_buffer_id;
        write_source = WriteSource::RenderTarget;
        PrepareImageView(depth_buffer_id, true, is_clear && ClearOverwrites(depth_buffer_id, std::nullopt));
        write_source = WriteSource::Unknown;
        return;
    }

    const VideoCommon::RenderTargets previous_render_targets = render_targets;
    const bool rescaled = RescaleRenderTargets();
    if (is_rescaling != rescaled) {
        flags[Dirty::RescaleViewports] = true;
        flags[Dirty::RescaleScissors] = true;
        is_rescaling = rescaled;
    }

    for (size_t index = 0; index < NUM_RT; ++index) {
        ImageViewId& color_buffer_id = render_targets.color_buffer_ids[index];
        write_source = WriteSource::RenderTarget;
        PrepareImageView(color_buffer_id, true, is_clear && ClearOverwrites(color_buffer_id, index));
        write_source = WriteSource::Unknown;
    }
    const ImageViewId depth_buffer_id = render_targets.depth_buffer_id;

    write_source = WriteSource::RenderTarget;
    PrepareImageView(depth_buffer_id, true, is_clear && ClearOverwrites(depth_buffer_id, std::nullopt));
    write_source = WriteSource::Unknown;

    rt_active_mask = 0;
    rt_image_id = {};
    for (size_t i = 0; i < rt_image_id.size(); ++i) {
        if (ImageViewId const view = render_targets.color_buffer_ids[i]; view) {
            rt_active_mask |= 1u << i;
            rt_image_id[i] = slot_image_views[view].image_id;
        }
    }
    if (depth_buffer_id) {
        rt_active_mask |= (1u << NUM_RT);
        rt_depth_image_id = slot_image_views[depth_buffer_id].image_id;
    } else {
        rt_depth_image_id = ImageId{};
    }

    for (size_t index = 0; index < NUM_RT; ++index) {
        render_targets.draw_buffers[index] = static_cast<u8>(maxwell3d->regs.rt_control.Map(index));
    }
    u32 up_scale = 1;
    u32 down_shift = 0;
    if (is_rescaling) {
        up_scale = Settings::values.resolution_info.up_scale;
        down_shift = Settings::values.resolution_info.down_shift;
    }
    render_targets.size = Extent2D{
        (maxwell3d->regs.surface_clip.width * up_scale) >> down_shift,
        (maxwell3d->regs.surface_clip.height * up_scale) >> down_shift,
    };
    render_targets.is_rescaled = is_rescaling;

    if (render_targets != previous_render_targets) {
        ++render_targets_serial;
        feedback_rt_mask = 0;
        if (table_diag.enabled) {
            table_diag.alias_flush_rt_change += table_diag.pending_alias_rt_change.size();
            table_diag.pending_alias_rt_change.clear();
        }
    }

    flags[Dirty::DepthBiasGlobal] = true;
}

template <class P>
typename P::Framebuffer* TextureCache<P>::GetFramebuffer() {
    if (last_framebuffer_id && last_framebuffer_serial == render_targets_serial) {
        return &slot_framebuffers[last_framebuffer_id];
    }
    const FramebufferId framebuffer_id = GetFramebufferId(render_targets);
    last_framebuffer_id = framebuffer_id;
    last_framebuffer_serial = render_targets_serial;
    return &slot_framebuffers[framebuffer_id];
}

template <class P>
ImageViewId TextureCache<P>::VisitImageView(u32 index, bool compute) {
    bool trusted = false;
    if (compute) {
        return ResolveImageView(index, true, trusted);
    }
    auto& table = channel_state->graphics_image_table;
    if (index > table.current_limit) {
        return ResolveImageView(index, false, trusted);
    }
    const bool flagged = table.NeedsAttention(index);
    const ImageViewId model = table.entries[index].model_id;
    const ImageViewId id = ResolveImageView(index, false, trusted);
    if (!flagged) {
        if (verify_model) {
            ++model_checks;
            if (id != model) {
                NoteModelMismatch(false, index, model.index, id.index);
            }
        }
    } else {
        ++model_flagged;
        if (trusted) {
            table.ClearAttention(index);
            table.SetResolvedToNothing(index, id == NULL_IMAGE_VIEW_ID);
            table.entries[index].model_id = id;
            ++model_cleared;
        }
        // The slot map follows every resolution of a flagged entry (see GetSamplerId).
        if constexpr (requires { runtime.gpu_table; }) {
            if (runtime.gpu_table) {
                const u32 entry = runtime.TableTextureEntry(
                    id, slot_image_views[id], slot_image_views[NULL_IMAGE_VIEW_ID],
                    IsRescaling(slot_image_views[id]),
                    [this](SamplerId sampler_id) -> Sampler& { return slot_samplers[sampler_id]; });
                runtime.gpu_table->SetTextureEntry(current_channel_id, index, entry);
                table.entries[index].table_view = id;
                if (trusted) {
                    table.entries[index].table_slot =
                        runtime.gpu_table->EntrySlot(entry);
                }
            }
        }
    }
    return id;
}

template <class P>
ImageViewId TextureCache<P>::ResolveImageView(u32 index, bool compute, bool& trusted) {
    auto& table = compute ? channel_state->compute_image_table : channel_state->graphics_image_table;
    if (index > table.current_limit) {
        LOG_DEBUG(HW_GPU, "Invalid image view index={}", index);
        return NULL_IMAGE_VIEW_ID;
    }
    const bool diag = table_diag.enabled && !compute;
    const bool timing = diag && table_diag.timing;
    using DiagClock = std::chrono::steady_clock;
    const auto diag_ns = [](DiagClock::time_point& since) {
        const auto now = DiagClock::now();
        const u64 ns = static_cast<u64>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(now - since).count());
        since = now;
        return ns;
    };
    DiagClock::time_point diag_since = timing ? DiagClock::now() : DiagClock::time_point{};
    const bool same_generation = diag && table.entries[index].generation == table.generation;
    const ImageViewId previous_id = diag ? table.entries[index].id : ImageViewId{};
    auto const [entry, is_new] = table.Read(*gpu_memory, index);
    if (diag) {
        ++table_diag.tic_reads;
        if (is_new) {
            if (same_generation) {
                ++table_diag.tic_content_changes;
                table_diag.draw_saw_change = true;
            } else {
                ++table_diag.tic_generation_misses;
            }
        }
        MarkTableDiagUse(table_diag.used_tic, index);
    }
    if (timing) {
        ++table_diag.timed_elements;
        table_diag.tic_read_ns += diag_ns(diag_since);
    }
    if (use_image_states && !is_new && entry.image_slot < image_states.size()) {
        // Unchanged entry: nothing to do while no event touched its image since a read that
        // prepared it this frame (refresh, aliases, LRU, sampled levels all done then).
        const ImageState& state = image_states[entry.image_slot];
        if (!state.needs_check && state.prepared_frame == frame_tick &&
            (state.levels_sampled & entry.level_mask) == entry.level_mask &&
            (state.fill_failed == nullptr || !state.fill_failed->load(std::memory_order_acquire))) {
            ++prepared_reads;
            trusted = entry.header_epoch != 0;
            return entry.id;
        }
    }
    if (is_new) {
        ++descriptor_entry_changes;
        entry.image_slot = ~0U;
        entry.id = NULL_IMAGE_VIEW_ID;
        if (IsValidEntry(*gpu_memory, entry.descriptor)) {
            const auto it = channel_state->image_views.find(entry.descriptor);
            if (it != channel_state->image_views.end()) {
                entry.id = it->second;
            } else {
                entry.id = channel_state->image_views.emplace(entry.descriptor,
                                                              CreateImageView(entry.descriptor))
                               .first->second;
            }
        }
        if (diag && previous_id && entry.id != previous_id) {
            ++table_diag.view_changes;
        }
    }
    if (timing) {
        table_diag.view_lookup_ns += diag_ns(diag_since);
    }
    if (entry.id != NULL_IMAGE_VIEW_ID) {
        ++unprepared_reads;
        u32 level_mask = 0;
        if (const ImageViewBase& view = slot_image_views[entry.id]; !view.IsBuffer()) {
            Image& image = slot_images[view.image_id];
            const s32 end = (std::min)(view.range.base.level + view.range.extent.levels,
                                       image.info.resources.levels);
            for (s32 level = view.range.base.level; level < end; ++level) {
                level_mask |= 1U << level;
            }
            image.levels_sampled_since_write |= level_mask;
            if (diag) {
                table_diag.dirty_prepares += True(image.flags & ImageFlagBits::CpuModified);
                table_diag.alias_syncs += !image.aliased_images.empty();
            }
        }
        if (timing) {
            table_diag.mark_ns += diag_ns(diag_since);
        }
        const bool deleted_before = has_deleted_images;
        has_deleted_images = false;
        PrepareImageView(entry.id, false, false);
        if (timing) {
            table_diag.prepare_ns += diag_ns(diag_since);
        }
        // Prepared (refreshed, aliases synced, touched this frame): later reads of the entry
        // skip all this until an event touches the image (ImageNeedsCheck).
        if (!has_deleted_images) {
            const ImageViewBase& view = slot_image_views[entry.id];
            if (!view.IsBuffer()) {
                const Image& image = slot_images[view.image_id];
                if (False(image.flags & ImageFlagBits::CpuModified) && !image.bcn_replace) {
                    ImageState& state = image_states[view.image_id.index];
                    state.prepared_frame = frame_tick;
                    state.levels_sampled = image.levels_sampled_since_write;
                    state.needs_check = false;
                    state.fill_failed = image.bcn_fill_failed.get();
                    entry.image_slot = view.image_id.index;
                    entry.level_mask = level_mask;
                    trusted = entry.header_epoch != 0;
                    if (!compute) {
                        AddReferrer(state, index);
                    }
                }
            }
        }
        has_deleted_images |= deleted_before;
    } else {
        // No view: nothing to prepare.
        trusted = entry.header_epoch != 0;
    }
    return entry.id;
}

template <class P>
FramebufferId TextureCache<P>::GetFramebufferId(const RenderTargets& key) {
    const auto [pair, is_new] = framebuffers.try_emplace(key);
    FramebufferId& framebuffer_id = pair->second;
    if (!is_new) {
        return framebuffer_id;
    }
    std::array<ImageView*, NUM_RT> color_buffers;
    std::ranges::transform(key.color_buffer_ids, color_buffers.begin(), [this](ImageViewId id) {
        return id ? &slot_image_views[id] : nullptr;
    });
    ImageView* const depth_buffer = key.depth_buffer_id ? &slot_image_views[key.depth_buffer_id] : nullptr;
    runtime.FlushDeferredClear();
    framebuffer_id = slot_framebuffers.insert(runtime, color_buffers, depth_buffer, key);
    return framebuffer_id;
}

template <class P>
bool TextureCache<P>::AccelerateVic(const Tegra::Host1x::VicGpuJob& job,
                                    const std::function<bool(std::span<Image*>)>& render) {
    if (!channel_state || !gpu_memory) return false;
    std::vector<ImageId> targets;
    for (const auto& output : job.targets) {
        const PixelFormat format = output.components == 1 ? PixelFormat::R8_UNORM :
                                   output.components == 2 ? PixelFormat::R8G8_UNORM : PixelFormat::A8B8G8R8_UNORM;
        const auto eligible = [&](const Image& image) {
            const auto& i = image.info;
            const bool rgba = output.components == 4 &&
                (i.format == PixelFormat::A8B8G8R8_UNORM || i.format == PixelFormat::B8G8R8A8_UNORM ||
                 i.format == PixelFormat::A8B8G8R8_SRGB || i.format == PixelFormat::B8G8R8A8_SRGB);
            if (image.cpu_addr != output.address || i.size.width != output.width ||
                i.size.height != output.height || i.size.depth != 1 || i.num_samples != 1 ||
                i.resources.levels < 1 || i.resources.layers < 1 || (!rgba && i.format != format) ||
                True(image.flags & (ImageFlagBits::Sparse | ImageFlagBits::Remapped | ImageFlagBits::Converted)) ||
                image.guest_size_bytes < output.size) return false;
            if (job.block_linear ? (i.type != ImageType::e2D || i.block.height != job.block_height ||
                                    i.block.depth != 0 || i.tile_width_spacing != 0)
                                 : (i.type != ImageType::Linear || i.pitch != output.pitch)) return false;
            if (gpu_memory->GpuToCpuAddress(image.gpu_addr) != output.address ||
                gpu_memory->MaxContinuousRange(image.gpu_addr, image.guest_size_bytes) < image.guest_size_bytes) return false;
            return true;
        };
        // Written by a compute shader: storage usage, which color images get on demand
        // (Image::AddStorageUsage), as for a guest shader's storage binding.
        const auto renderable = [&](ImageId id) {
            Image& image = slot_images[id];
            if constexpr (requires { image.AddStorageUsage(); }) {
                if (image.AddStorageUsage()) {
                    NoteWriteRecorded(image, "storage usage upgrade");
                    InvalidateScale(image);
                }
            }
            if constexpr (requires { runtime.CanRenderVic(image); }) {
                return runtime.CanRenderVic(image);
            }
            return true;
        };
        ImageId target{};
        ForEachImageInRegion(output.address, output.size, [&](ImageId id, Image& image) {
            if (!eligible(image)) return false;
            target = id;
            return true;
        });
        if (target && !renderable(target)) return false;
        if (!target) {
            const auto mapping = gpu_memory->FindGpuMapping(output.address, output.size);
            if (!mapping) return false;
            ImageInfo info;
            info.format = format;
            info.type = job.block_linear ? ImageType::e2D : ImageType::Linear;
            info.resources = {.levels = 1, .layers = 1};
            info.size = {output.width, output.height, 1};
            if (job.block_linear) info.block = {0, job.block_height, 0};
            else info.pitch = output.pitch;
            target = FindOrInsertImage(info, *mapping);
            if (!eligible(slot_images[target]) || !renderable(target)) return false;
        }
        targets.push_back(target);
    }
    // Resolve every plane before marking anything written. A rejected second plane cannot
    // leave a first plane marked GPU-modified with uninitialized data.
    std::vector<Image*> images;
    for (size_t n = 0; n < targets.size(); ++n) {
        const auto& output = job.targets[n];
        const auto& target_image = slot_images[targets[n]];
        const bool whole_image = target_image.guest_size_bytes == output.size &&
                                 target_image.info.resources.levels == 1 &&
                                 target_image.info.resources.layers == 1;
        bool conflicting_writer = false;
        ForEachImageInRegion(output.address, output.size, [&](ImageId id, Image& image) {
            conflicting_writer |= (id != targets[n] || !whole_image) && True(image.flags & ImageFlagBits::GpuModified);
            return conflicting_writer;
        });
        if (conflicting_writer) DownloadMemory(output.address, output.size);
        ScaleDown(slot_images[targets[n]]);
        WriteMemory(output.address, output.size);
        PrepareImage(targets[n], true, whole_image);
        vic_output_ranges[output.address] = output.size;
        images.push_back(&slot_images[targets[n]]);
    }
    return render(images);
}

template <class P>
void TextureCache<P>::WriteMemory(DAddr cpu_addr, size_t size) {
    descriptor_tracker->NoteWrite(cpu_addr, size);
    // Walk the page views rather than the images: a sparse image's view knows which GPU range
    // the written CPU bytes back, so only that range needs a refresh.
    boost::container::small_vector<ImageMapId, 32> maps;
    ForEachCPUPage(cpu_addr, size, [this, &maps, cpu_addr, size](u64 page) {
        const auto it = page_table.find(page);
        if (it == page_table.end()) {
            return;
        }
        for (const ImageMapId map_id : it->second) {
            ImageMapView& map = slot_map_views[map_id];
            if (map.picked || !map.Overlaps(cpu_addr, size)) {
                continue;
            }
            map.picked = true;
            maps.push_back(map_id);
        }
    });
    boost::container::small_vector<ImageId, 16> whole;
    for (const ImageMapId map_id : maps) {
        ImageMapView& map = slot_map_views[map_id];
        map.picked = false;
        const ImageId image_id = map.image_id;
        Image& image = slot_images[image_id];
        if (False(image.flags & ImageFlagBits::Sparse) && !image.OverlapsTexels(cpu_addr, size)) {
            // Its pages, not its texels: the guest data of a GPU rendered image would replace
            // what the GPU wrote.
            continue;
        }
        // Only the levels written lose their reads: the others still hold what was read.
        const DAddr touched_begin = (std::max<DAddr>)(cpu_addr, map.cpu_addr);
        const DAddr touched_end = (std::min<DAddr>)(cpu_addr + size, map.cpu_addr + map.size);
        const u64 touched_offset = map.gpu_addr + (touched_begin - map.cpu_addr) - image.gpu_addr;
        const u32 written =
            image.LevelsOverlapping(touched_offset, touched_offset + (touched_end - touched_begin));
        image.levels_sampled_since_write &= ~written;
        image.levels_read_since_write &= ~written;
        ImageNeedsCheck(image);
        image.last_write_seq = ++access_seq;
        for (u32 level = 0; level < MAX_MIP_LEVELS; ++level) {
            if ((written >> level) & 1) {
                image.level_write_seq[level] = image.last_write_seq;
            }
        }
        last_write_seq = image.last_write_seq;
        if ((True(image.flags & ImageFlagBits::Sparse) || IsPartialAstcRefreshable(image) ||
             True(image.flags & ImageFlagBits::BcnCached)) &&
            True(image.flags & ImageFlagBits::Registered) &&
            (False(image.flags & ImageFlagBits::CpuModified) || image.partial_refresh)) {
            // Only the tracked pages are released: an unsparse image tracks up to its texels' end.
            const DAddr map_end =
                True(image.flags & ImageFlagBits::Sparse)
                    ? map.cpu_addr + map.size
                    : (std::min<DAddr>)(map.cpu_addr + map.size,
                                        image.cpu_addr + image.texels_extent_bytes);
            const DAddr written_begin = (std::max<DAddr>)(cpu_addr, map.cpu_addr);
            const DAddr written_end = (std::min<DAddr>)(cpu_addr + size, map_end);
            if (False(image.flags & ImageFlagBits::CpuModified)) {
                NoteCpuDirty(image);
                // Stays tracked, so later writes before the refresh are recorded too.
                image.flags |= ImageFlagBits::CpuModified;
                image.partial_refresh = true;
                image.partial_ranges.clear();
            }
            // The whole written pages are recorded and stop being tracked for this image: the
            // guest streams textures with many small writes, and each tracked write takes the
            // slow path. One per page is enough to know what to refresh.
            const DAddr page_begin = (std::max<DAddr>)(
                Common::AlignDown(written_begin, Core::DEVICE_PAGESIZE), map.cpu_addr);
            const DAddr page_end = (std::min<DAddr>)(
                Common::AlignUp(written_end, Core::DEVICE_PAGESIZE), map_end);
            const u64 page_offset = map.gpu_addr + (page_begin - map.cpu_addr) - image.gpu_addr;
            AddPartialRange(image, image_id, page_offset, page_offset + (page_end - page_begin));
            if (True(image.flags & ImageFlagBits::Tracked)) {
                ReleaseWrittenPages(image, written_begin, written_end);
            }
            continue;
        }
        if (std::ranges::find(whole, image_id) != whole.end()) {
            continue;
        }
        whole.push_back(image_id);
        VideoCore::VicDiag::ImageEvent("write invalidation", image, cpu_addr, size);
        image.partial_refresh = false;
        image.partial_ranges.clear();
        if (True(image.flags & ImageFlagBits::CpuModified)) {
            continue;
        }
        NoteCpuDirty(image);
        image.flags |= ImageFlagBits::CpuModified;
        if (True(image.flags & ImageFlagBits::Tracked)) {
            UntrackImage(image, image_id);
        }
    }
}

template <class P>
void TextureCache<P>::AddPartialRange(Image& image, ImageId image_id, u64 begin, u64 end) {
    if (begin >= end) {
        return;
    }
    auto& ranges = image.partial_ranges;
    if (!ranges.empty() && begin <= ranges.back().second && end >= ranges.back().first) {
        // Streamed writes and unmapped pages mostly come in order: grow the last range.
        ranges.back().first = (std::min)(ranges.back().first, begin);
        ranges.back().second = (std::max)(ranges.back().second, end);
    } else {
        ranges.emplace_back(begin, end);
    }
    if (image.partial_ranges.size() > MAX_PARTIAL_RANGES) {
        // Too scattered to be worth it: refresh the whole image.
        image.partial_refresh = false;
        image.partial_ranges.clear();
        if (True(image.flags & ImageFlagBits::Tracked)) {
            UntrackImage(image, image_id);
        }
    }
}

template <class P>
template <typename BufferHandle>
void TextureCache<P>::UpdateImagesFromBuffer(DAddr cpu_addr, size_t size, BufferHandle buffer,
                                             u64 buffer_offset) {
    if constexpr (requires(Image& image) { image.UploadSwizzledFromBuffer(buffer, buffer_offset); }) {
        // The guest can write a render target through a storage buffer bound over its memory
        // (e.g. a compute clear). Only images the binding matches exactly are replaced, a larger
        // binding may hold unrelated live images in the parts the shader does not write.
        static constexpr size_t MAX_BINDING_PADDING = 64 * 1024;
        ForEachImageInRegion(cpu_addr, size, [&](ImageId image_id, Image& image) {
            if (image.cpu_addr != cpu_addr || size < image.guest_size_bytes ||
                size - image.guest_size_bytes > MAX_BINDING_PADDING ||
                True(image.flags & ImageFlagBits::Remapped) ||
                True(image.flags & ImageFlagBits::Sparse)) {
                return;
            }
            if (!image.UploadSwizzledFromBuffer(buffer, buffer_offset)) {
                return;
            }
            if (True(image.flags & ImageFlagBits::CpuModified)) {
                MarkCpuClean(image, image_id);
            }
            write_source = WriteSource::BufferCopy;
            MarkModification(image);
            write_source = WriteSource::Unknown;
        });
    }
}

template <class P>
bool TextureCache<P>::IsDownloadable(const ImageBase& image) const noexcept {
    if (!image.IsSafeGpuCopy()) {
        return false;
    }
    if (image.info.num_samples == 1) {
        return true;
    }
    if constexpr (P::HAS_MSAA_DOWNLOADS) {
        return runtime.CanDownloadMsaa(image.info);
    } else {
        return false;
    }
}

template <class P>
void TextureCache<P>::DownloadMemory(DAddr cpu_addr, size_t size) {
    boost::container::small_vector<ImageId, 16> images;
    ForEachImageInRegion(cpu_addr, size, [this, &images, cpu_addr, size](ImageId image_id, ImageBase& image) {
        if (!IsDownloadable(image)) {
            return;
        }
        VideoCore::VicDiag::ImageEvent("download", image, cpu_addr, size);
        image.flags &= ~ImageFlagBits::GpuModified;
        images.push_back(image_id);
    });
    if (images.empty()) {
        return;
    }
    // The last written last: guest memory gets its layout. An image synced from an alias has the
    // alias's tick (same texels, but another size has another layout): before the writer.
    std::ranges::sort(images, [this](ImageId lhs, ImageId rhs) {
        const ImageBase& a = slot_images[lhs];
        const ImageBase& b = slot_images[rhs];
        if (a.modification_tick != b.modification_tick) {
            return a.modification_tick < b.modification_tick;
        }
        return a.alias_synced && !b.alias_synced;
    });
    VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::ImageDownloads, images.size());
    if (VideoCore::FrameDiag::Enabled()) {
        // Each download makes the CPU wait for the GPU to finish everything recorded before it.
        for (const ImageId image_id : images) {
            const Image& image = slot_images[image_id];
            LOG_INFO(HW_GPU,
                     "Image download for a read of 0x{:x}+0x{:x}: {} {}x{}x{} levels {} layers {} "
                     "at gpu 0x{:x} (0x{:x} bytes), flags 0x{:x}, {} views, last GPU write tick {}",
                     cpu_addr, size, image.info.format, image.info.size.width,
                     image.info.size.height, image.info.size.depth, image.info.resources.levels,
                     image.info.resources.layers, image.gpu_addr, image.guest_size_bytes,
                     static_cast<u32>(image.flags), image.image_view_ids.size(),
                     image.modification_tick);
        }
    }
    for (const ImageId image_id : images) {
        Image& image = slot_images[image_id];
        if (image.CanSplitDepthStencil()) {
            DownloadDepthStencil(image);
            continue;
        }
        auto map = runtime.DownloadStagingBuffer(image.unswizzled_size_bytes);
        const auto copies = FullDownloadCopies(image.DownloadLayout());
        const auto readback_start = std::chrono::steady_clock::now();
        bool done = false;
        if constexpr (requires { runtime.DownloadApart(image, map, copies); }) {
            // Its writes are all submitted already: copy it in a submission of its own and wait
            // for that, instead of submitting (and waiting for) everything recorded since, which
            // can include uploads whose data is still being read from disk.
            done = CanDownloadApart(image_id, image) && runtime.DownloadApart(image, map, copies);
        }
        if (!done) {
            image.DownloadMemory(map, copies);
            runtime.Finish();
        }
        if (VideoCore::FrameDiag::Enabled()) {
            u64 current_submission = 0;
            if constexpr (requires { runtime.CurrentSubmission(); }) {
                current_submission = runtime.CurrentSubmission();
            }
            LOG_INFO(HW_GPU,
                     "Image readback at gpu 0x{:x}: {}, {:.1f} ms (last write recorded in "
                     "submission {}, {} now; last writer: {})",
                     image.gpu_addr, done ? "in a submission of its own" : "with the pending work",
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                               readback_start)
                         .count(),
                     image.write_submission, current_submission, image.last_writer);
        }
        SwizzleImage(*gpu_memory, image.gpu_addr, image.DownloadLayout(), copies, map.mapped_span,
                     swizzle_data_buffer);
    }
}

template <class P>
bool TextureCache<P>::CanDownloadApart(ImageId image_id, const Image& image) const {
    if constexpr (requires { runtime.CurrentSubmission(); }) {
        static const bool disabled = [] {
            const char* const env = std::getenv("EDEN_READBACK_APART");
            return env != nullptr && std::string_view{env} == "0";
        }();
        if (disabled || image.write_submission >= runtime.CurrentSubmission()) {
            return false;
        }
        if (True(image.flags & ImageFlagBits::Rescaled) || True(image.flags & ImageFlagBits::Sparse) ||
            image.info.num_samples != 1 || image.CanSplitDepthStencil()) {
            return false;
        }
        const auto is_this = [&](ImageViewId view_id) {
            return view_id && slot_image_views[view_id].image_id == image_id;
        };
        return std::ranges::none_of(render_targets.color_buffer_ids, is_this) &&
               !is_this(render_targets.depth_buffer_id);
    } else {
        return false;
    }
}

namespace Detail {
/// Returns the depth of a downloaded texel as 24-bit unorm. D32_SFLOAT depth (hosts without
/// D24S8) is converted from float; D24 depth already sits in the low 24 bits.
inline u32 DownloadedDepthToD24(u32 word, bool depth_float) {
    if (!depth_float) {
        return word & 0x00FFFFFFu;
    }
    float depth;
    std::memcpy(&depth, &word, sizeof(depth));
    if (!(depth > 0.0f)) {
        return 0; // also catches NaN
    }
    if (depth >= 1.0f) {
        return 0x00FFFFFFu;
    }
    return static_cast<u32>(static_cast<double>(depth) * 16777215.0 + 0.5);
}
/// Packs 24-bit depth and 8-bit stencil into the guest's 32-bit D24S8 layout
inline u32 PackD24S8(u32 d24, u32 s8, bool stencil_low) {
    return stencil_low ? ((d24 << 8) | s8) : (d24 | (s8 << 24));
}
/// Scaled coordinate of the texel under the centre of a guest texel: floor((guest + 0.5) * scale)
inline u32 ScaledTexelCenter(u32 guest, u32 up_scale, u32 down_shift) {
    return (((guest * 2 + 1) * up_scale) >> down_shift) / 2;
}
} // namespace Detail

template <class P>
void TextureCache<P>::DownloadDepthStencil(Image& image) {
    // Depth (4 bytes per texel) and stencil (1 byte per texel) go to separate regions of the
    // staging buffer, then the guest's packed 32-bit layout is rebuilt on the CPU.
    if constexpr (requires { image.copy_from_scaled; }) {
        const auto& resolution = Settings::values.resolution_info;
        if (True(image.flags & ImageFlagBits::Rescaled) && resolution.active) {
            DownloadScaledDepthStencil(image);
            return;
        }
    }
    const size_t depth_bytes = image.unswizzled_size_bytes;
    const size_t split = Common::AlignUp(depth_bytes, 256);
    auto map = runtime.DownloadStagingBuffer(split + depth_bytes / 4 + 256);
    const auto copies = FullDownloadCopies(image.DownloadLayout());
    image.stencil_split_offset = split;
    image.DownloadMemory(map, copies);
    image.stencil_split_offset = 0;
    runtime.Finish();

    u8* const base = map.mapped_span.data();
    const bool stencil_low = image.info.format == PixelFormat::S8_UINT_D24_UNORM;
    const bool depth_float = image.IsDepthFloat();
    for (const auto& copy : copies) {
        const u32 width = copy.image_extent.width;
        const u32 height = copy.image_extent.height;
        const u32 depth = copy.image_extent.depth;
        const u32 row = copy.buffer_row_length != 0 ? copy.buffer_row_length : width;
        const u32 rows = copy.buffer_image_height != 0 ? copy.buffer_image_height : height;
        const u32 layers = static_cast<u32>(copy.image_subresource.num_layers);
        for (u32 layer = 0; layer < layers * depth; ++layer) {
            for (u32 y = 0; y < height; ++y) {
                for (u32 x = 0; x < width; ++x) {
                    const size_t texel = (static_cast<size_t>(layer) * rows + y) * row + x;
                    u8* const word_ptr = base + copy.buffer_offset + texel * 4;
                    u32 word;
                    std::memcpy(&word, word_ptr, sizeof(word));
                    const u32 d24 = Detail::DownloadedDepthToD24(word, depth_float);
                    const u32 s8 = base[split + copy.buffer_offset / 4 + texel];
                    word = Detail::PackD24S8(d24, s8, stencil_low);
                    std::memcpy(word_ptr, &word, sizeof(word));
                }
            }
        }
    }
    SwizzleImage(*gpu_memory, image.gpu_addr, image.DownloadLayout(), copies,
                 map.mapped_span.subspan(0, depth_bytes), swizzle_data_buffer);
}

template <class P>
void TextureCache<P>::DownloadScaledDepthStencil(Image& image) {
    // A rescaled image: copied straight from the scaled image (scaling it down first goes through
    // a helper blit on GPUs that can't blit depth-stencil, e.g. AMD, and that blit can drop the
    // stencil), then each guest texel takes the scaled texel under its center, as the copy
    // engine's depth-stencil readback does.
    if constexpr (requires { image.copy_from_scaled; }) {
        const auto& resolution = Settings::values.resolution_info;
        const bool is_2d = image.info.type == ImageType::e2D;
        const auto copies = FullDownloadCopies(image.DownloadLayout());
        std::vector<BufferImageCopy> scaled_copies(copies.begin(), copies.end());
        size_t scaled_bytes = 0;
        for (BufferImageCopy& copy : scaled_copies) {
            const u32 width = resolution.ScaleUp(copy.image_extent.width);
            const u32 height =
                is_2d ? resolution.ScaleUp(copy.image_extent.height) : copy.image_extent.height;
            const u32 layers = static_cast<u32>(copy.image_subresource.num_layers);
            copy.buffer_offset = scaled_bytes;
            copy.buffer_row_length = 0;
            copy.buffer_image_height = 0;
            copy.image_offset.x = static_cast<s32>(resolution.ScaleUp(
                static_cast<u32>(copy.image_offset.x)));
            if (is_2d) {
                copy.image_offset.y = static_cast<s32>(resolution.ScaleUp(
                    static_cast<u32>(copy.image_offset.y)));
            }
            copy.image_extent.width = width;
            copy.image_extent.height = height;
            scaled_bytes += size_t{width} * height * copy.image_extent.depth * layers * 4;
            copy.buffer_size = size_t{width} * height * copy.image_extent.depth * layers * 4;
        }
        const size_t split = Common::AlignUp(scaled_bytes, 256);
        auto map = runtime.DownloadStagingBuffer(split + scaled_bytes / 4 + 256);
        image.stencil_split_offset = split;
        image.copy_from_scaled = true;
        image.DownloadMemory(map, scaled_copies);
        image.copy_from_scaled = false;
        image.stencil_split_offset = 0;
        runtime.Finish();

        const u8* const base = map.mapped_span.data();
        std::vector<u8> guest(image.unswizzled_size_bytes);
        const bool stencil_low = image.info.format == PixelFormat::S8_UINT_D24_UNORM;
        const bool depth_float = image.IsDepthFloat();
        for (size_t i = 0; i < copies.size(); ++i) {
            const BufferImageCopy& copy = copies[i];
            const BufferImageCopy& scaled = scaled_copies[i];
            const u32 width = copy.image_extent.width;
            const u32 height = copy.image_extent.height;
            const u32 row = copy.buffer_row_length != 0 ? copy.buffer_row_length : width;
            const u32 rows = copy.buffer_image_height != 0 ? copy.buffer_image_height : height;
            const u32 slices = static_cast<u32>(copy.image_subresource.num_layers) *
                               copy.image_extent.depth;
            const u32 scaled_width = scaled.image_extent.width;
            const u32 scaled_height = scaled.image_extent.height;
            for (u32 slice = 0; slice < slices; ++slice) {
                for (u32 y = 0; y < height; ++y) {
                    const u32 sy = is_2d ? (std::min)(Detail::ScaledTexelCenter(
                                                          y, resolution.up_scale,
                                                          resolution.down_shift),
                                                      scaled_height - 1)
                                         : y;
                    for (u32 x = 0; x < width; ++x) {
                        const u32 sx = (std::min)(
                            Detail::ScaledTexelCenter(x, resolution.up_scale,
                                                      resolution.down_shift),
                            scaled_width - 1);
                        const size_t scaled_texel =
                            (size_t{slice} * scaled_height + sy) * scaled_width + sx;
                        u32 word;
                        std::memcpy(&word, base + scaled.buffer_offset + scaled_texel * 4,
                                    sizeof(word));
                        const u32 d24 = Detail::DownloadedDepthToD24(word, depth_float);
                        const u32 s8 = base[split + scaled.buffer_offset / 4 + scaled_texel];
                        word = Detail::PackD24S8(d24, s8, stencil_low);
                        const size_t texel = (size_t{slice} * rows + y) * row + x;
                        std::memcpy(guest.data() + copy.buffer_offset + texel * 4, &word,
                                    sizeof(word));
                    }
                }
            }
        }
        SwizzleImage(*gpu_memory, image.gpu_addr, image.DownloadLayout(), copies, guest,
                     swizzle_data_buffer);
    }
}

template <class P>
std::optional<VideoCore::RasterizerDownloadArea> TextureCache<P>::GetFlushArea(DAddr cpu_addr,
                                                                               u64 size) {
    std::optional<VideoCore::RasterizerDownloadArea> area{};
    ForEachImageInRegion(cpu_addr, size, [&](ImageId, ImageBase& image) {
        if (False(image.flags & ImageFlagBits::GpuModified)) {
            return;
        }
        if (!area) {
            area.emplace();
            area->start_address = cpu_addr;
            area->end_address = cpu_addr + size;
            area->preemtive = true;
        }
        area->start_address = (std::min)(area->start_address, image.cpu_addr);
        area->end_address = (std::max)(area->end_address, image.cpu_addr_end);
        for (auto image_view_id : image.image_view_ids) {
            auto& image_view = slot_image_views[image_view_id];
            image_view.flags |= ImageViewFlagBits::PreemtiveDownload;
        }
        area->preemtive &= image.info.forced_flushed;
        image.info.forced_flushed = true;
    });
    return area;
}

template <class P>
void TextureCache<P>::UnmapMemory(DAddr cpu_addr, size_t size) {
    descriptor_tracker->NoteUnmap(cpu_addr, size);
    boost::container::small_vector<ImageId, 16> deleted_images;
    ForEachImageInRegion(cpu_addr, size, [&](ImageId id, Image&) { deleted_images.push_back(id); });
    for (const ImageId id : deleted_images) {
        Image& image = slot_images[id];
        VideoCore::VicDiag::ImageEvent("unmap delete", image, cpu_addr, size);
        if (True(image.flags & ImageFlagBits::Tracked)) {
            UntrackImage(image, id);
        }
        UnregisterImage(id);
        DeleteImage(id);
    }
    std::erase_if(vic_output_ranges, [&](const auto& range) {
        return range.first < cpu_addr + size && cpu_addr < range.first + range.second;
    });
}

template <class P>
void TextureCache<P>::UnmapGPUMemory(size_t as_id, GPUVAddr gpu_addr, size_t size) {
    boost::container::small_vector<ImageId, 16> deleted_images;
    ForEachImageInRegionGPU(as_id, gpu_addr, size,
                            [&](ImageId id, Image&) { deleted_images.push_back(id); });
    for (const ImageId id : deleted_images) {
        Image& image = slot_images[id];
        VideoCore::VicDiag::ImageEvent("GPU mapping change", image, gpu_addr, size);
        ImageNeedsCheck(image);
        if (True(image.flags & ImageFlagBits::Sparse)) {
            // Its CPU page views describe the old mapping until the next refresh rebuilds them.
            image.sparse_mapping_stale = true;
        }
        if (False(image.flags & ImageFlagBits::CpuModified)) {
            image.flags |= ImageFlagBits::CpuModified;
            // Only this range changed: a sparse image can refresh just it, and stays tracked so
            // CPU writes before the refresh are recorded too.
            image.partial_refresh = True(image.flags & ImageFlagBits::Sparse) &&
                                    True(image.flags & ImageFlagBits::Registered);
            image.partial_ranges.clear();
            if (!image.partial_refresh && True(image.flags & ImageFlagBits::Tracked)) {
                UntrackImage(image, id);
            }
        }
        if (image.partial_refresh) {
            const u64 begin = (std::max)(gpu_addr, image.gpu_addr) - image.gpu_addr;
            const u64 end =
                (std::min)(gpu_addr + size, image.gpu_addr + image.guest_size_bytes) -
                image.gpu_addr;
            AddPartialRange(image, id, begin, end);
        }
        if (True(image.flags & ImageFlagBits::Remapped)) {
            continue;
        }
        image.flags |= ImageFlagBits::Remapped;
    }
}

template <class P>
bool TextureCache<P>::BlitImage(const Tegra::Engines::Fermi2D::Surface& dst,
                                const Tegra::Engines::Fermi2D::Surface& src,
                                const Tegra::Engines::Fermi2D::Config& copy) {
    const auto result = GetBlitImages(dst, src, copy);
    if (!result) {
        return false;
    }
    BlitImages images = *result;
    // A blit reads and writes guest data: BCn replacements give way to the guest's own images.
    const bool dropped_dst = DropBcnImage(images.dst_id);
    const bool dropped_src = images.src_id != images.dst_id && DropBcnImage(images.src_id);
    if (dropped_dst || dropped_src) {
        bcn_creation_blocked = true;
        const auto again = GetBlitImages(dst, src, copy);
        bcn_creation_blocked = false;
        if (!again) {
            return false;
        }
        images = *again;
    }
    const ImageId dst_id = images.dst_id;
    const ImageId src_id = images.src_id;

    PrepareImage(src_id, false, false);
    // A plain copy onto the whole of a one-level, one-layer image replaces all of it: its guest
    // data needn't be uploaded first.
    const ImageBase& dst_info_image = slot_images[dst_id];
    const auto [dst_log2_x, dst_log2_y] = SamplesLog2(dst_info_image.info.num_samples);
    const bool overwrites_dst =
        dst_id != src_id && copy.operation == Tegra::Engines::Fermi2D::Operation::SrcCopy &&
        dst_info_image.info.resources.levels == 1 && dst_info_image.info.resources.layers == 1 &&
        dst_info_image.gpu_addr == dst.Address() && copy.dst_x0 <= 0 && copy.dst_y0 <= 0 &&
        (copy.dst_x1 >> dst_log2_x) >= static_cast<s32>(dst_info_image.info.size.width) &&
        (copy.dst_y1 >> dst_log2_y) >= static_cast<s32>(dst_info_image.info.size.height);
    write_source = WriteSource::Blit;
    PrepareImage(dst_id, true, overwrites_dst);
    write_source = WriteSource::Unknown;

    Image& dst_image = slot_images[dst_id];
    Image& src_image = slot_images[src_id];
    bool is_src_rescaled = True(src_image.flags & ImageFlagBits::Rescaled);
    bool is_dst_rescaled = True(dst_image.flags & ImageFlagBits::Rescaled);

    const bool is_resolve = src_image.info.num_samples != 1 && dst_image.info.num_samples == 1;
    if (VideoCore::FrameDiag::Enabled() &&
        GetFormatType(src_image.info.format) != SurfaceType::ColorTexture) {
        static std::map<std::string, u64> kinds;
        const std::string key = std::format(
            "src {}x{} rescaled {} can {} -> dst {}x{} rescaled {} can {}",
            src_image.info.size.width, src_image.info.size.height, is_src_rescaled,
            ImageCanRescale(src_image), dst_image.info.size.width, dst_image.info.size.height,
            is_dst_rescaled, ImageCanRescale(dst_image));
        const u64 count = ++kinds[key];
        if (kinds.size() < 128 && (count == 1 || count == 100 || count == 10000)) {
            LOG_INFO(HW_GPU, "Depth blit (x{}): {}", count, key);
        }
    }
    if (is_src_rescaled != is_dst_rescaled) {
        if (ImageCanRescale(src_image)) {
            ScaleUp(src_image);
            is_src_rescaled = True(src_image.flags & ImageFlagBits::Rescaled);
            if (is_resolve) {
                dst_image.info.rescaleable = true;
                for (const auto& alias : dst_image.aliased_images) {
                    Image& other_image = slot_images[alias.id];
                    other_image.info.rescaleable = true;
                }
            }
        }
        if (ImageCanRescale(dst_image)) {
            ScaleUp(dst_image);
            is_dst_rescaled = True(dst_image.flags & ImageFlagBits::Rescaled);
        }
    }
    if (is_resolve && (is_src_rescaled != is_dst_rescaled)) {
        // A resolve requires both images to be the same dimensions. Resize down if needed.
        ScaleDown(src_image);
        ScaleDown(dst_image);
        is_src_rescaled = True(src_image.flags & ImageFlagBits::Rescaled);
        is_dst_rescaled = True(dst_image.flags & ImageFlagBits::Rescaled);
    }
    const auto& resolution = Settings::values.resolution_info;
    const auto scale_region = [&](Region2D& region) {
        region.start.x = resolution.ScaleUp(region.start.x);
        region.start.y = resolution.ScaleUp(region.start.y);
        region.end.x = resolution.ScaleUp(region.end.x);
        region.end.y = resolution.ScaleUp(region.end.y);
    };

    // TODO: Deduplicate
    const std::optional src_base = src_image.TryFindBase(src.Address());
    const SubresourceRange src_range{.base = src_base.value(), .extent = {1, 1}};
    const ImageViewInfo src_view_info(ImageViewType::e2D, images.src_format, src_range);
    const auto [src_framebuffer_id, src_view_id] = RenderTargetFromImage(src_id, src_view_info);
    const auto [src_samples_x, src_samples_y] = SamplesLog2(src_image.info.num_samples);
    Region2D src_region{
        Offset2D{.x = copy.src_x0 >> src_samples_x, .y = copy.src_y0 >> src_samples_y},
        Offset2D{.x = copy.src_x1 >> src_samples_x, .y = copy.src_y1 >> src_samples_y},
    };
    if (is_src_rescaled) {
        scale_region(src_region);
    }

    const std::optional dst_base = dst_image.TryFindBase(dst.Address());
    const SubresourceRange dst_range{.base = dst_base.value(), .extent = {1, 1}};
    const ImageViewInfo dst_view_info(ImageViewType::e2D, images.dst_format, dst_range);
    const auto [dst_framebuffer_id, dst_view_id] = RenderTargetFromImage(dst_id, dst_view_info);
    const auto [dst_samples_x, dst_samples_y] = SamplesLog2(dst_image.info.num_samples);
    Region2D dst_region{
        Offset2D{.x = copy.dst_x0 >> dst_samples_x, .y = copy.dst_y0 >> dst_samples_y},
        Offset2D{.x = copy.dst_x1 >> dst_samples_x, .y = copy.dst_y1 >> dst_samples_y},
    };
    if (is_dst_rescaled) {
        scale_region(dst_region);
    }

    // Always call this after src_framebuffer_id was queried, as the address might be invalidated.
    Framebuffer* const dst_framebuffer = &slot_framebuffers[dst_framebuffer_id];
    if constexpr (FRAMEBUFFER_BLITS) {
        // OpenGL blits from framebuffers, not images
        Framebuffer* const src_framebuffer = &slot_framebuffers[src_framebuffer_id];
        runtime.BlitFramebuffer(dst_framebuffer, src_framebuffer, dst_region, src_region,
                                copy.filter, copy.operation);
    } else {
        // Vulkan can blit images, but it lacks format reinterpretations
        // Provide a framebuffer in case it's necessary
        ImageView& dst_view = slot_image_views[dst_view_id];
        ImageView& src_view = slot_image_views[src_view_id];
        runtime.BlitImage(dst_framebuffer, dst_view, src_view, dst_region, src_region, copy.filter,
                          copy.operation);
    }
    return true;
}

template <class P>
std::pair<typename P::ImageView*, bool> TextureCache<P>::TryFindFramebufferImageView(
    const Tegra::FramebufferConfig& config, DAddr cpu_addr) {
    // TODO: Properly implement this
    const auto it = page_table.find(cpu_addr >> YUZU_PAGEBITS);
    if (it == page_table.end()) {
        return {};
    }
    const auto& image_map_ids = it->second;
    boost::container::small_vector<ImageId, 4> valid_image_ids;
    for (const ImageMapId map_id : image_map_ids) {
        const ImageMapView& map = slot_map_views[map_id];
        const ImageBase& image = slot_images[map.image_id];
        if (image.cpu_addr != cpu_addr) {
            continue;
        }
        if (image.image_view_ids.empty()) {
            continue;
        }
        // Guest data it doesn't hold yet (not uploaded, or newer CPU writes): the frame is shown
        // from guest memory instead.
        if (True(image.flags & ImageFlagBits::CpuModified) &&
            False(image.flags & ImageFlagBits::GpuModified)) {
            continue;
        }
        valid_image_ids.push_back(map.image_id);
    }

    const auto view_format = [&]() {
        switch (config.pixel_format) {
        case Service::android::PixelFormat::Rgb565:
            return PixelFormat::R5G6B5_UNORM;
        case Service::android::PixelFormat::Bgra8888:
            return PixelFormat::B8G8R8A8_UNORM;
        default:
            return PixelFormat::A8B8G8R8_UNORM;
        }
    }();

    const auto GetImageViewForFramebuffer = [&](ImageId image_id) {
        ImageViewInfo info{ImageViewType::e2D, view_format};
        if (config.blending == Tegra::BlendMode::Opaque) {
            info.x_source = static_cast<u8>(SwizzleSource::R);
            info.y_source = static_cast<u8>(SwizzleSource::G);
            info.z_source = static_cast<u8>(SwizzleSource::B);
            info.w_source = static_cast<u8>(SwizzleSource::OneFloat);
        }
        return std::make_pair(&slot_image_views[FindOrEmplaceImageView(image_id, info)],
                              slot_images[image_id].IsRescaled());
    };

    if (valid_image_ids.size() == 1) [[likely]] {
        return GetImageViewForFramebuffer(valid_image_ids.front());
    }

    if (valid_image_ids.size() > 0) [[unlikely]] {
        auto most_recent = std::ranges::max_element(valid_image_ids, [&](auto a, auto b) {
            return slot_images[a].modification_tick < slot_images[b].modification_tick;
        });
        return GetImageViewForFramebuffer(*most_recent);
    }

    return {};
}

template <class P>
bool TextureCache<P>::HasUncommittedFlushes() const noexcept {
    return !uncommitted_downloads.empty();
}

template <class P>
bool TextureCache<P>::ShouldWaitAsyncFlushes() const noexcept {
    return !committed_downloads.empty() && !committed_downloads.front().empty();
}

template <class P>
void TextureCache<P>::CommitAsyncFlushes() {
    // This is intentionally passing the value by copy
    if constexpr (IMPLEMENTS_ASYNC_DOWNLOADS) {
        auto& download_ids = uncommitted_downloads;
        if (download_ids.empty()) {
            committed_downloads.emplace_back(std::move(uncommitted_downloads));
            uncommitted_downloads.clear();
            async_buffers.emplace_back(std::move(uncommitted_async_buffers));
            uncommitted_async_buffers.clear();
            return;
        }
        size_t total_size_bytes = 0;
        size_t last_async_buffer_id = uncommitted_async_buffers.size();
        bool any_none_dma = false;
        for (PendingDownload& download_info : download_ids) {
            if (download_info.is_swizzle) {
                total_size_bytes +=
                    Common::AlignUp(slot_images[download_info.object_id].unswizzled_size_bytes, 64);
                any_none_dma = true;
                download_info.async_buffer_id = last_async_buffer_id;
            }
        }

        if (any_none_dma) {
            auto download_map = runtime.DownloadStagingBuffer(total_size_bytes, true);
            for (const PendingDownload& download_info : download_ids) {
                if (download_info.is_swizzle) {
                    Image& image = slot_images[download_info.object_id];
                    const auto copies = FullDownloadCopies(image.DownloadLayout());
                    image.DownloadMemory(download_map, copies);
                    download_map.offset += Common::AlignUp(image.unswizzled_size_bytes, 64);
                }
            }
            uncommitted_async_buffers.emplace_back(download_map);
        }

        async_buffers.emplace_back(std::move(uncommitted_async_buffers));
        uncommitted_async_buffers.clear();
    }
    committed_downloads.emplace_back(std::move(uncommitted_downloads));
    uncommitted_downloads.clear();
}

template <class P>
void TextureCache<P>::PopAsyncFlushes() {
    if (committed_downloads.empty()) {
        return;
    }
    if constexpr (IMPLEMENTS_ASYNC_DOWNLOADS) {
        const auto& download_ids = committed_downloads.front();
        if (download_ids.empty()) {
            committed_downloads.pop_front();
            async_buffers.pop_front();
            return;
        }
        auto download_map = std::move(async_buffers.front());
        for (size_t i = download_ids.size(); i > 0; i--) {
            auto& download_info = download_ids[i - 1];
            auto& download_buffer = download_map[download_info.async_buffer_id];
            if (download_info.is_swizzle) {
                const ImageBase& image = slot_images[download_info.object_id];
                const auto copies = FullDownloadCopies(image.DownloadLayout());
                download_buffer.offset -= Common::AlignUp(image.unswizzled_size_bytes, 64);
                std::span<u8> download_span =
                    download_buffer.mapped_span.subspan(download_buffer.offset);
                SwizzleImage(*gpu_memory, image.gpu_addr, image.DownloadLayout(), copies, download_span, swizzle_data_buffer);
            } else {
                const BufferDownload& buffer_info = slot_buffer_downloads[download_info.object_id];
                std::span<u8> download_span =
                    download_buffer.mapped_span.subspan(download_buffer.offset);
                if (buffer_info.split_depth_stencil && buffer_info.from_scaled) {
                    u8* const base = download_span.data();
                    u8* const out = base + buffer_info.out_offset;
                    for (u32 y = 0; y < buffer_info.height; ++y) {
                        const u32 sy =
                            std::clamp(Detail::ScaledTexelCenter(buffer_info.guest_y + y,
                                                                 buffer_info.up_scale,
                                                                 buffer_info.down_shift),
                                       buffer_info.scaled_y,
                                       buffer_info.scaled_y + buffer_info.src_height - 1) -
                            buffer_info.scaled_y;
                        for (u32 x = 0; x < buffer_info.width; ++x) {
                            const u32 sx =
                                std::clamp(Detail::ScaledTexelCenter(buffer_info.guest_x + x,
                                                                     buffer_info.up_scale,
                                                                     buffer_info.down_shift),
                                           buffer_info.scaled_x,
                                           buffer_info.scaled_x + buffer_info.src_width - 1) -
                                buffer_info.scaled_x;
                            const size_t src_texel =
                                static_cast<size_t>(sy) * buffer_info.src_width + sx;
                            u32 word;
                            std::memcpy(&word, base + src_texel * 4, sizeof(word));
                            const u32 d24 =
                                Detail::DownloadedDepthToD24(word, buffer_info.depth_float);
                            const u32 s8 = base[buffer_info.stencil_offset + src_texel];
                            word = Detail::PackD24S8(d24, s8, buffer_info.stencil_low);
                            const size_t texel =
                                static_cast<size_t>(y) * buffer_info.row_length + x;
                            std::memcpy(out + texel * 4, &word, sizeof(word));
                        }
                    }
                    gpu_memory->WriteBlock(buffer_info.address, out, buffer_info.size);
                } else if (buffer_info.split_depth_stencil) {
                    u8* const base = download_span.data();
                    for (u32 y = 0; y < buffer_info.height; ++y) {
                        for (u32 x = 0; x < buffer_info.width; ++x) {
                            const size_t texel =
                                static_cast<size_t>(y) * buffer_info.row_length + x;
                            u8* const word_ptr = base + texel * 4;
                            u32 word;
                            std::memcpy(&word, word_ptr, sizeof(word));
                            const u32 d24 =
                                Detail::DownloadedDepthToD24(word, buffer_info.depth_float);
                            const u32 s8 = base[buffer_info.stencil_offset + texel];
                            word = Detail::PackD24S8(d24, s8, buffer_info.stencil_low);
                            std::memcpy(word_ptr, &word, sizeof(word));
                        }
                    }
                    gpu_memory->WriteBlock(buffer_info.address, download_span.data(),
                                           buffer_info.size);
                } else {
                    gpu_memory->WriteBlockUnsafe(buffer_info.address, download_span.data(),
                                                 buffer_info.size);
                }
                slot_buffer_downloads.erase(download_info.object_id);
            }
        }
        for (auto& download_buffer : download_map) {
            async_buffers_death_ring.emplace_back(download_buffer);
        }
        committed_downloads.pop_front();
        async_buffers.pop_front();
    } else {
        const auto& download_ids = committed_downloads.front();
        if (download_ids.empty()) {
            committed_downloads.pop_front();
            return;
        }
        size_t total_size_bytes = 0;
        for (const PendingDownload& download_info : download_ids) {
            if (download_info.is_swizzle) {
                total_size_bytes += slot_images[download_info.object_id].unswizzled_size_bytes;
            }
        }
        auto download_map = runtime.DownloadStagingBuffer(total_size_bytes);
        const size_t original_offset = download_map.offset;
        for (const PendingDownload& download_info : download_ids) {
            if (!download_info.is_swizzle) {
                continue;
            }
            Image& image = slot_images[download_info.object_id];
            const auto copies = FullDownloadCopies(image.DownloadLayout());
            image.DownloadMemory(download_map, copies);
            download_map.offset += image.unswizzled_size_bytes;
        }
        // Wait for downloads to finish
        runtime.Finish();
        download_map.offset = original_offset;
        std::span<u8> download_span = download_map.mapped_span;
        for (const PendingDownload& download_info : download_ids) {
            if (!download_info.is_swizzle) {
                continue;
            }
            const ImageBase& image = slot_images[download_info.object_id];
            const auto copies = FullDownloadCopies(image.DownloadLayout());
            SwizzleImage(*gpu_memory, image.gpu_addr, image.DownloadLayout(), copies, download_span, swizzle_data_buffer);
            download_map.offset += image.unswizzled_size_bytes;
            download_span = download_span.subspan(image.unswizzled_size_bytes);
        }
        committed_downloads.pop_front();
    }
}

template <class P>
ImageId TextureCache<P>::DmaImageId(const Tegra::DMA::ImageOperand& operand, bool is_upload) {
    const ImageInfo dst_info(operand);
    ImageId dst_id = FindDMAImage(dst_info, operand.address);
    const bool exact_found = dst_id != ImageId{};
    if (!dst_id && IsSurfaceModelEnabled()) {
        dst_id = FindSurfaceDmaImage(dst_info, operand.address, is_upload);
    }
    if (VideoCore::FrameDiag::Enabled() && IsSurfaceModelEnabled()) {
        static std::map<std::string, u64> kinds;
        std::string images;
        if (const std::optional<DAddr> cpu = gpu_memory->GpuToCpuAddress(operand.address)) {
            ForEachImageInRegion(*cpu, CalculateGuestSizeInBytes(dst_info),
                                 [&](ImageId, ImageBase& e) {
                                     images += std::format(
                                         " [{} {}x{} L{} at+0x{:x} flags 0x{:x}]",
                                         static_cast<u32>(e.info.format), e.info.size.width,
                                         e.info.size.height, e.info.resources.levels,
                                         e.gpu_addr - operand.address,
                                         static_cast<u32>(e.flags));
                                     return false;
                                 });
        }
        const std::string key = std::format(
            "{} info type {} fmt {} {}x{} levels {} -> {} | images{}",
            is_upload ? "upload" : "download", static_cast<u32>(dst_info.type),
            static_cast<u32>(dst_info.format), dst_info.size.width, dst_info.size.height,
            dst_info.resources.levels,
            exact_found ? "exact" : (dst_id ? "surface" : "none"), images);
        const u64 count = ++kinds[key];
        if (kinds.size() < 128 && (count == 1 || count == 100 || count == 10000)) {
            LOG_INFO(HW_GPU, "DMA image (x{}): {}", count, key);
        }
    }
    if (!dst_id) {
        return NULL_IMAGE_ID;
    }
    auto& image = slot_images[dst_id];
    // Depth/stencil readbacks always go through the split download, which keeps depth and
    // stencil from overlapping. Other images keep the regular checks.
    const bool split_depth_stencil = !is_upload && image.CanSplitDepthStencil();
    if (split_depth_stencil && True(image.flags & ImageFlagBits::CpuModified)) {
        // Guest memory is newer than the host image, let the CPU path copy it
        return NULL_IMAGE_ID;
    }
    if (!split_depth_stencil && False(image.flags & ImageFlagBits::GpuModified)) {
        // No need to waste time on an image that's synced with guest
        return NULL_IMAGE_ID;
    }
    if (image.info.type == ImageType::e3D) {
        // Don't accelerate 3D images.
        return NULL_IMAGE_ID;
    }
    if (!split_depth_stencil && !is_upload && !image.info.dma_downloaded) {
        // Force a full sync.
        image.info.dma_downloaded = true;
        return NULL_IMAGE_ID;
    }
    const auto base = image.TryFindBase(operand.address);
    if (!base) {
        return NULL_IMAGE_ID;
    }
    return dst_id;
}

template <class P>
bool TextureCache<P>::IsRescaling() const noexcept {
    return is_rescaling;
}

template <class P>
bool TextureCache<P>::IsRescaling(const ImageViewBase& image_view) const noexcept {
    if (image_view.type == ImageViewType::Buffer) {
        return false;
    }
    const ImageBase& image = slot_images[image_view.image_id];
    return True(image.flags & ImageFlagBits::Rescaled);
}

template <class P>
bool TextureCache<P>::IsRegionGpuModified(DAddr addr, size_t size) {
    bool is_modified = false;
    ForEachImageInRegion(addr, size, [&is_modified](ImageId, ImageBase& image) {
        if (False(image.flags & ImageFlagBits::GpuModified)) {
            return false;
        }
        is_modified = true;
        return true;
    });
    return is_modified;
}

template <class P>
std::pair<typename TextureCache<P>::Image*, BufferImageCopy> TextureCache<P>::DmaBufferImageCopy(
    const Tegra::DMA::ImageCopy& copy_info, const Tegra::DMA::BufferOperand& buffer_operand,
    const Tegra::DMA::ImageOperand& image_operand, ImageId image_id, bool modifies_image) {
    const auto [level, base] = PrepareDmaImage(image_id, image_operand.address, modifies_image);
    auto* image = &slot_images[image_id];
    const u32 buffer_size = static_cast<u32>(buffer_operand.pitch * buffer_operand.height);
    const u32 bpp = VideoCore::Surface::BytesPerBlock(image->info.format);
    const auto convert = [old_bpp = image_operand.bytes_per_pixel, bpp](u32 value) {
        return (old_bpp * value) / bpp;
    };
    const u32 base_x = convert(image_operand.params.origin.x.Value());
    const u32 base_y = image_operand.params.origin.y.Value();
    const u32 length_x = convert(copy_info.length_x);
    const u32 length_y = copy_info.length_y;

    const BufferImageCopy copy{
        .buffer_offset = 0,
        .buffer_size = buffer_size,
        .buffer_row_length = convert(buffer_operand.pitch),
        .buffer_image_height = buffer_operand.height,
        .image_subresource =
            {
                .base_level = static_cast<s32>(level),
                .base_layer = static_cast<s32>(base),
                .num_layers = 1,
            },
        .image_offset =
            {
                .x = static_cast<s32>(base_x),
                .y = static_cast<s32>(base_y),
                .z = 0,
            },
        .image_extent =
            {
                .width = length_x,
                .height = length_y,
                .depth = 1,
            },
    };
    return {image, copy};
}

template <class P>
bool TextureCache<P>::DownloadDepthStencilToGuest(Image* image, const BufferImageCopy& copy,
                                                  GPUVAddr address, size_t size) {
    if constexpr (IMPLEMENTS_ASYNC_DOWNLOADS) {
        if (!image->CanSplitDepthStencil()) {
            return false;
        }
        const u32 row =
            copy.buffer_row_length != 0 ? copy.buffer_row_length : copy.image_extent.width;
        // If the image is rescaled, copy the patch at its scaled size straight from the scaled
        // image; it is point-sampled down to the guest size when the download lands.
        const auto& resolution = Settings::values.resolution_info;
        const u32 x = static_cast<u32>(copy.image_offset.x);
        const u32 y = static_cast<u32>(copy.image_offset.y);
        const u32 scaled_x = resolution.ScaleUp(x);
        const u32 scaled_y = resolution.ScaleUp(y);
        const u32 src_width = resolution.ScaleUp(x + copy.image_extent.width) - scaled_x;
        const u32 src_height = resolution.ScaleUp(y + copy.image_extent.height) - scaled_y;
        const bool scaled = True(image->flags & ImageFlagBits::Rescaled) && resolution.active &&
                            src_width != 0 && src_height != 0;

        BufferDownload download{address, size};
        BufferImageCopy src_copy = copy;
        size_t depth_bytes = size;
        if (scaled) {
            depth_bytes = static_cast<size_t>(src_width) * src_height * 4;
            src_copy.buffer_offset = 0;
            src_copy.buffer_size = depth_bytes;
            src_copy.buffer_row_length = 0;
            src_copy.buffer_image_height = 0;
            src_copy.image_offset.x = static_cast<s32>(scaled_x);
            src_copy.image_offset.y = static_cast<s32>(scaled_y);
            src_copy.image_extent.width = src_width;
            src_copy.image_extent.height = src_height;
            download.from_scaled = true;
            download.src_width = src_width;
            download.src_height = src_height;
            download.guest_x = x;
            download.guest_y = y;
            download.scaled_x = scaled_x;
            download.scaled_y = scaled_y;
            download.up_scale = resolution.up_scale;
            download.down_shift = resolution.down_shift;
        }
        const size_t split = Common::AlignUp(depth_bytes, 256);
        const size_t out_offset = Common::AlignUp(split + depth_bytes / 4, 256);
        auto staging =
            runtime.DownloadStagingBuffer(out_offset + (scaled ? size : 0) + 256, true);
        std::array buffers{staging.buffer};
        std::array<size_t, 1> offsets{static_cast<size_t>(staging.offset)};
        image->stencil_split_offset = split;
        image->copy_from_scaled = scaled;
        image->DownloadMemory(buffers, offsets, std::span<const BufferImageCopy>(&src_copy, 1));
        image->copy_from_scaled = false;
        image->stencil_split_offset = 0;

        download.out_offset = out_offset;
        download.split_depth_stencil = true;
        download.stencil_low = image->info.format == PixelFormat::S8_UINT_D24_UNORM;
        download.depth_float = image->IsDepthFloat();
        download.stencil_offset = split;
        download.width = copy.image_extent.width;
        download.height = copy.image_extent.height;
        download.row_length = row;
        auto slot = slot_buffer_downloads.insert(download);
        const PendingDownload pending{false, uncommitted_async_buffers.size(), slot};
        uncommitted_downloads.emplace_back(pending);
        uncommitted_async_buffers.emplace_back(staging);
        return true;
    } else {
        return false;
    }
}

template <class P>
void TextureCache<P>::DownloadImageIntoBuffer(typename TextureCache<P>::Image* image,
                                              typename TextureCache<P>::BufferType buffer,
                                              size_t buffer_offset,
                                              std::span<const VideoCommon::BufferImageCopy> copies,
                                              GPUVAddr address, size_t size) {
    if constexpr (IMPLEMENTS_ASYNC_DOWNLOADS) {
        const BufferDownload new_buffer_download{address, size};
        auto slot = slot_buffer_downloads.insert(new_buffer_download);
        const PendingDownload new_download{false, uncommitted_async_buffers.size(), slot};
        uncommitted_downloads.emplace_back(new_download);
        auto download_map = runtime.DownloadStagingBuffer(size, true);
        uncommitted_async_buffers.emplace_back(download_map);
        std::array buffers{
            buffer,
            download_map.buffer,
        };
        std::array<size_t, 2> buffer_offsets{
            buffer_offset,
            download_map.offset,
        };
        image->DownloadMemory(buffers, buffer_offsets, copies);
    } else {
        image->DownloadMemory(buffer, buffer_offset, copies);
    }
}

template <class P>
bool TextureCache<P>::IsPartialAstcRefreshable(const Image& image) const {
    using StagingRef = decltype(runtime.UploadStagingBuffer(size_t{}));
    if constexpr (!requires(Image& img, StagingRef& staging) {
                      runtime.AccelerateAstcRows(
                          img, staging, std::span<const SwizzleParameters>{},
                          std::span<const std::pair<u32, u32>>{});
                  }) {
        return false;
    } else {
        // EDEN_NO_PARTIAL_ASTC=1 turns partial refreshes off, for A/B testing.
        static const bool disabled = std::getenv("EDEN_NO_PARTIAL_ASTC") != nullptr;
        return !disabled && Settings::values.kledd_partial_astc.GetValue() &&
               True(image.flags & ImageFlagBits::AcceleratedUpload) &&
               False(image.flags & ImageFlagBits::Rescaled) &&
               IsPixelFormatASTC(image.info.format) && image.info.type == ImageType::e2D &&
               image.info.num_samples == 1;
    }
}

template <class P>
bool TextureCache<P>::TryPartialAstcRefresh(Image& image,
                                            std::span<const std::pair<u64, u64>> ranges) {
    using StagingRef = decltype(runtime.UploadStagingBuffer(size_t{}));
    if constexpr (requires(Image& img, StagingRef& staging) {
                      runtime.AccelerateAstcRows(
                          img, staging, std::span<const SwizzleParameters>{},
                          std::span<const std::pair<u32, u32>>{});
                  }) {
        // The guest streams data into textures it is already sampling, often a few KiB at a
        // time. Decode only the block rows each level had written, instead of the whole image.
        const ImageInfo& info = image.info;
        const auto swizzles = FullUploadSwizzles(info);
        const u32 num_layers = static_cast<u32>(info.resources.layers);
        const u64 layer_size = CalculateLayerSize(info);
        const u64 layer_stride = num_layers > 1 ? info.layer_stride : layer_size;
        boost::container::small_vector<SwizzleParameters, 16> parts;
        boost::container::small_vector<std::pair<u32, u32>, 16> rows;
        // Guest bytes the decoded rows read: only these are copied to the staging buffer.
        boost::container::small_vector<std::pair<u64, u64>, 32> spans;
        u64 total_rows = 0;
        u64 decoded_rows = 0;
        for (size_t i = 0; i < swizzles.size(); ++i) {
            const SwizzleParameters& swizzle = swizzles[i];
            const u64 level_begin = swizzle.buffer_offset;
            const u64 level_end = i + 1 < swizzles.size() ? swizzles[i + 1].buffer_offset : layer_size;
            const auto params = Accelerated::MakeBlockLinearSwizzle2DParams(swizzle, info);
            const u64 row_bytes = params.block_size;
            const u32 rows_per_row = 8U << swizzle.block.height;
            const u32 height = swizzle.num_tiles.height;
            total_rows += height;
            if (row_bytes == 0) {
                return false;
            }
            u32 first = (std::numeric_limits<u32>::max)();
            u32 last = 0;
            for (const auto& [begin, end] : ranges) {
                for (u32 layer = 0; layer < num_layers; ++layer) {
                    const u64 base = layer * layer_stride + level_begin;
                    const u64 local_begin = (std::max)(begin, base);
                    const u64 local_end = (std::min)(end, base + (level_end - level_begin));
                    if (local_begin >= local_end) {
                        continue;
                    }
                    const u64 row_begin = (local_begin - base) / row_bytes;
                    const u64 row_end = Common::DivCeil(local_end - base, row_bytes);
                    first = (std::min)(first, static_cast<u32>(row_begin * rows_per_row));
                    last = (std::max)(last, static_cast<u32>(row_end * rows_per_row));
                }
            }
            last = (std::min)(last, height);
            if (first < last) {
                parts.push_back(swizzle);
                rows.emplace_back(first, last);
                decoded_rows += last - first;
                const u64 span_begin = (first / rows_per_row) * row_bytes;
                const u64 span_end = (std::min)(Common::DivCeil<u64>(last, rows_per_row) * row_bytes,
                                                level_end - level_begin);
                for (u32 layer = 0; layer < num_layers; ++layer) {
                    const u64 base = layer * layer_stride + level_begin;
                    spans.emplace_back(base + span_begin, base + span_end);
                }
            }
        }
        if (parts.empty()) {
            return true; // Only padding between levels or layers was written.
        }
        if (decoded_rows * 4 >= total_rows * 3) {
            return false; // Most of it changed: a whole upload is as cheap.
        }
        auto staging = runtime.UploadStagingBuffer(MapSizeBytes(image));
        const u64 staging_size = staging.mapped_span.size_bytes();
        for (const auto& [span_begin, span_end] : spans) {
            const u64 end = (std::min)(span_end, staging_size);
            if (span_begin < end) {
                gpu_memory->ReadBlock(image.gpu_addr + span_begin,
                                      staging.mapped_span.data() + span_begin, end - span_begin,
                                      VideoCommon::CacheType::NoTextureCache);
            }
        }
        static const bool log_partial = std::getenv("EDEN_TEX_GARBAGE") != nullptr;
        if (log_partial) {
            u64 copied = 0;
            for (const auto& [span_begin, span_end] : spans) {
                copied += span_end - span_begin;
            }
            LOG_INFO(HW_GPU,
                     "TexPartial frame {} at {:#x}: {} {}x{} | decoded {} of {} block rows in {} "
                     "levels, copied {} of {} bytes",
                     frame_tick, image.gpu_addr, image.info.format, image.info.size.width,
                     image.info.size.height, decoded_rows, total_rows, parts.size(), copied,
                     image.guest_size_bytes);
        }
        runtime.AccelerateAstcRows(image, staging, parts, rows);
        runtime.InsertUploadMemoryBarrier();
        if (!BcnExportDir().empty()) {
            // The staging buffer only holds the rewritten rows: read the whole texture.
            std::vector<u8> guest(image.guest_size_bytes);
            gpu_memory->ReadBlock(image.gpu_addr, guest.data(), guest.size(),
                                  VideoCommon::CacheType::NoTextureCache);
            MaybeExportAstc(image, guest);
        }
        return true;
    } else {
        return false;
    }
}

template <class P>
bool TextureCache<P>::TryPartialRefresh(Image& image,
                                        std::span<const std::pair<u64, u64>> ranges) {
    // In batches of about BATCH guest bytes: staging requests that small come from the runtime's
    // persistent stream buffer, while a larger one gets a new buffer, whose pages fault in as
    // they are first written (tens of ms for a large sparse image's mapped pages). Batches are
    // split at multiples of SPLIT, which no swizzle block (at most 512 KiB) straddles.
    constexpr u64 BATCH = 8_MiB;
    constexpr u64 SPLIT = 1_MiB;
    u64 total = 0;
    for (const auto& [begin, end] : ranges) {
        total += end > begin ? end - begin : 0;
    }
    if (total > BATCH) {
        std::vector<std::pair<u64, u64>> batch;
        u64 batch_bytes = 0;
        const auto flush = [&] {
            const bool ok = batch.empty() || TryPartialRefreshBatch(image, batch);
            batch.clear();
            batch_bytes = 0;
            return ok;
        };
        bool first = true;
        for (auto [begin, end] : ranges) {
            while (begin < end) {
                const u64 split = Common::AlignUp(begin + 1, SPLIT);
                const u64 piece_end = (std::min)(end, split);
                batch.emplace_back(begin, piece_end);
                batch_bytes += piece_end - begin;
                begin = piece_end;
                if (batch_bytes >= BATCH && piece_end == split) {
                    // Only the first batch may report the layout as unhandled: later ones
                    // have the same layout.
                    if (!flush() && first) {
                        return false;
                    }
                    first = false;
                }
            }
        }
        return flush() || !first;
    }
    return TryPartialRefreshBatch(image, ranges);
}

template <class P>
bool TextureCache<P>::TryPartialRefreshBatch(Image& image,
                                             std::span<const std::pair<u64, u64>> ranges) {
    // Decoded straight into the staging buffer.
    std::optional<decltype(runtime.UploadStagingBuffer(0))> staging_buffer;
    auto copies = UnswizzleImageRanges(
        *gpu_memory, image.gpu_addr, image.info, image.guest_size_bytes, ranges,
        [&](size_t size) {
            staging_buffer.emplace(runtime.UploadStagingBuffer(size));
            return std::span<u8>(staging_buffer->mapped_span.data(), size);
        });
    if (!copies) {
        return false;
    }
    if (copies->empty()) {
        return true;
    }
    auto& staging = *staging_buffer;
    if constexpr (requires { image.UploadSparsePages(staging, *copies); }) {
        if (image.IsSparseResident()) {
            // Only into pages that have their own tiles.
            image.UploadSparsePages(staging, *copies);
            runtime.InsertUploadMemoryBarrier();
            return true;
        }
    }
    image.UploadMemory(staging, *copies);
    runtime.InsertUploadMemoryBarrier();
    return true;
}

template <class P>
bool TextureCache<P>::TryUploadMappedPagesOnly(Image& image) {
    if (False(image.flags & ImageFlagBits::Sparse) || image.info.resources.levels != 1 ||
        image.info.resources.layers != 1 || image.info.num_samples != 1 ||
        image.info.type == ImageType::Linear || image.info.type == ImageType::Buffer) {
        return false;
    }
    // The mapped pages, coalesced. 4 KiB granularity: a big page that isn't mapped whole can
    // still have small pages mapped inside it, which reads of the image return.
    constexpr u64 Page = 4_KiB;
    std::vector<std::pair<u64, u64>> ranges;
    u64 mapped = 0;
    for (u64 offset = 0; offset < image.guest_size_bytes; offset += Page) {
        if (!gpu_memory->GpuToCpuAddress(image.gpu_addr + offset)) {
            continue;
        }
        const u64 end = (std::min<u64>)(offset + Page, image.guest_size_bytes);
        mapped += end - offset;
        if (!ranges.empty() && ranges.back().second == offset) {
            ranges.back().second = end;
        } else {
            ranges.emplace_back(offset, end);
        }
    }
    if (mapped * 2 > image.guest_size_bytes) {
        return false; // mostly mapped: the full upload is as good
    }
    // Zero the whole image, which is what unmapped pages read as, by copying one zeroed slice
    // into every slice (BCn images can't be cleared with a clear command), then upload the
    // mapped pages over it.
    const u32 tile_w = DefaultBlockWidth(image.info.format);
    const u32 tile_h = DefaultBlockHeight(image.info.format);
    const u32 width = image.info.size.width;
    const u32 height = image.info.size.height;
    const u32 depth = image.info.type == ImageType::e3D ? image.info.size.depth : 1;
    const size_t slice_bytes = static_cast<size_t>(Common::DivCeil(width, tile_w)) *
                               Common::DivCeil(height, tile_h) * BytesPerBlock(image.info.format);
    auto zeros = runtime.UploadStagingBuffer(slice_bytes);
    std::memset(zeros.mapped_span.data(), 0, slice_bytes);
    boost::container::small_vector<BufferImageCopy, 16> zero_copies;
    zero_copies.reserve(depth);
    for (u32 z = 0; z < depth; ++z) {
        zero_copies.push_back(BufferImageCopy{
            .buffer_offset = 0,
            .buffer_size = slice_bytes,
            .buffer_row_length = Common::AlignUp(width, tile_w),
            .buffer_image_height = Common::AlignUp(height, tile_h),
            .image_subresource = {.base_level = 0, .base_layer = 0, .num_layers = 1},
            .image_offset = {0, 0, static_cast<s32>(z)},
            .image_extent = {width, height, 1},
        });
    }
    image.UploadMemory(zeros, zero_copies);
    runtime.InsertUploadMemoryBarrier();
    // False: the layout isn't one the partial path handles; the full upload overwrites the zeros.
    return ranges.empty() || TryPartialRefresh(image, ranges);
}

template <class P>
void TextureCache<P>::RefreshSparseResident(Image& image,
                                            const std::vector<std::pair<u64, u64>>* dirty) {
    if constexpr (requires { image.UpdateResidency({}, {}); }) {
        const auto& layout = image.SparseLayout();
        constexpr u64 Page = 64_KiB;
        // The pages to look at: those the dirty ranges touch, or all of them.
        std::vector<u32> pages;
        if (dirty) {
            for (const auto& [begin, end] : *dirty) {
                if (begin >= end || begin >= layout.level_bytes) {
                    continue;
                }
                const u64 last = (std::min)(end, layout.level_bytes) - 1;
                for (u64 page = begin / Page; page <= last / Page; ++page) {
                    pages.push_back(static_cast<u32>(page));
                }
            }
            std::ranges::sort(pages);
            pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
        } else {
            pages.resize(layout.NumPages());
            std::iota(pages.begin(), pages.end(), 0U);
        }
        std::vector<u32> bind;
        std::vector<u32> unbind;
        std::vector<u32> mapped_pages;
        std::optional<VideoCore::FrameDiag::ScopedTimer> scan;
        scan.emplace(VideoCore::FrameDiag::Counter::SparseScanUs);
        for (const u32 page : pages) {
            // A page is resident when any of its small pages is mapped; reads of the unmapped
            // ones return zero, as the full upload would write.
            const u64 page_begin = u64{page} * Page;
            const bool mapped =
                gpu_memory->GpuToCpuAddress(image.gpu_addr + page_begin, Page).has_value();
            const bool resident = image.IsPageResident(page);
            if (mapped && !resident) {
                bind.push_back(page);
            } else if (!mapped && resident) {
                unbind.push_back(page);
                continue;
            } else if (!mapped) {
                continue;
            }
            mapped_pages.push_back(page);
        }
        scan.reset();
        {
            VideoCore::FrameDiag::ScopedTimer bind_timer{VideoCore::FrameDiag::Counter::SparseBindUs};
            image.UpdateResidency(bind, unbind);
        }
        // Newly bound, rewritten or remapped pages get their whole page uploaded, if they have
        // their own tile now (an allocation can fail, and the shared zeros must not be written).
        std::vector<std::pair<u64, u64>> upload;
        for (const u32 page : mapped_pages) {
            if (!image.IsPageResident(page)) {
                continue;
            }
            const u64 page_begin = u64{page} * Page;
            if (!upload.empty() && upload.back().second == page_begin) {
                upload.back().second = page_begin + Page;
            } else {
                upload.emplace_back(page_begin, page_begin + Page);
            }
        }
        // Also picks up tiles given to the image when the GPU wrote it (PrepareSparseWrite).
        const u64 resident = image.ResidentBytes();
        total_used_memory = total_used_memory - image.accounted_bytes + resident;
        image.accounted_bytes = resident;
        if (!upload.empty()) {
            VideoCore::FrameDiag::ScopedTimer upload_timer{VideoCore::FrameDiag::Counter::SparseUploadUs};
            TryPartialRefresh(image, upload);
        }
    }
}

template <class P>
void TextureCache<P>::RefreshSparseRegistration(Image& image, ImageId image_id) {
    image.sparse_mapping_stale = false;
    auto it = sparse_views.find(image_id);
    if (False(image.flags & ImageFlagBits::Sparse) || it == sparse_views.end()) {
        return;
    }
    // Drop the views of the pages that backed the image when it was registered: after a remap
    // the guest reuses them for other data, and its writes there would invalidate this image.
    for (const ImageMapId map_view_id : it->second) {
        const ImageMapView& map_range = slot_map_views[map_view_id];
        ForEachCPUPage(map_range.cpu_addr, map_range.size, [this, map_view_id](u64 page) {
            const auto page_it = page_table.find(page);
            if (page_it == page_table.end()) {
                return;
            }
            std::erase(page_it->second, map_view_id);
        });
        slot_map_views.erase(map_view_id);
    }
    // And register the pages that back it now.
    boost::container::small_vector<ImageViewId, 16> sparse_maps;
    ForEachSparseSegment(
        image, [this, image_id, &sparse_maps](GPUVAddr gpu_addr, DAddr cpu_addr, size_t size) {
            auto map_id = slot_map_views.insert(gpu_addr, cpu_addr, size, image_id);
            ForEachCPUPage(cpu_addr, size,
                           [this, map_id](u64 page) { page_table[page].push_back(map_id); });
            sparse_maps.push_back(map_id);
        });
    it->second = std::move(sparse_maps);
}

template <class P>
bool TextureCache<P>::AliasCopyCovers(const Image& image, const AliasedImage& aliased) const {
    if (image.info.type != ImageType::e2D || image.info.resources.levels != 1 ||
        image.info.resources.layers != 1 || image.info.num_samples != 1) {
        return false;
    }
    return std::ranges::any_of(aliased.copies, [&](const ImageCopy& copy) {
        return copy.dst_subresource.base_level == 0 && copy.dst_subresource.base_layer == 0 &&
               copy.dst_subresource.num_layers >= 1 && copy.dst_offset.x == 0 &&
               copy.dst_offset.y == 0 && copy.dst_offset.z == 0 &&
               copy.extent.width >= image.info.size.width &&
               copy.extent.height >= image.info.size.height && copy.extent.depth >= 1;
    });
}

template <class P>
void TextureCache<P>::AddAliasCopyRects(const Image& image, const AliasedImage& aliased,
                                        std::vector<TexelRect>& rects) const {
    if (image.info.type != ImageType::e2D || image.info.resources.levels != 1 ||
        image.info.resources.layers != 1 || image.info.num_samples != 1) {
        return;
    }
    for (const ImageCopy& copy : aliased.copies) {
        if (copy.dst_subresource.base_level != 0 || copy.dst_subresource.base_layer != 0 ||
            copy.dst_subresource.num_layers < 1 || copy.extent.depth < 1 || copy.dst_offset.x < 0 ||
            copy.dst_offset.y < 0) {
            continue;
        }
        const u32 x0 = static_cast<u32>(copy.dst_offset.x);
        const u32 y0 = static_cast<u32>(copy.dst_offset.y);
        rects.push_back(TexelRect{
            .x0 = x0,
            .y0 = y0,
            .x1 = (std::min)(x0 + copy.extent.width, image.info.size.width),
            .y1 = (std::min)(y0 + copy.extent.height, image.info.size.height),
        });
    }
}

template <class P>
std::vector<TexelRect> TextureCache<P>::AliasCopyRects(const Image& image) const {
    // The aliases SynchronizeAliases copies: those modified after the image.
    std::vector<TexelRect> rects;
    for (const AliasedImage& aliased : image.aliased_images) {
        if (image.modification_tick < slot_images[aliased.id].modification_tick) {
            AddAliasCopyRects(image, aliased, rects);
        }
    }
    return rects;
}

template <class P>
void TextureCache<P>::RefreshContents(Image& image, ImageId image_id,
                                      std::span<const TexelRect> covered) {
    if (False(image.flags & ImageFlagBits::CpuModified)) {
        // Only upload modified images
        return;
    }
    if (table_diag.enabled) {
        ++table_diag.refreshes;
        table_diag.refresh_bytes += image.guest_size_bytes;
    }
    VideoCore::FrameDiag::ScopedTimer refresh_timer{VideoCore::FrameDiag::Counter::RefreshUs};
    VideoCore::VicDiag::ImageEvent("RAM refresh", image);

    // GPU-address-based alias copies do not cover distinct virtual mappings of a CPU-engine
    // output. Publish its newest bytes before another view uploads the same physical image.
    bool physical_alias_dirty = false;
    const auto vic_range = vic_output_ranges.find(image.cpu_addr);
    if (vic_range != vic_output_ranges.end() && vic_range->second == image.guest_size_bytes) {
        ForEachImageInRegion(image.cpu_addr, image.guest_size_bytes, [&](ImageId id, Image& source) {
            if (id == image_id || source.gpu_addr == image.gpu_addr ||
                source.cpu_addr != image.cpu_addr || source.guest_size_bytes != image.guest_size_bytes ||
                !IsDownloadable(source) || True(source.flags & (ImageFlagBits::Remapped | ImageFlagBits::Sparse |
                    ImageFlagBits::Converted | ImageFlagBits::BcnCached)) ||
                gpu_memory->GpuToCpuAddress(source.gpu_addr) != source.cpu_addr ||
                gpu_memory->MaxContinuousRange(source.gpu_addr, source.guest_size_bytes) < source.guest_size_bytes)
                return false;
            VideoCore::VicDiag::ImageEvent("physical alias readback", source);
            physical_alias_dirty = true;
            return true;
        });
    }
    if (physical_alias_dirty) DownloadMemory(image.cpu_addr, image.guest_size_bytes);

    image.flags &= ~ImageFlagBits::CpuModified;
    // Writes from now on must be seen again.
    if (!image.released_pages.empty()) {
        VideoCore::FrameDiag::ScopedTimer restore{VideoCore::FrameDiag::Counter::RestorePagesUs};
        RestoreReleasedPages(image);
    }

    if (image.sparse_mapping_stale && True(image.flags & ImageFlagBits::Registered)) {
        VideoCore::FrameDiag::ScopedTimer reregister{VideoCore::FrameDiag::Counter::ReregisterUs};
        if (True(image.flags & ImageFlagBits::Tracked)) {
            UntrackImage(image, image_id);
        }
        RefreshSparseRegistration(image, image_id);
        // Its page views match the mapping again: lookups may find it, instead of making a
        // new image for its address.
        image.flags &= ~ImageFlagBits::Remapped;
    }
    if (False(image.flags & ImageFlagBits::Tracked)) {
        VideoCore::FrameDiag::ScopedTimer track{VideoCore::FrameDiag::Counter::TrackUs};
        TrackImage(image, image_id);
    }
    const bool overwritten =
        std::ranges::any_of(covered, [&](const TexelRect& rect) {
            return rect.x0 == 0 && rect.y0 == 0 && rect.x1 >= image.info.size.width &&
                   rect.y1 >= image.info.size.height;
        });
    if (overwritten && !image.bcn && False(image.flags & ImageFlagBits::Sparse)) {
        // Every texel is replaced by an alias copy right after this (games with dynamic
        // resolution make a new image per size, each covered by the previous size's): the guest
        // data would be overwritten unseen.
        image.contents_uploaded = true;
        image.partial_refresh = false;
        image.partial_ranges.clear();
        VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::UploadsSkippedForAliases);
        return;
    }

    if (image.info.num_samples > 1 && !runtime.CanUploadMSAA()) {
        LOG_WARNING(HW_GPU, "MSAA image uploads are not implemented");
        runtime.TransitionImageLayout(image);
        return;
    }
    if (image.bcn) {
        VideoCore::FrameDiag::ScopedTimer bcn_refresh{VideoCore::FrameDiag::Counter::BcnRefreshUs};
        RefreshBcnImage(image);
        return;
    }
    // The guest rewrote this ASTC texture: if its data now is a texture the BCn cache holds (say,
    // it finished streaming in), the image is replaced by the BCn one on its next use. The refresh
    // below still runs, so the image is right for whoever uses it before then. Not on the first
    // upload (the image was just made: the lookup at creation decided), and not for images the
    // GPU wrote or that share memory with others (a BCn image can't take their copies).
    const bool rewritten = std::exchange(image.contents_uploaded, true);
    if (rewritten && IsPixelFormatASTC(image.info.format) &&
        False(image.flags & ImageFlagBits::GpuModified) &&
        image.aliased_images.empty() && image.overlapping_images.empty() &&
        MatchBcnEntry(image.info, image.gpu_addr, image.header_levels_first,
                      image.header_levels_end)
                .entry != nullptr) {
        BcnCache::Get()->Count(BcnCache::Event::Upgraded);
        image.bcn_replace = true;
        ImageNeedsCheck(image);
        if (VideoCore::FrameDiag::Enabled()) {
            const std::shared_ptr<const BcnCacheEntry> entry =
                MatchBcnEntry(image.info, image.gpu_addr, image.header_levels_first,
                              image.header_levels_end)
                    .entry;
            LOG_INFO(HW_GPU, "BCn upgrade: {} {}x{} levels {} at 0x{:x} -> entry {:016x} format {} "
                             "swizzle {}",
                     image.info.format, image.info.size.width, image.info.size.height,
                     image.info.resources.levels, image.gpu_addr, entry->key,
                     static_cast<u32>(entry->format), static_cast<u32>(entry->swizzle));
        }
    }
    if constexpr (requires { image.IsSparseResident(); }) {
        if (image.IsSparseResident()) {
            const bool partial = image.partial_refresh;
            auto ranges = std::move(image.partial_ranges);
            image.partial_ranges.clear();
            image.partial_refresh = false;
            RefreshSparseResident(image, partial ? &ranges : nullptr);
            return;
        }
    }
    if (image.partial_refresh && IsPartialAstcRefreshable(image)) {
        auto ranges = std::move(image.partial_ranges);
        image.partial_ranges.clear();
        image.partial_refresh = false;
        if (TryPartialAstcRefresh(image, ranges)) {
            return;
        }
    }
    constexpr ImageFlagBits not_partial = ImageFlagBits::Converted |
                                          ImageFlagBits::AcceleratedUpload |
                                          ImageFlagBits::AsynchronousDecode |
                                          ImageFlagBits::Rescaled;
    if (!image.partial_refresh && !covered.empty() && !image.bcn &&
        False(image.flags & not_partial) && False(image.flags & ImageFlagBits::Sparse)) {
        // Only the blocks the alias copies that follow leave (partly) unwritten.
        if (const auto ranges = UncoveredBlockRanges(image.info, covered);
            ranges && TryPartialRefresh(image, *ranges)) {
            VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::UploadsSkippedForAliases);
            return;
        }
    }
    if (image.partial_refresh) {
        auto ranges = std::move(image.partial_ranges);
        image.partial_ranges.clear();
        image.partial_refresh = false;
        if (False(image.flags & not_partial) && TryPartialRefresh(image, ranges)) {
            return;
        }
    } else if (False(image.flags & not_partial) && TryUploadMappedPagesOnly(image)) {
        return;
    }
    if (True(image.flags & ImageFlagBits::AsynchronousDecode)) {
        QueueAsyncDecode(image, image_id);
        return;
    }

    const bool gpu_unswizzle_enabled = Settings::values.gpu_unswizzle_enabled.GetValue();

    if (gpu_unswizzle_enabled &&
        IsPixelFormatBCn(image.info.format) &&
        image.info.type == ImageType::e3D &&
        image.info.resources.levels == 1 &&
        image.info.resources.layers == 1 &&
        MapSizeBytes(image) >= gpu_unswizzle_maxsize &&
        False(image.flags & ImageFlagBits::GpuModified)) {

        QueueAsyncUnswizzle(image, image_id);
        return;
    }
    image.unswizzle_on_gpu = UseGpuUnswizzle(image);
    std::optional<VideoCore::FrameDiag::ScopedTimer> staging_timer{
        std::in_place, VideoCore::FrameDiag::Counter::UploadStagingUs};
    auto staging = runtime.UploadStagingBuffer(MapSizeBytes(image));
    staging_timer.reset();
    UploadImageContents(image, staging);
    image.unswizzle_on_gpu = false;
    runtime.InsertUploadMemoryBarrier();
}

template <class P>
bool TextureCache<P>::UseGpuUnswizzle(const Image& image) const {
    // Large uncompressed 2D uploads (a video frame each frame, say): the CPU unswizzle of
    // megabytes per upload is replaced by a copy of the guest bytes and a compute pass, recorded
    // before the work that uses the image (not asynchronous: the same data, the same frame).
    static const bool disabled = std::getenv("EDEN_NO_GPU_UNSWIZZLE_2D") != nullptr;
    if constexpr (requires { image.CanUnswizzleOnGpu(); }) {
        return !disabled && image.guest_size_bytes >= GPU_UNSWIZZLE_2D_MIN_BYTES &&
               False(image.flags & (ImageFlagBits::AcceleratedUpload | ImageFlagBits::Converted |
                                    ImageFlagBits::Sparse)) &&
               image.CanUnswizzleOnGpu();
    } else {
        return false;
    }
}

template <class P>
BcnMatch TextureCache<P>::MatchBcnEntry(const ImageInfo& info, GPUVAddr gpu_addr,
                                       u32 levels_first, u32 levels_end) {
    VideoCore::FrameDiag::ScopedTimer timer{VideoCore::FrameDiag::Counter::BcnLookupUs};
    const std::shared_ptr<BcnCache> cache = BcnCache::Get();
    if (cache == nullptr || !IsPixelFormatASTC(info.format) || info.type != ImageType::e2D ||
        info.num_samples != 1 || info.is_sparse) {
        return {};
    }
    const u32 num_levels = static_cast<u32>(info.resources.levels);
    levels_end = (std::min)(levels_end, num_levels);
    // Entries in formats this GPU can't use are left alone (the texture is decoded as usual).
    const auto fits = [&](const BcnCacheEntry& entry) {
        if constexpr (requires { runtime.SupportsBcnFormat(entry.format); }) {
            if (!runtime.SupportsBcnFormat(entry.format)) {
                return false;
            }
        }
        // The ASTC block size too (when the pack recorded it): equal bytes and hashes in another
        // block size decode to another texture.
        if (entry.astc_block_width != 0 &&
            (entry.astc_block_width != DefaultBlockWidth(info.format) ||
             entry.astc_block_height != DefaultBlockHeight(info.format))) {
            return false;
        }
        return entry.width == info.size.width && entry.height == info.size.height &&
               entry.levels == num_levels &&
               entry.layers == static_cast<u32>(info.resources.layers) &&
               entry.srgb == IsPixelFormatSRGB(info.format);
    };
    // Guest hashes read the guest bytes in order, so they're computed in place when the texture
    // is contiguous in memory.
    const size_t guest_size = CalculateGuestSizeInBytes(info);
    std::span<const u8> guest;
    if (const u8* const pointer = std::as_const(*gpu_memory).GetSpan(gpu_addr, guest_size)) {
        guest = {pointer, guest_size};
    } else {
        bcn_lookup_buffer.resize_destructive(guest_size);
        gpu_memory->ReadBlockUnsafe(gpu_addr, bcn_lookup_buffer.data(), guest_size);
        guest = {bcn_lookup_buffer.data(), guest_size};
    }
    const auto level_hashes = [](const AstcTextureAnalysis& analysis) {
        std::vector<std::vector<u64>> hashes;
        for (const AstcLevelState& level : analysis.levels) {
            hashes.push_back(level.layer_hashes);
        }
        return hashes;
    };
    // Only the whole texture, every level, byte for byte: anything else (a texture still being
    // streamed in, a different one) is the guest's own ASTC data.
    const auto hashed = AnalyzeAstcGuest(info, guest, {}, false);
    if (!hashed) {
        return {};
    }
    const auto hashes = level_hashes(*hashed);
    if (auto entry = cache->FindByLevels(hashes)) {
        return fits(*entry) ? BcnMatch{std::move(entry), 0, num_levels} : BcnMatch{};
    }
    // The levels the texture's views sample are enough: the others can't be read, and are
    // checked when a view first reaches them (VerifyBcnLevels).
    if (levels_first < levels_end && (levels_first > 0 || levels_end < num_levels)) {
        if (auto entry = cache->FindByLevelRange(hashes, levels_first, levels_end, fits)) {
            return {std::move(entry), levels_first, levels_end};
        }
    }
    return {};
}

template <class P>
bool TextureCache<P>::DropBcnImage(ImageId image_id) {
    Image& image = slot_images[image_id];
    if (!image.bcn) {
        return false;
    }
    if (True(image.flags & ImageFlagBits::Tracked)) {
        UntrackImage(image, image_id);
    }
    UnregisterImage(image_id);
    DeleteImage(image_id);
    return true;
}

template <class P>
void TextureCache<P>::CopyFromGuestImage(Image& dst, const Image& src,
                                         std::span<const ImageCopy> copies) {
    // A BCn image is the guest's texture as the CPU wrote it (a copy never writes into one, and
    // the GPU can't render to ASTC), so its guest memory holds its data. Not registered: it is
    // made for this copy and destroyed once the GPU is done with it.
    Image guest{runtime, src.info, src.gpu_addr, src.cpu_addr};
    auto staging = runtime.UploadStagingBuffer(MapSizeBytes(guest));
    UploadImageContents(guest, staging);
    runtime.InsertUploadMemoryBarrier();
    guest.used_by_commands = true;
    NoteWriteRecorded(dst, "BCn guest data copy");
    std::vector<ImageCopy> image_copies(copies.begin(), copies.end());
    if (GetFormatType(dst.info.format) != GetFormatType(guest.info.format)) {
        UNIMPLEMENTED_MSG("Copy of a BCn image's guest data into {}", dst.info.format);
    } else if constexpr (HAS_EMULATED_COPIES) {
        if (!runtime.CanImageBeCopied(dst, guest)) {
            runtime.EmulateCopyImage(dst, guest, image_copies);
        } else {
            runtime.CopyImage(dst, guest, image_copies);
        }
    } else {
        runtime.CopyImage(dst, guest, image_copies);
    }
    sentenced_images.Push(std::move(guest));
}

template <class P>
void TextureCache<P>::VerifyBcnLevels(Image& image, u32 first, u32 end) {
    const u32 num_levels = static_cast<u32>(image.info.resources.levels);
    end = (std::min)(end, num_levels);
    if (!image.bcn || image.bcn_replace || first >= end ||
        (first >= image.bcn_verified_first && end <= image.bcn_verified_end)) {
        return;
    }
    // Verified levels stay one range: everything between is checked too.
    const u32 new_first = (std::min)(first, image.bcn_verified_first);
    const u32 new_end = (std::max)(end, image.bcn_verified_end);
    std::vector<u8> guest(image.guest_size_bytes);
    gpu_memory->ReadBlockUnsafe(image.gpu_addr, guest.data(), guest.size());
    for (u32 level = new_first; level < new_end; ++level) {
        if (level >= image.bcn_verified_first && level < image.bcn_verified_end) {
            continue;
        }
        const auto analysis =
            AnalyzeAstcGuest(image.info, guest, static_cast<s32>(level), false);
        if (!analysis || analysis->levels[level].layer_hashes != image.bcn->guest_hashes[level]) {
            // The game samples a level that isn't the cached one: back to its ASTC data.
            BcnCache::Get()->Count(BcnCache::Event::Stale);
            image.bcn_replace = true;
            ImageNeedsCheck(image);
            if (VideoCore::FrameDiag::Enabled()) {
                LOG_INFO(HW_GPU, "BCn: level {} of {} {}x{} at 0x{:x} isn't the cached one when "
                                 "the game first samples it",
                         level, image.info.format, image.info.size.width,
                         image.info.size.height, image.gpu_addr);
            }
            return;
        }
    }
    image.bcn_verified_first = new_first;
    image.bcn_verified_end = new_end;
}

template <class P>
bool TextureCache<P>::BcnCacheHolds(const ImageInfo& info, std::span<const u8> guest) {
    const std::shared_ptr<BcnCache> cache = BcnCache::Get();
    if (cache == nullptr) {
        return false;
    }
    const auto analysis = AnalyzeAstcGuest(info, guest, {}, false);
    if (!analysis) {
        return false;
    }
    std::vector<std::vector<u64>> hashes;
    for (const AstcLevelState& level : analysis->levels) {
        hashes.push_back(level.layer_hashes);
    }
    return cache->FindByLevels(hashes) != nullptr;
}

template <class P>
BcnCreation TextureCache<P>::FindBcnReplacement(const ImageInfo& info, GPUVAddr gpu_addr) {
    const std::shared_ptr<BcnCache> cache = BcnCache::Get();
    if (cache == nullptr || bcn_creation_blocked || !IsPixelFormatASTC(info.format)) {
        return {};
    }
    // Overlapping images would be copied into the new one, which a BCn image can't take.
    if (!join_copies_to_do.empty() || !join_left_aliased_ids.empty() ||
        !join_right_aliased_ids.empty()) {
        cache->Count(BcnCache::Event::Rejected);
        return {};
    }
    BcnMatch match =
        MatchBcnEntry(info, gpu_addr, creating_view_levels_first, creating_view_levels_end);
    if (match.entry == nullptr) {
        cache->Count(BcnCache::Event::CreatedMiss);
        return {};
    }
    cache->Count(BcnCache::Event::CreatedHit);
    return {std::move(match.entry), std::vector<u8>(static_cast<size_t>(info.resources.levels), 2),
            match.first, match.end};
}

template <class P>
void TextureCache<P>::RefreshBcnImage(Image& image) {
    // Its files were replaced while the game runs: recreate it from the new entry.
    if (image.bcn->retired) {
        image.bcn_replace = true;
        ImageNeedsCheck(image);
        return;
    }
    if constexpr (requires(BcnPayload* file) {
                      runtime.UploadBcn(image, *image.bcn, file, std::span<const u8>{});
                  }) {
        const std::shared_ptr<BcnCache> cache = BcnCache::Get();
        const BcnCacheEntry& entry = *image.bcn;
        const u32 num_levels = static_cast<u32>(image.info.resources.levels);
        // Per level: 0 = upload zeros, 1 = upload from the cache, 2 = leave as is.
        std::vector<u8> sources(num_levels, 2);
        if (!image.bcn_uploaded) {
            for (u32 level = 0; level < num_levels; ++level) {
                sources[level] = image.bcn_levels[level] == 0 ? 0 : 1;
            }
        } else {
            // Only the levels the guest wrote since the last refresh need checking.
            std::vector<u8> touched(num_levels, image.partial_refresh ? 0 : 1);
            if (image.partial_refresh) {
                const auto swizzles = FullUploadSwizzles(image.info);
                const u64 layer_size = CalculateLayerSize(image.info);
                const u32 num_layers = static_cast<u32>(image.info.resources.layers);
                const u64 layer_stride = num_layers > 1 ? image.info.layer_stride : layer_size;
                for (const auto& [begin, end] : image.partial_ranges) {
                    for (u32 level = 0; level < num_levels; ++level) {
                        const u64 level_begin = swizzles[level].buffer_offset;
                        const u64 level_end = level + 1 < num_levels
                                                  ? swizzles[level + 1].buffer_offset
                                                  : layer_size;
                        for (u32 layer = 0; layer < num_layers; ++layer) {
                            const u64 base = layer * layer_stride;
                            if (begin < base + level_end && end > base + level_begin) {
                                touched[level] = 1;
                            }
                        }
                    }
                }
            }
            image.partial_ranges.clear();
            image.partial_refresh = false;
            // Levels no view samples (a game streaming them in) are checked when one first does
            // (VerifyBcnLevels): only the written levels that are verified are read and hashed.
            for (u32 level = 0; level < num_levels; ++level) {
                touched[level] &= level >= image.bcn_verified_first &&
                                  level < image.bcn_verified_end;
            }
            std::vector<u8> guest;
            if (std::ranges::any_of(touched, [](u8 level) { return level != 0; })) {
                guest.resize(image.guest_size_bytes);
                gpu_memory->ReadBlockUnsafe(image.gpu_addr, guest.data(), guest.size());
            }
            for (u32 level = 0; level < num_levels; ++level) {
                if (!touched[level]) {
                    continue;
                }
                const auto analysis =
                    AnalyzeAstcGuest(image.info, guest, static_cast<s32>(level), false);
                const bool equal =
                    analysis && analysis->levels[level].layer_hashes == entry.guest_hashes[level];
                // A level that isn't the cached one any more (rewritten, or a different texture
                // streamed into this memory): the image goes back to the guest's ASTC data.
                if (!equal) {
                    cache->Count(BcnCache::Event::Stale);
                    image.bcn_replace = true;
                    ImageNeedsCheck(image);
                    return;
                }
            }
        }
        if (std::ranges::all_of(sources, [](u8 source) { return source == 2; })) {
            return;
        }
        std::optional<BcnPayload> payload;
        if (std::ranges::any_of(sources, [](u8 source) { return source == 1; })) {
            VideoCore::FrameDiag::ScopedTimer open{VideoCore::FrameDiag::Counter::BcnOpenUs};
            payload = cache->OpenPayload(entry);
        }
        bool uploaded;
        {
            VideoCore::FrameDiag::ScopedTimer upload{VideoCore::FrameDiag::Counter::BcnUploadUs};
            uploaded = runtime.UploadBcn(image, entry, payload ? &*payload : nullptr, sources);
        }
        if (!uploaded) {
            image.bcn_replace = true;
            ImageNeedsCheck(image);
            return;
        }
        runtime.InsertUploadMemoryBarrier();
        image.bcn_uploaded = true;
        if (VideoCore::FrameDiag::Enabled()) {
            using Kind = BcnCache::PrefetchStatus::Kind;
            const BcnCache::PrefetchStatus status = cache->GetPrefetchStatus(entry.key);
            switch (status.kind) {
            case Kind::Ready:
                VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::BcnPrefetchReady);
                break;
            case Kind::Pending:
                VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::BcnPrefetchPending);
                break;
            case Kind::Never: {
                VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::BcnPrefetchNever);
                static auto window = std::chrono::steady_clock::now();
                static int logged = 0;
                if (const auto now = std::chrono::steady_clock::now();
                    now - window > std::chrono::seconds(1)) {
                    window = now;
                    logged = 0;
                }
                if (logged++ < 30) {
                    LOG_INFO(HW_GPU, "BCn texture {:016x} uploaded without prefetch ({}x{})",
                             entry.key, entry.width, entry.height);
                }
                break;
            }
            }
            if (status.kind != Kind::Never) {
                VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::BcnPrefetchLeadMs,
                                          static_cast<u64>(status.queued_ms_ago));
            }
        }
    } else {
        image.bcn_replace = true;
        ImageNeedsCheck(image);
    }
}

template <class P>
void TextureCache<P>::MaybeExportAstc(Image& image, std::span<const u8> guest) {
    image.export_pending = false;
    if (BcnExportDir().empty() || !IsPixelFormatASTC(image.info.format)) {
        return;
    }
    // Not exported yet: a texture is only exported once its data stops changing (ExportStableAstc).
    const u64 hash = HashBytes(guest);
    if (astc_levels_offered.contains(hash)) {
        return; // these exact bytes were handled already
    }
    image.export_pending = true;
    AstcExportCandidate& candidate = astc_export_candidates[image.gpu_addr];
    if (candidate.hash != hash || candidate.gpu_memory != gpu_memory) {
        candidate = AstcExportCandidate{
            .info = image.info,
            .gpu_memory = gpu_memory,
            .hash = hash,
            .since = std::chrono::steady_clock::now(),
        };
    }
}

template <class P>
void TextureCache<P>::ExportStableAstc() {
    static constexpr auto StableFor = std::chrono::seconds(2);
    static constexpr size_t MaxCandidates = 4096;
    if (astc_export_candidates.empty() || frame_tick % 30 != 0) {
        return;
    }
    const std::string dir = BcnExportDir();
    if (dir.empty()) {
        astc_export_candidates.clear();
        return;
    }
    const auto same_layout = [](const ImageInfo& a, const ImageInfo& b) {
        return a.format == b.format && a.type == b.type && a.size == b.size &&
               a.resources.levels == b.resources.levels &&
               a.resources.layers == b.resources.layers && a.block == b.block &&
               a.tile_width_spacing == b.tile_width_spacing && a.layer_stride == b.layer_stride;
    };
    // With read feedback, a texture is exported once a shader has read every level since its last
    // write: then the data is the one the game uses. Without (no shader reports), once draws have
    // carried every level and the data has stayed the same for a while.
    bool feedback = false;
    if constexpr (requires { runtime.GetReadFeedback(); }) {
        feedback = runtime.GetReadFeedback() != nullptr;
    }
    const bool diag = feedback && ReadFeedbackDiag();
    const auto now = std::chrono::steady_clock::now();
    std::vector<u8> guest;
    for (auto it = astc_export_candidates.begin(); it != astc_export_candidates.end();) {
        auto& [gpu_addr, candidate] = *it;
        if (!feedback && now - candidate.since < StableFor) {
            ++it;
            continue;
        }
        // The texture must still exist with this layout: its memory may hold another one now.
        Image* alive = nullptr;
        const u32 all_levels = (u32{1} << candidate.info.resources.levels) - 1;
        bool all_levels_used = false;
        bool all_levels_read = false;
        u32 levels_read = 0;
        ForEachImageInRegionGPU(candidate.gpu_memory->GetID(), gpu_addr, 1,
                                [&](ImageId, Image& image) {
                                    if (image.gpu_addr == gpu_addr &&
                                        same_layout(image.info, candidate.info)) {
                                        alive = &image;
                                        all_levels_used =
                                            (image.levels_sampled_since_write & all_levels) ==
                                            all_levels;
                                        levels_read = image.levels_read_since_write & all_levels;
                                        all_levels_read = levels_read == all_levels;
                                        return true;
                                    }
                                    return false;
                                });
        if (!alive) {
            it = astc_export_candidates.erase(it);
            continue;
        }
        // With feedback, a texture the BCn cache already holds is dropped at once: while it waits
        // for reads, its draws use the feedback pipelines for nothing. (One that was still
        // streaming in when its image was made is often a cached texture once it settles.)
        if (feedback && !all_levels_read && !candidate.cache_checked) {
            candidate.cache_checked = true;
            guest.resize(CalculateGuestSizeInBytes(candidate.info));
            candidate.gpu_memory->ReadBlockUnsafe(gpu_addr, guest.data(), guest.size());
            if (BcnCacheHolds(candidate.info, guest)) {
                alive->export_pending = false;
                it = astc_export_candidates.erase(it);
                continue;
            }
        }
        if (feedback) {
            // Levels are saved as shaders read them (SaveAstcLevels): a texture still being
            // streamed in saves the levels it has drawn, and its sharper ones once they're drawn
            // too. Levels never read (never loaded, or another texture's leftovers) aren't.
            if (alive->last_write_seq != candidate.offered_write_seq) {
                // Levels written since they were offered are offered again once read.
                for (u32 level = 0; level < MAX_MIP_LEVELS; ++level) {
                    if (alive->level_write_seq[level] > candidate.offered_write_seq) {
                        candidate.offered &= ~(1U << level);
                    }
                }
                candidate.offered_write_seq = alive->last_write_seq;
            }
            const u32 fresh = levels_read & ~candidate.offered;
            // Diagnostics read the guest data only for what they log: a texture once draws
            // carried every level (settled), and once if no shader read any of them.
            const bool settles = diag && all_levels_used && !candidate.settled;
            const bool unread =
                diag && all_levels_used && levels_read == 0 && !candidate.unread_checked;
            if (fresh != 0 || settles || unread) {
                guest.resize(CalculateGuestSizeInBytes(candidate.info));
                candidate.gpu_memory->ReadBlockUnsafe(gpu_addr, guest.data(), guest.size());
            }
            if (diag) {
                const u64 hash = fresh != 0 || settles || unread ? HashBytes(guest) : 0;
                if (settles) {
                    candidate.settled = true;
                    if (settled_seen.insert(hash).second) {
                        ++(all_levels_read ? settled_read : settled_unread);
                    }
                }
                // Draws carried every level, but no shader has read any since the last write.
                // Logged once, and kept aside to check what it holds.
                if (unread) {
                    candidate.unread_checked = true;
                }
                if (unread && !BcnCacheHolds(candidate.info, guest)) {
                    candidate.prevented = true;
                    LOG_INFO(HW_GPU,
                             "BCn export prevented: never read since written ({:016x} {} {}x{} "
                             "levels {} at 0x{:x})",
                             hash, candidate.info.format, candidate.info.size.width,
                             candidate.info.size.height, candidate.info.resources.levels,
                             gpu_addr);
                    WriteAstcGuestExport(candidate.info, guest, hash, dir + "/prevented");
                }
                if (fresh != 0 && candidate.prevented) {
                    LOG_INFO(HW_GPU, "BCn export after all: read later ({:016x})", hash);
                }
            }
            if (fresh != 0) {
                SaveAstcLevels(candidate.info, guest, levels_read, dir);
                candidate.offered |= levels_read;
                if (candidate.offered == all_levels) {
                    astc_levels_offered.insert(HashBytes(guest));
                }
            }
            if (candidate.offered == all_levels) {
                alive->export_pending = false;
                it = astc_export_candidates.erase(it);
            } else {
                ++it;
            }
            continue;
        }
        // Only data the game uses: until draws have sampled every level since the last write,
        // some level may not be loaded yet (streaming leaves it out of the headers' range, and
        // a texture streamed into reused memory isn't drawn until it's loaded): it may hold
        // another texture's leftovers. Checked again later.
        if (!all_levels_used) {
            candidate.since = now;
            ++it;
            continue;
        }
        guest.resize(CalculateGuestSizeInBytes(candidate.info));
        candidate.gpu_memory->ReadBlockUnsafe(gpu_addr, guest.data(), guest.size());
        const u64 hash = HashBytes(guest);
        if (hash != candidate.hash) {
            candidate.hash = hash; // still changing: wait again
            candidate.since = now;
            ++it;
            continue;
        }
        // Only textures the cache lacks: one that was still streaming in when its image was made
        // is often a cached texture once it settles. Every level was drawn, so all are saved
        // (those holding whole, valid data).
        if (!BcnCacheHolds(candidate.info, guest)) {
            SaveAstcLevels(candidate.info, guest, all_levels, dir);
        }
        astc_levels_offered.insert(hash);
        alive->export_pending = false;
        it = astc_export_candidates.erase(it);
    }
    if (astc_export_candidates.size() > MaxCandidates) {
        astc_export_candidates.clear(); // a runaway game: drop them rather than grow
    }
}

// EDEN_TEX_GARBAGE=1: valid ASTC data never uses reserved block encodings, but random memory does
// in about 9% of its blocks. Each ASTC upload whose data has reserved blocks (or that is
// uploaded again at an address that had them) is logged, to find textures uploaded before the
// game finished writing them.
template <class P>
void TextureCache<P>::ReportAstcGarbage(const Image& image, std::span<const u8> data,
                                        bool partial) {
    static const bool enabled = std::getenv("EDEN_TEX_GARBAGE") != nullptr;
    if (!enabled) {
        return;
    }
    const size_t size = (std::min<size_t>)(data.size(), image.guest_size_bytes);
    u64 blocks = 0, zero = 0, reserved = 0;
    for (size_t offset = 0; offset + 16 <= size; offset += 16) {
        u64 lo, hi;
        std::memcpy(&lo, data.data() + offset, 8);
        std::memcpy(&hi, data.data() + offset + 8, 8);
        ++blocks;
        if (lo == 0 && hi == 0) {
            ++zero;
            continue;
        }
        const u32 mode = static_cast<u32>(lo & 0x7ff);
        if ((mode & 0x1ff) == 0x1fc) {
            continue; // void extent
        }
        if ((mode & 0xf) == 0 || ((mode & 3) == 0 && ((mode >> 7) & 3) == 3 && ((mode >> 5) & 3) >= 2)) {
            ++reserved;
        }
    }
    static std::mutex garbage_mutex;
    static std::unordered_map<GPUVAddr, u32> uploads_with_garbage;
    std::scoped_lock lock{garbage_mutex};
    auto it = uploads_with_garbage.find(image.gpu_addr);
    const bool had_garbage = it != uploads_with_garbage.end();
    if (reserved == 0 && !had_garbage) {
        return;
    }
    const u32 count = had_garbage ? ++it->second : (uploads_with_garbage[image.gpu_addr] = 1);
    LOG_INFO(HW_GPU,
             "TexGarbage frame {} upload #{} at {:#x}: {} {}x{} levels {} | {} blocks, {} zero, "
             "{} reserved (~{:.1f}% garbage){}{}",
             frame_tick, count, image.gpu_addr, image.info.format, image.info.size.width,
             image.info.size.height, image.info.resources.levels, blocks, zero, reserved,
             blocks ? 100.0 * static_cast<double>(reserved) / 0.094 / static_cast<double>(blocks)
                    : 0.0,
             True(image.flags & ImageFlagBits::GpuModified) ? " | GPU-modified" : "",
             partial ? " | partial (rows only)" : "");
}

template <class P>
template <typename StagingBuffer>
void TextureCache<P>::UploadImageContents(Image& image, StagingBuffer& staging) {
    NoteWriteRecorded(image, "upload");
    const std::span<u8> mapped_span = staging.mapped_span;
    VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::ImageUploads);
    VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::ImageUploadBytes, mapped_span.size());
    if (VideoCore::FrameDiag::Enabled() && mapped_span.size() >= 2_MiB) {
        // What asked for the upload: the GPU write about to happen (render target, blit, copy,
        // DMA) or a read (none), and whether this is the image's first use.
        static constexpr std::array<const char*, 6> sources{
            "read", "render target", "blit", "buffer copy", "DMA", "shader store"};
        const size_t source = static_cast<size_t>(write_source);
        LOG_INFO(HW_GPU,
                 "Large image upload: {} KiB (guest {} KiB) at 0x{:x}: {} {}x{}x{} type {} levels {} "
                 "layers {} flags 0x{:x} | for {}{}{}",
                 mapped_span.size() / 1024, image.guest_size_bytes / 1024, image.gpu_addr,
                 image.info.format, image.info.size.width, image.info.size.height,
                 image.info.size.depth, static_cast<u32>(image.info.type),
                 image.info.resources.levels, image.info.resources.layers,
                 static_cast<u32>(image.flags), source < sources.size() ? sources[source] : "?",
                 write_source == WriteSource::RenderTarget && preparing_clear ? " (partial clear)"
                                                                              : "",
                 image.used_by_commands ? "" : ", first use");
    }
    const GPUVAddr gpu_addr = image.gpu_addr;

    if (True(image.flags & ImageFlagBits::AcceleratedUpload)) {
        gpu_memory->ReadBlock(gpu_addr, mapped_span.data(), mapped_span.size_bytes(),
                              VideoCommon::CacheType::NoTextureCache);
        if (IsPixelFormatASTC(image.info.format)) {
            ReportAstcGarbage(image, mapped_span);
            if (!BcnExportDir().empty()) {
                // From guest memory, not the staging copy: reading back write-combined staging
                // memory is very slow (tens of ms for a few MiB).
                bcn_lookup_buffer.resize_destructive(image.guest_size_bytes);
                gpu_memory->ReadBlockUnsafe(gpu_addr, bcn_lookup_buffer.data(),
                                            image.guest_size_bytes);
                MaybeExportAstc(image, std::span<const u8>(bcn_lookup_buffer.data(),
                                                           image.guest_size_bytes));
            }
        }
        const auto uploads = FullUploadSwizzles(image.info);
        runtime.AccelerateImageUpload(image, staging, uploads, 0, 0);
        return;
    }

    if constexpr (requires { image.UploadSwizzledFromBuffer(staging.buffer, staging.offset); }) {
        if (image.unswizzle_on_gpu) {
            VideoCore::FrameDiag::ScopedTimer read_timer{VideoCore::FrameDiag::Counter::UploadReadUs};
            gpu_memory->ReadBlockUnsafe(gpu_addr, mapped_span.data(), image.guest_size_bytes);
            if (image.UploadSwizzledFromBuffer(staging.buffer, staging.offset)) {
                return;
            }
            // Not taken after all (staging offset): unswizzled on the CPU below (the staging
            // buffer, guest-sized, holds the unswizzled data too).
        }
    }
    if (VideoCore::FrameDiag::Enabled() && image.guest_size_bytes >= (4u << 20)) {
        // Diagnostics: large uploads unswizzled on the CPU, once per shape, with why the GPU
        // unswizzle (UseGpuUnswizzle) didn't take them.
        static std::set<std::tuple<u32, u32, u32, u32, s32, s32, u32>> seen;
        const ImageInfo& info = image.info;
        if (seen.emplace(static_cast<u32>(info.format), info.size.width, info.size.height,
                         info.size.depth, info.resources.levels, info.resources.layers,
                         static_cast<u32>(info.type))
                .second) {
            std::string why;
            const auto add = [&why](std::string_view reason) {
                why += why.empty() ? "" : ", ";
                why += reason;
            };
            if (info.type != ImageType::e2D) add("not 2D");
            if (info.num_samples != 1) add("multisampled");
            if (VideoCore::Surface::DefaultBlockWidth(info.format) != 1 ||
                VideoCore::Surface::DefaultBlockHeight(info.format) != 1) add("block-compressed format");
            if (VideoCore::Surface::GetFormatType(info.format) != VideoCore::Surface::SurfaceType::ColorTexture) add("not a color format");
            if (True(image.flags & ImageFlagBits::Converted)) add("converted");
            if (True(image.flags & ImageFlagBits::Rescaled)) add("rescaled");
            if (True(image.flags & ImageFlagBits::AcceleratedUpload)) add("accelerated upload");
            if (True(image.flags & ImageFlagBits::Sparse)) add("sparse");
            if (image.guest_size_bytes < GPU_UNSWIZZLE_2D_MIN_BYTES) add("below the size minimum");
            if (why.empty()) add(image.unswizzle_on_gpu ? "GPU pass declined (staging offset)" : "row stride or depth (IsSupported)");
            LOG_INFO(HW_GPU,
                     "CPU unswizzle: {}x{}x{} {} type {} ({} levels, {} layers, {} KiB): {}",
                     info.size.width, info.size.height, info.size.depth, info.format,
                     static_cast<u32>(info.type), info.resources.levels, info.resources.layers,
                     image.guest_size_bytes / 1024, why);
        }
    }
    Tegra::Memory::GpuGuestMemory<u8, Tegra::Memory::GuestMemoryFlags::UnsafeRead> swizzle_data(
        *gpu_memory, gpu_addr, image.guest_size_bytes, &swizzle_data_buffer);
    VideoCore::FrameDiag::ScopedTimer unswizzle_timer{VideoCore::FrameDiag::Counter::UnswizzleUs};
    if (True(image.flags & ImageFlagBits::Converted)) {
        unswizzle_data_buffer.resize_destructive(image.unswizzled_size_bytes);
        auto copies = UnswizzleImage(*gpu_memory, gpu_addr, image.info, swizzle_data, unswizzle_data_buffer);
        ConvertImage(unswizzle_data_buffer, image.info, mapped_span, copies);
        image.UploadMemory(staging, copies);
    } else {
        const auto copies = UnswizzleImage(*gpu_memory, gpu_addr, image.info, swizzle_data, mapped_span);
        image.UploadMemory(staging, copies);
    }
}

template <class P>
ImageViewId TextureCache<P>::CreateImageView(const TICEntry& config) {
    const ImageInfo info(config);
    if (info.type == ImageType::Buffer) {
        const ImageViewInfo view_info(config, 0);
        return slot_image_views.insert(runtime, info, view_info, config.Address());
    }
    const u32 layer_offset = config.BaseLayer() * info.layer_stride;
    const GPUVAddr image_gpu_addr = config.Address() - layer_offset;
    // Surface model, stage 2: a single 2D texture of a surface that has a larger image is read as
    // that image's top-left part (texel (x, y) is the same texel in every size), instead of an
    // image of its own that copies from it. Bindings that can't take such views get the
    // texture's own image (ExactImageView).
    if constexpr (requires { runtime.surface_logical; }) {
        if (runtime.surface_logical && layer_offset == 0) {
            if (const ImageId group_id = FindSurfaceTextureImage(info, image_gpu_addr)) {
                ImageViewInfo view_info(config, 0);
                if (VideoCore::FrameDiag::Enabled() &&
                    !(IsSurfaceViewType(view_info.type) && view_info.range.base.level == 0 &&
                      view_info.range.extent.levels == 1)) {
                    static std::set<std::tuple<u32, u32, u32, u32, u32>> seen;
                    const std::tuple key{info.size.width, info.size.height,
                                         static_cast<u32>(view_info.type),
                                         static_cast<u32>(view_info.range.base.level),
                                         static_cast<u32>(view_info.range.extent.levels)};
                    if (seen.size() < 128 && seen.insert(key).second) {
                        LOG_INFO(HW_GPU,
                                 "Surface model: texture {} {}x{} not read as part of a larger "
                                 "image: view type {} levels {}+{} layers {}+{}",
                                 static_cast<u32>(info.format), info.size.width,
                                 info.size.height, static_cast<u32>(view_info.type),
                                 view_info.range.base.level, view_info.range.extent.levels,
                                 view_info.range.base.layer, view_info.range.extent.layers);
                    }
                }
                if (IsSurfaceViewType(view_info.type) && view_info.range.base.level == 0 &&
                    view_info.range.extent.levels == 1) {
                    view_info.logical_size = info.size.width | (info.size.height << 16);
                    const ImageViewId view_id = FindOrEmplaceImageView(group_id, view_info);
                    ImageViewBase& view = slot_image_views[view_id];
                    if (!view.logical_source) {
                        ImageViewInfo own_view = view_info;
                        own_view.logical_size = 0;
                        view.logical_source =
                            std::make_shared<const std::pair<ImageInfo, ImageViewInfo>>(info,
                                                                                         own_view);
                    }
                    view.flags |= ImageViewFlagBits::Strong | ImageViewFlagBits::SurfaceOwn;
                    slot_images[group_id].flags |= ImageFlagBits::Strong;
                    return view_id;
                }
            }
        }
    }
    if constexpr (requires { runtime.surface_logical; }) {
        if (runtime.surface_logical && VideoCore::FrameDiag::Enabled() && layer_offset == 0 &&
            info.type == ImageType::e2D && info.size.width >= 256 && info.size.height >= 256) {
            LogSurfaceTextureDecline(info, image_gpu_addr);
        }
    }
    creating_view_levels_first = config.res_min_mip_level;
    creating_view_levels_end = config.res_max_mip_level + 1;
    const ImageId image_id = FindOrInsertImage(info, image_gpu_addr);
    creating_view_levels_first = 0;
    creating_view_levels_end = ~0U;
    if (!image_id) {
        return NULL_IMAGE_VIEW_ID;
    }
    ImageBase& image = slot_images[image_id];
    const SubresourceBase base = image.TryFindBase(config.Address()).value();
    ASSERT(base.level == 0);
    const ImageViewInfo view_info(config, base.layer);
    image.header_levels_first =
        (std::min)(image.header_levels_first, static_cast<u8>(view_info.range.base.level));
    image.header_levels_end = (std::max)(
        image.header_levels_end,
        static_cast<u8>(view_info.range.base.level + view_info.range.extent.levels));
    // Before any draw uses the view: the levels it samples must be the guest's.
    VerifyBcnLevels(slot_images[image_id], view_info.range.base.level,
                    view_info.range.base.level + view_info.range.extent.levels);
    const ImageViewId image_view_id = FindOrEmplaceImageView(image_id, view_info);
    ImageViewBase& image_view = slot_image_views[image_view_id];
    image_view.flags |= ImageViewFlagBits::Strong;
    image.flags |= ImageFlagBits::Strong;
    if constexpr (requires { runtime.surface_logical; }) {
        // Only views the logical path could take (else they'd be dropped and made again).
        if (runtime.surface_logical && layer_offset == 0 && IsSurfaceShape(image.info) &&
            image.info.num_samples == 1 && image.gpu_addr == image_gpu_addr &&
            IsSurfaceViewType(view_info.type) && view_info.range.base.level == 0 &&
            view_info.range.extent.levels == 1) {
            image_view.flags |= ImageViewFlagBits::SurfaceOwn;
        }
    }
    return image_view_id;
}

template <class P>
ImageId TextureCache<P>::FindOrInsertImage(const ImageInfo& info, GPUVAddr gpu_addr,
                                           RelaxedOptions options) {
    if (const ImageId image_id = FindImage(info, gpu_addr, options); image_id) {
        return image_id;
    }
    return InsertImage(info, gpu_addr, options);
}

template <class P>
ImageId TextureCache<P>::FindImage(const ImageInfo& info, GPUVAddr gpu_addr,
                                   RelaxedOptions options) {
    std::optional<DAddr> cpu_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    if (!cpu_addr) {
        cpu_addr = gpu_memory->GpuToCpuAddress(gpu_addr, CalculateGuestSizeInBytes(info));
        if (!cpu_addr) {
            return ImageId{};
        }
    }
    const bool broken_views =
        runtime.HasBrokenTextureViewFormats() || True(options & RelaxedOptions::ForceBrokenViews);
    const bool native_bgr = runtime.HasNativeBgr();
    const bool flexible_formats = True(options & RelaxedOptions::Format);
    ImageId image_id{};
    boost::container::small_vector<ImageId, 8> image_ids;
    const auto lambda = [&](ImageId existing_image_id, ImageBase& existing_image) {
        if (True(existing_image.flags & ImageFlagBits::Remapped)) {
            return false;
        }
        if (info.type == ImageType::Linear || existing_image.info.type == ImageType::Linear)
            [[unlikely]] {
            const bool strict_size = False(options & RelaxedOptions::Size) &&
                                     True(existing_image.flags & ImageFlagBits::Strong);
            const ImageInfo& existing = existing_image.info;
            if (existing_image.gpu_addr == gpu_addr && existing.type == info.type &&
                existing.pitch == info.pitch &&
                IsPitchLinearSameSize(existing, info, strict_size) &&
                IsViewCompatible(existing.format, info.format, broken_views, native_bgr)) {
                image_id = existing_image_id;
                image_ids.push_back(existing_image_id);
                return !flexible_formats && existing.format == info.format;
            }
        } else if (IsSubresource(info, existing_image, gpu_addr, options, broken_views,
                                 native_bgr)) {
            image_id = existing_image_id;
            image_ids.push_back(existing_image_id);
            return !flexible_formats && existing_image.info.format == info.format;
        }
        return false;
    };
    ForEachImageInRegion(*cpu_addr, CalculateGuestSizeInBytes(info), lambda);
    if (image_ids.size() <= 1) [[likely]] {
        return image_id;
    }
    auto image_ids_compare = [this](ImageId a, ImageId b) {
        auto& image_a = slot_images[a];
        auto& image_b = slot_images[b];
        return image_a.modification_tick < image_b.modification_tick;
    };
    return *std::ranges::max_element(image_ids, image_ids_compare);
}

template <class P>
bool TextureCache<P>::ImageCanRescale(ImageBase& image) {
    if (!image.info.rescaleable) {
        return false;
    }
    if (Settings::values.resolution_info.downscale && !image.info.downscaleable) {
        return false;
    }
    if (True(image.flags & (ImageFlagBits::Rescaled | ImageFlagBits::CheckingRescalable))) {
        return true;
    }
    if (True(image.flags & ImageFlagBits::IsRescalable)) {
        return true;
    }
    image.flags |= ImageFlagBits::CheckingRescalable;
    for (const auto& alias : image.aliased_images) {
        Image& other_image = slot_images[alias.id];
        if (!ImageCanRescale(other_image)) {
            image.flags &= ~ImageFlagBits::CheckingRescalable;
            return false;
        }
    }
    image.flags &= ~ImageFlagBits::CheckingRescalable;
    image.flags |= ImageFlagBits::IsRescalable;
    return true;
}

template <class P>
void TextureCache<P>::InvalidateScale(Image& image) {
    if (image.scale_tick <= frame_tick) {
        image.scale_tick = frame_tick + 1;
    }
    const std::span<const ImageViewId> image_view_ids = image.image_view_ids;
    auto& dirty = maxwell3d->dirty.flags;
    dirty[Dirty::RenderTargets] = true;
    dirty[Dirty::ZetaBuffer] = true;
    for (size_t rt = 0; rt < NUM_RT; ++rt) {
        dirty[Dirty::ColorBuffer0 + rt] = true;
    }
    for (const ImageViewId image_view_id : image_view_ids) {
        std::ranges::replace(render_targets.color_buffer_ids, image_view_id, ImageViewId{});
        if (render_targets.depth_buffer_id == image_view_id) {
            render_targets.depth_buffer_id = ImageViewId{};
        }
    }
    RemoveImageViewReferences(image_view_ids);
    RemoveFramebuffers(image_view_ids);
    // Texture headers that resolved to its views are resolved again before a draw reads them
    // (the GPU texture table must not keep the views' slots).
    ImageNeedsCheck(image);
    for (const ImageViewId image_view_id : image_view_ids) {
        if constexpr (requires { runtime.gpu_table; }) {
            if (runtime.gpu_table) {
                runtime.TableReleaseView(image_view_id);
            }
        }
        sentenced_image_view.Push(std::move(slot_image_views[image_view_id]));
        slot_image_views.erase(image_view_id);
    }
    image.image_view_ids.clear();
    image.image_view_infos.clear();
    for (size_t c : active_channel_ids) {
        auto& channel_info = channel_storage[c];

        channel_info.graphics_image_table.Invalidate();
        channel_info.compute_image_table.Invalidate();
    }
    table_diag.table_invalidations += table_diag.enabled;
    has_deleted_images = true;
}

template <class P>
u64 TextureCache<P>::GetScaledImageSizeBytes(const ImageBase& image) {
    const u64 scale_up = static_cast<u64>(Settings::values.resolution_info.up_scale *
                                          Settings::values.resolution_info.up_scale);
    const u64 down_shift = static_cast<u64>(Settings::values.resolution_info.down_shift +
                                            Settings::values.resolution_info.down_shift);
    const u64 image_size_bytes =
        static_cast<u64>((std::max)(image.guest_size_bytes, image.unswizzled_size_bytes));
    const u64 tentative_size = (image_size_bytes * scale_up) >> down_shift;
    const u64 fitted_size = Common::AlignUp(tentative_size, 1024);
    return fitted_size;
}

template <class P>
void TextureCache<P>::QueueAsyncDecode(Image& image, ImageId image_id) {
    UNIMPLEMENTED_IF(False(image.flags & ImageFlagBits::Converted));
    LOG_INFO(HW_GPU, "Queuing async texture decode");

    image.flags |= ImageFlagBits::IsDecoding;
    auto decode = std::make_unique<AsyncDecodeContext>();
    auto* decode_ptr = decode.get();
    decode->image_id = image_id;
    async_decodes.push_back(std::move(decode));

    std::vector<u8> local_unswizzle_data_buffer(image.unswizzled_size_bytes, 0);
    Tegra::Memory::GpuGuestMemory<u8, Tegra::Memory::GuestMemoryFlags::UnsafeRead> swizzle_data(*gpu_memory, image.gpu_addr, image.guest_size_bytes, &swizzle_data_buffer);
    auto copies = UnswizzleImage(*gpu_memory, image.gpu_addr, image.info, swizzle_data, local_unswizzle_data_buffer);
    const size_t out_size = MapSizeBytes(image);

    auto func = [out_size, copies, info = image.info,
                 input = std::move(local_unswizzle_data_buffer),
                 async_decode = decode_ptr]() mutable {
        async_decode->decoded_data.resize_destructive(out_size);
        std::span copies_span{copies.data(), copies.size()};
        ConvertImage(input, info, async_decode->decoded_data, copies_span);

        // TODO: Do we need this lock?
        std::unique_lock lock{async_decode->mutex};
        async_decode->copies = std::move(copies);
        async_decode->complete = true;
    };
    texture_decode_worker.QueueWork(std::move(func));
}

template <class P>
void TextureCache<P>::QueueAsyncUnswizzle(Image& image, ImageId image_id) {
    if (True(image.flags & ImageFlagBits::IsDecoding)) {
        return;
    }

    image.flags |= ImageFlagBits::IsDecoding;

    unswizzle_queue.push_back({
        .image_id = image_id,
        .info = image.info
    });
}

template <class P>
void TextureCache<P>::TickAsyncDecode() {
    bool has_uploads{};
    auto i = async_decodes.begin();
    while (i != async_decodes.end()) {
        auto* async_decode = i->get();
        std::unique_lock lock{async_decode->mutex};
        if (!async_decode->complete) {
            ++i;
            continue;
        }
        Image& image = slot_images[async_decode->image_id];
        auto staging = runtime.UploadStagingBuffer(MapSizeBytes(image));
        std::memcpy(staging.mapped_span.data(), async_decode->decoded_data.data(),
                    async_decode->decoded_data.size());
        image.UploadMemory(staging, async_decode->copies);
        image.flags &= ~ImageFlagBits::IsDecoding;
        has_uploads = true;
        i = async_decodes.erase(i);
    }
    if (has_uploads) {
        runtime.InsertUploadMemoryBarrier();
    }
}

template <class P>
void TextureCache<P>::TickAsyncUnswizzle() {
    if (unswizzle_queue.empty()) {
        return;
    }

    if(current_unswizzle_frame > 0) {
        current_unswizzle_frame--;
        return;
    }

    PendingUnswizzle& task = unswizzle_queue.front();
    Image& image = slot_images[task.image_id];

    if (!task.initialized) {
        task.total_size = MapSizeBytes(image);
        task.staging_buffer = runtime.UploadStagingBuffer(task.total_size, true);

        const auto& info = image.info;
        const u32 bytes_per_block = BytesPerBlock(info.format);
        const u32 width_blocks = Common::DivCeil(info.size.width, 4u);
        const u32 height_blocks = Common::DivCeil(info.size.height, 4u);

        const u32 stride = width_blocks * bytes_per_block;
        const u32 aligned_height = height_blocks;
        task.bytes_per_slice = static_cast<size_t>(stride) * aligned_height;
        task.last_submitted_offset = 0;
        task.initialized = true;
    }

    // Read data
    if (task.current_offset < task.total_size) {
        const size_t remaining = task.total_size - task.current_offset;

        size_t copy_amount = (std::min)(swizzle_chunk_size, remaining);

        if (remaining > swizzle_chunk_size) {
            copy_amount = (copy_amount / task.bytes_per_slice) * task.bytes_per_slice;
            if (copy_amount == 0) copy_amount = task.bytes_per_slice;
        }

        gpu_memory->ReadBlock(image.gpu_addr + task.current_offset,
                              task.staging_buffer.mapped_span.data() + task.current_offset,
                              copy_amount);
        task.current_offset += copy_amount;
    }

    const bool is_final_batch = task.current_offset >= task.total_size;
    const size_t bytes_ready = task.current_offset - task.last_submitted_offset;
    const u32 complete_slices = static_cast<u32>(bytes_ready / task.bytes_per_slice);

    if (complete_slices >= swizzle_slices_per_batch || (is_final_batch && complete_slices > 0)) {
        const u32 z_start = static_cast<u32>(task.last_submitted_offset / task.bytes_per_slice);
        const u32 slices_to_process = (std::min)(complete_slices, swizzle_slices_per_batch);
        const u32 z_count = (std::min)(slices_to_process, image.info.size.depth - z_start);

        if (z_count > 0) {
            const auto uploads = FullUploadSwizzles(task.info);
            NoteWriteRecorded(image, "async decode");
            runtime.AccelerateImageUpload(image, task.staging_buffer, uploads, z_start, z_count);
            task.last_submitted_offset += (static_cast<size_t>(z_count) * task.bytes_per_slice);
        }
    }

    // Check if complete
    const u32 slices_submitted = static_cast<u32>(task.last_submitted_offset / task.bytes_per_slice);
    const bool all_slices_submitted = slices_submitted >= image.info.size.depth;

    if (is_final_batch && all_slices_submitted) {
        runtime.FreeDeferredStagingBuffer(task.staging_buffer);
        image.flags &= ~ImageFlagBits::IsDecoding;
        unswizzle_queue.pop_front();

        // Wait 4 frames to process the next entry
        current_unswizzle_frame = 4u;
    }
}

template <class P>
bool TextureCache<P>::ScaleUp(Image& image, bool ignore_contents) {
    const bool has_copy = image.HasScaled();
    const bool rescaled = image.ScaleUp(ignore_contents);
    if (!has_copy && image.HasScaled()) {
        total_used_memory += GetScaledImageSizeBytes(image);
    }
    if (!rescaled) {
        return false;
    }
    InvalidateScale(image);
    return true;
}

template <class P>
bool TextureCache<P>::ScaleDown(Image& image) {
    const bool rescaled = image.ScaleDown();
    if (!rescaled) {
        return false;
    }
    InvalidateScale(image);
    return true;
}

template <class P>
ImageId TextureCache<P>::InsertImage(const ImageInfo& info, GPUVAddr gpu_addr,
                                     RelaxedOptions options) {
    std::optional<DAddr> cpu_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    if (!cpu_addr) {
        const auto size = CalculateGuestSizeInBytes(info);
        cpu_addr = gpu_memory->GpuToCpuAddress(gpu_addr, size);
        if (!cpu_addr) {
            const DAddr fake_addr = ~(1ULL << 40ULL) + virtual_invalid_space;
            virtual_invalid_space += Common::AlignUp(size, 32);
            cpu_addr = std::optional<DAddr>(fake_addr);
        }
    }
    ASSERT_MSG(cpu_addr, "Tried to insert an image to an invalid gpu_addr={:#x}", gpu_addr);
    const ImageId image_id = JoinImages(info, gpu_addr, *cpu_addr);
    const Image& image = slot_images[image_id];
    // Using "image.gpu_addr" instead of "gpu_addr" is important because it might be different
    const auto [it, is_new] = image_allocs_table.try_emplace(image.gpu_addr);
    if (is_new) {
        it->second = slot_image_allocs.insert();
    }
    slot_image_allocs[it->second].images.push_back(image_id);
    return image_id;
}

template <class P>
ImageId TextureCache<P>::JoinImages(const ImageInfo& info, GPUVAddr gpu_addr, DAddr cpu_addr) {
    VideoCore::FrameDiag::ScopedTimer join_timer{VideoCore::FrameDiag::Counter::JoinImagesUs};
    ImageInfo new_info = info;
    const size_t size_bytes = CalculateGuestSizeInBytes(new_info);
    const bool broken_views = runtime.HasBrokenTextureViewFormats();
    const bool native_bgr = runtime.HasNativeBgr();
    join_overlap_ids.clear();
    join_overlaps_found.clear();
    join_left_aliased_ids.clear();
    join_right_aliased_ids.clear();
    join_ignore_textures.clear();
    join_bad_overlap_ids.clear();
    join_copies_to_do.clear();
    join_alias_indices.clear();
    const bool this_is_linear = info.type == ImageType::Linear;
    const auto region_check = [&](ImageId overlap_id, ImageBase& overlap) {
        if (True(overlap.flags & ImageFlagBits::Remapped)) {
            join_ignore_textures.insert(overlap_id);
            return;
        }
        const bool overlap_is_linear = overlap.info.type == ImageType::Linear;
        if (this_is_linear != overlap_is_linear) {
            return;
        }
        if (this_is_linear && overlap_is_linear) {
            if (info.pitch == overlap.info.pitch && gpu_addr == overlap.gpu_addr) {
                // Alias linear images with the same pitch
                join_left_aliased_ids.push_back(overlap_id);
            }
            return;
        }
        join_overlaps_found.insert(overlap_id);
        constexpr bool strict_size = true;
        const std::optional<OverlapResult> solution = ResolveOverlap(
            new_info, gpu_addr, cpu_addr, overlap, strict_size, broken_views, native_bgr);
        if (solution) {
            gpu_addr = solution->gpu_addr;
            cpu_addr = solution->cpu_addr;
            new_info.resources = solution->resources;
            join_overlap_ids.push_back(overlap_id);
            join_copies_to_do.emplace_back(JoinCopy{false, overlap_id});
            return;
        }
        constexpr auto options = RelaxedOptions::Size | RelaxedOptions::Format;
        const ImageBase new_image_base(new_info, gpu_addr, cpu_addr);
        if (IsSubresource(new_info, overlap, gpu_addr, options, broken_views, native_bgr)) {
            join_left_aliased_ids.push_back(overlap_id);
            overlap.flags |= ImageFlagBits::Alias;
            join_copies_to_do.emplace_back(JoinCopy{true, overlap_id});
        } else if (IsSubresource(overlap.info, new_image_base, overlap.gpu_addr, options,
                                 broken_views, native_bgr)) {
            join_right_aliased_ids.push_back(overlap_id);
            overlap.flags |= ImageFlagBits::Alias;
            join_copies_to_do.emplace_back(JoinCopy{true, overlap_id});
        } else if (IsSameSurface(new_image_base, overlap)) {
            // Another size of the same surface (EDEN_SURFACE_MODEL): aliased texel for texel, so
            // a size drawn into the surface's largest image is read by the others.
            join_left_aliased_ids.push_back(overlap_id);
            overlap.flags |= ImageFlagBits::Alias;
            join_copies_to_do.emplace_back(JoinCopy{true, overlap_id});
        } else {
            join_bad_overlap_ids.push_back(overlap_id);
        }
    };
    ForEachImageInRegion(cpu_addr, size_bytes, region_check);
    const auto region_check_gpu = [&](ImageId overlap_id, ImageBase& overlap) {
        if (!join_overlaps_found.contains(overlap_id)) {
            if (True(overlap.flags & ImageFlagBits::Remapped)) {
                join_ignore_textures.insert(overlap_id);
            }
            if (overlap.gpu_addr == gpu_addr && overlap.guest_size_bytes == size_bytes) {
                join_ignore_textures.insert(overlap_id);
            }
        }
    };
    ForEachSparseImageInRegion(channel_state->gpu_memory.GetID(), gpu_addr, size_bytes,
                               region_check_gpu);

    bool can_rescale = info.rescaleable;
    bool any_rescaled = false;
    for (const auto& copy : join_copies_to_do) {
        if (!can_rescale) {
            break;
        }
        Image& sibling = slot_images[copy.id];
        can_rescale &= ImageCanRescale(sibling);
        any_rescaled |= True(sibling.flags & ImageFlagBits::Rescaled);
    }

    can_rescale &= any_rescaled;

    if (can_rescale) {
        for (const auto& copy : join_copies_to_do) {
            Image& sibling = slot_images[copy.id];
            ScaleUp(sibling);
        }
    } else {
        for (const auto& copy : join_copies_to_do) {
            Image& sibling = slot_images[copy.id];
            ScaleDown(sibling);
        }
    }

    BcnCreation bcn_creation;
    if constexpr (requires { runtime.pending_bcn; }) {
        bcn_creation = FindBcnReplacement(new_info, gpu_addr);
        runtime.pending_bcn = bcn_creation.entry.get();
    }
    bool uncompressed = false;
    if constexpr (requires { runtime.pending_uncompressed; }) {
        uncompressed = uncompressed_surfaces.contains(SurfaceKey(gpu_addr, new_info.format));
        runtime.pending_uncompressed = uncompressed;
    }
    const ImageId new_image_id = [&] {
        VideoCore::FrameDiag::ScopedTimer alloc{VideoCore::FrameDiag::Counter::ImageAllocUs};
        return slot_images.insert(runtime, new_info, gpu_addr, cpu_addr);
    }();
    if constexpr (requires { runtime.pending_uncompressed; }) {
        runtime.pending_uncompressed = false;
    }
    Image& new_image = slot_images[new_image_id];
    // Already uncompressed: nothing to replace when a draw samples it while it's bound.
    new_image.read_while_attached = uncompressed;
    new_image.serial = ++next_image_serial;
    if (image_serials.size() <= new_image_id.index) {
        image_serials.resize(new_image_id.index + 1);
    }
    image_serials[new_image_id.index] = new_image.serial;
    new_image.slot_index = new_image_id.index;
    if (image_states.size() <= new_image_id.index) {
        image_states.resize(new_image_id.index + 1);
    }
    image_states[new_image_id.index] = ImageState{};
    VideoCore::VicDiag::ImageEvent("create", new_image);
    if constexpr (requires { runtime.pending_bcn; }) {
        runtime.pending_bcn = nullptr;
        if (bcn_creation.entry && True(new_image.flags & ImageFlagBits::BcnCached)) {
            new_image.bcn = std::move(bcn_creation.entry);
            new_image.bcn_levels = std::move(bcn_creation.level_states);
            new_image.bcn_verified_first = bcn_creation.verified_first;
            new_image.bcn_verified_end = bcn_creation.verified_end;
        }
    }

    new_image.allocation_tick = frame_tick;

    if (!gpu_memory->IsContinuousRange(new_image.gpu_addr, new_image.guest_size_bytes) &&
        new_info.is_sparse) {
        new_image.flags |= ImageFlagBits::Sparse;
    }

    for (const ImageId overlap_id : join_ignore_textures) {
        Image& overlap = slot_images[overlap_id];
        if (True(overlap.flags & ImageFlagBits::GpuModified)) {
            if (VideoCore::FrameDiag::Enabled()) {
                // Its GPU-written data is lost: a suspect for rare glitches (the light probe orbs).
                const std::string what = std::format(
                    "GPU-written {} {}x{}x{} levels {} at 0x{:x} dropped ({}) under a new {} {}x{} "
                    "at 0x{:x}",
                    overlap.info.format, overlap.info.size.width, overlap.info.size.height,
                    overlap.info.size.depth, overlap.info.resources.levels, overlap.gpu_addr,
                    True(overlap.flags & ImageFlagBits::Remapped) ? "remapped" : "other backing",
                    new_info.format, new_info.size.width, new_info.size.height, gpu_addr);
                LOG_WARNING(HW_GPU, "{}", what);
                VideoCore::FrameDiag::RequestCapture(what);
            }
            UNIMPLEMENTED();
        }
        if (True(overlap.flags & ImageFlagBits::Tracked)) {
            UntrackImage(overlap, overlap_id);
        }
        UnregisterImage(overlap_id);
        DeleteImage(overlap_id);
    }

    // The guest data is uploaded on first use (PrepareImage), not now: a first use that overwrites
    // the whole image (a full clear) doesn't need it, and an image never used costs nothing.
    // Images built from others upload now, before the others' GPU data is copied in; sparse and
    // BCn images keep their own upload paths.
    const bool upload_now = !join_copies_to_do.empty() || !join_left_aliased_ids.empty() ||
                            !join_right_aliased_ids.empty() ||
                            True(new_image.flags & ImageFlagBits::Sparse) || new_image.bcn;

    std::ranges::sort(join_copies_to_do, [this](const JoinCopy& lhs, const JoinCopy& rhs) {
        const ImageBase& lhs_image = slot_images[lhs.id];
        const ImageBase& rhs_image = slot_images[rhs.id];
        return lhs_image.modification_tick < rhs_image.modification_tick;
    });

    ImageBase& new_image_base = new_image;
    for (const ImageId aliased_id : join_right_aliased_ids) {
        ImageBase& aliased = slot_images[aliased_id];
        size_t alias_index = new_image_base.aliased_images.size();
        if (!AddImageAlias(new_image_base, aliased, new_image_id, aliased_id)) {
            continue;
        }
        join_alias_indices.emplace(aliased_id, alias_index);
        // It has a new alias, which its next read may need to copy from.
        ImageNeedsCheck(aliased);
        new_image.flags |= ImageFlagBits::Alias;
    }
    for (const ImageId aliased_id : join_left_aliased_ids) {
        ImageBase& aliased = slot_images[aliased_id];
        size_t alias_index = new_image_base.aliased_images.size();
        if (!AddImageAlias(aliased, new_image_base, aliased_id, new_image_id,
                           IsSameSurface(aliased, new_image_base))) {
            continue;
        }
        join_alias_indices.emplace(aliased_id, alias_index);
        // It has a new alias, which its next read may need to copy from.
        ImageNeedsCheck(aliased);
        new_image.flags |= ImageFlagBits::Alias;
    }
    for (const ImageId aliased_id : join_bad_overlap_ids) {
        ImageBase& aliased = slot_images[aliased_id];
        aliased.overlapping_images.push_back(new_image_id);
        new_image.overlapping_images.push_back(aliased_id);
        if (aliased.info.resources.levels == 1 && aliased.info.block.depth == 0 &&
            aliased.overlapping_images.size() > 1) {
            aliased.flags |= ImageFlagBits::BadOverlap;
        }
        if (new_image.info.resources.levels == 1 && new_image.info.block.depth == 0 &&
            new_image.overlapping_images.size() > 1) {
            new_image.flags |= ImageFlagBits::BadOverlap;
        }
    }

    // The copies run oldest first: one from an alias that covers the whole image makes the
    // upload and the copies before it invisible, so they are skipped (dynamic resolution: a new
    // size would otherwise upload guest memory and copy from every older size, all overwritten).
    size_t first_copy = 0;
    bool covered = false;
    for (size_t i = join_copies_to_do.size(); i-- > 0;) {
        const JoinCopy& copy_object = join_copies_to_do[i];
        if (!copy_object.is_alias) {
            continue;
        }
        const Image& overlap = slot_images[copy_object.id];
        const auto alias_pointer = join_alias_indices.find(copy_object.id);
        if (overlap.IsSafeGpuCopy() && overlap.info.num_samples == new_image.info.num_samples &&
            alias_pointer != join_alias_indices.end() &&
            AliasCopyCovers(new_image, new_image.aliased_images[alias_pointer->second])) {
            first_copy = i;
            covered = true;
            break;
        }
    }
    if (upload_now) {
        // What the alias copies below write (from first_copy on).
        std::vector<TexelRect> covered_rects;
        for (size_t i = first_copy; i < join_copies_to_do.size(); ++i) {
            const JoinCopy& copy_object = join_copies_to_do[i];
            const Image& overlap = slot_images[copy_object.id];
            const auto alias_pointer = join_alias_indices.find(copy_object.id);
            if (copy_object.is_alias && overlap.IsSafeGpuCopy() &&
                overlap.info.num_samples == new_image.info.num_samples &&
                alias_pointer != join_alias_indices.end()) {
                AddAliasCopyRects(new_image, new_image.aliased_images[alias_pointer->second],
                                  covered_rects);
            }
        }
        RefreshContents(new_image, new_image_id, covered_rects);
    }
    if (can_rescale) {
        ScaleUp(new_image, !upload_now || covered);
    } else {
        ScaleDown(new_image);
    }
    VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::AliasCopiesSkipped, first_copy);

    for (size_t copy_index = 0; copy_index < join_copies_to_do.size(); ++copy_index) {
        const JoinCopy& copy_object = join_copies_to_do[copy_index];
        const bool overwritten = copy_index < first_copy;
        Image& overlap = slot_images[copy_object.id];
        if (copy_object.is_alias) {
            if (overwritten) {
                continue;
            }
            if (!overlap.IsSafeGpuCopy()) {
                continue;
            }
            if (overlap.info.num_samples != new_image.info.num_samples) {
                continue;
            }
            const auto alias_pointer = join_alias_indices.find(copy_object.id);
            if (alias_pointer == join_alias_indices.end()) {
                continue;
            }
            const AliasedImage& aliased = new_image.aliased_images[alias_pointer->second];
            CopyImage(new_image_id, aliased.id, aliased.copies);
            new_image.modification_tick = overlap.modification_tick;
            continue;
        }
        if (True(overlap.flags & ImageFlagBits::GpuModified)) {
            new_image.flags |= ImageFlagBits::GpuModified;
            const auto& resolution = Settings::values.resolution_info;
            const SubresourceBase base = new_image.TryFindBase(overlap.gpu_addr).value();
            const u32 up_scale = can_rescale ? resolution.up_scale : 1;
            const u32 down_shift = can_rescale ? resolution.down_shift : 0;
            new_image.modification_tick = overlap.modification_tick;
            if (!overwritten) {
                auto copies =
                    MakeShrinkImageCopies(new_info, overlap.info, base, up_scale, down_shift);
                new_image.used_by_commands = true;
                overlap.used_by_commands = true;
                NoteWriteRecorded(new_image, "join copy");
                if (overlap.info.num_samples != new_image.info.num_samples) {
                    runtime.CopyImageMSAA(new_image, overlap, copies);
                } else {
                    runtime.CopyImage(new_image, overlap, copies);
                }
            }
        }
        if (True(overlap.flags & ImageFlagBits::Tracked)) {
            UntrackImage(overlap, copy_object.id);
        }
        UnregisterImage(copy_object.id);
        DeleteImage(copy_object.id);
    }

    VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::ImagesCreated);
    RegisterImage(new_image_id);
    return new_image_id;
}

template <class P>
bool TextureCache<P>::HasGpuModifiedData(ImageId image_id) const {
    // An alias drawn to more recently holds the surface's newest data, which is copied into this
    // image when it is prepared.
    const ImageBase& image = slot_images[image_id];
    if (True(image.flags & ImageFlagBits::GpuModified)) {
        return true;
    }
    return std::ranges::any_of(image.aliased_images, [&](const AliasedImage& alias) {
        const ImageBase& other = slot_images[alias.id];
        return True(other.flags & ImageFlagBits::GpuModified) &&
               other.modification_tick > image.modification_tick;
    });
}

template <class P>
bool TextureCache<P>::IsSurfaceGpuModified(const ImageInfo& info, GPUVAddr gpu_addr) {
    const std::optional<DAddr> cpu_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    return cpu_addr && IsRegionGpuModified(*cpu_addr, CalculateGuestSizeInBytes(info));
}

template <class P>
const ImageBase* TextureCache<P>::FormatHintImage(const ImageInfo& info, GPUVAddr gpu_addr) {
    const std::optional<DAddr> cpu_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    if (!cpu_addr) {
        return nullptr;
    }
    const ImageBase* hint = nullptr;
    ForEachImageInRegion(*cpu_addr, CalculateGuestSizeInBytes(info), [&](ImageId, ImageBase& image) {
        if (image.gpu_addr == gpu_addr &&
            BytesPerBlock(image.info.format) == BytesPerBlock(info.format) &&
            (!hint || image.modification_tick > hint->modification_tick)) {
            hint = &image;
        }
        return false;
    });
    return hint;
}

template <class P>
std::optional<typename TextureCache<P>::BlitImages> TextureCache<P>::GetBlitImages(
    const Tegra::Engines::Fermi2D::Surface& dst, const Tegra::Engines::Fermi2D::Surface& src,
    const Tegra::Engines::Fermi2D::Config& copy) {
    bool surface_blit_dst = false;

    constexpr auto FIND_OPTIONS = RelaxedOptions::Samples;
    const GPUVAddr dst_addr = dst.Address();
    const GPUVAddr src_addr = src.Address();
    ImageInfo dst_info(dst);
    ImageInfo src_info(src);
    const bool can_be_depth_blit =
        dst_info.format == src_info.format && copy.filter == Tegra::Engines::Fermi2D::Filter::Point;
    ImageId dst_id;
    ImageId src_id;
    RelaxedOptions try_options = FIND_OPTIONS;
    if (can_be_depth_blit) {
        try_options |= RelaxedOptions::Format;
    }
    do {
        has_deleted_images = false;
        src_id = FindImage(src_info, src_addr, try_options);
        dst_id = FindImage(dst_info, dst_addr, try_options);
        // A blit that writes only inside a smaller image of the destination's layout (dynamic
        // resolution: the 2D engine describes the padded surface) writes into that image, as a
        // render target does: nothing outside it is written, so nothing is lost, and the two
        // need no copies between them.
        if (dst_info.num_samples == 1 && copy.dst_x0 >= 0 && copy.dst_y0 >= 0 &&
            copy.dst_x1 > copy.dst_x0 && copy.dst_y1 > copy.dst_y0) {
            if (const ImageId stand_in =
                    FindSameLayoutImage(dst_info, dst_addr, static_cast<u32>(copy.dst_x1),
                                        static_cast<u32>(copy.dst_y1), "2D blit")) {
                dst_id = stand_in;
            }
        }
        // Likewise a blit that reads only inside a smaller image of the source's layout reads it,
        // when that image holds the newest data (else the larger one is read, as before).
        if (src_info.num_samples == 1 && copy.src_x0 >= 0 && copy.src_y0 >= 0 &&
            copy.src_x1 > copy.src_x0 && copy.src_y1 > copy.src_y0) {
            // A filtered read at the rectangle's edge also reads the next texel.
            const u32 margin = copy.filter == Tegra::Engines::Fermi2D::Filter::Point ? 0 : 1;
            if (const ImageId stand_in = FindSameLayoutImage(
                    src_info, src_addr, static_cast<u32>(copy.src_x1) + margin,
                    static_cast<u32>(copy.src_y1) + margin, "2D blit source");
                stand_in && (!src_id || slot_images[stand_in].modification_tick >=
                                            slot_images[src_id].modification_tick)) {
                src_id = stand_in;
            }
        }
        if (!copy.must_accelerate) {
            // The copy is left to the CPU only when guest memory is current. Without an image of
            // the surface's exact size, any image in its memory may hold newer data (a render
            // target drawn into a same-layout image, other sizes): the blit then runs on the GPU
            // with images created for it.
            const bool src_gpu =
                src_id ? HasGpuModifiedData(src_id) : IsSurfaceGpuModified(src_info, src_addr);
            const bool dst_gpu =
                dst_id ? HasGpuModifiedData(dst_id) : IsSurfaceGpuModified(dst_info, dst_addr);
            if (!src_gpu && !dst_gpu) {
                return std::nullopt;
            }
        }
        const ImageBase* const src_image = src_id ? &slot_images[src_id] : nullptr;
        if (src_image && src_image->info.num_samples > 1) {
            RelaxedOptions find_options{FIND_OPTIONS | RelaxedOptions::ForceBrokenViews};
            src_id = FindOrInsertImage(src_info, src_addr, find_options);
            dst_id = FindOrInsertImage(dst_info, dst_addr, find_options);
            if (has_deleted_images) {
                continue;
            }
            break;
        }
        if (can_be_depth_blit) {
            const ImageBase* const dst_image = dst_id ? &slot_images[dst_id] : nullptr;
            // A surface without an image of its exact size takes its format from the newest
            // image at its address (the 2D engine describes depth buffers as color).
            DeduceBlitImages(dst_info, src_info,
                             dst_image ? dst_image : FormatHintImage(dst_info, dst_addr),
                             src_image ? src_image : FormatHintImage(src_info, src_addr));
            if (GetFormatType(dst_info.format) != GetFormatType(src_info.format)) {
                continue;
            }
        }
        // After the formats are known (the 2D engine describes depth buffers as color).
        // Surface model: the 2D engine reads and writes the surface's largest image as render
        // targets and textures do, where that is exact. A write changes only its rectangle. A
        // read is exact when it reads nothing past the surface's own size: unfiltered (point or
        // 1:1), or filtered with the rectangle and the next texel inside the surface (the engine
        // clamps at the surface's edge, the larger image has texels there).
        if (IsSurfaceModelEnabled()) {
            const ImageId exact_src_id = src_id;
            const ImageId exact_dst_id = dst_id;
            if (dst_info.num_samples == 1 && copy.dst_x0 >= 0 && copy.dst_y0 >= 0 &&
                copy.dst_x1 > copy.dst_x0 && copy.dst_y1 > copy.dst_y0) {
                // Holding the whole destination surface: it records its layout for guest reads.
                if (const ImageId group = FindSurfaceBlitImage(
                        dst_info, dst_addr,
                        (std::max)(static_cast<u32>(copy.dst_x1), dst_info.size.width),
                        (std::max)(static_cast<u32>(copy.dst_y1), dst_info.size.height), false);
                    group && (!dst_id || slot_images[group].info.size.width *
                                                 u64{slot_images[group].info.size.height} >
                                             slot_images[dst_id].info.size.width *
                                                 u64{slot_images[dst_id].info.size.height})) {
                    dst_id = group;
                    surface_blit_dst = true;
                }
            }
            const bool same_scale = copy.src_x1 - copy.src_x0 == copy.dst_x1 - copy.dst_x0 &&
                                    copy.src_y1 - copy.src_y0 == copy.dst_y1 - copy.dst_y0;
            const bool unfiltered =
                copy.filter == Tegra::Engines::Fermi2D::Filter::Point || same_scale;
            const s64 margin = unfiltered ? 0 : 1;
            if (src_info.num_samples == 1 && copy.src_x0 >= 0 && copy.src_y0 >= 0 &&
                copy.src_x1 > copy.src_x0 && copy.src_y1 > copy.src_y0 &&
                (unfiltered || (copy.src_x1 + margin <= s64{src_info.size.width} &&
                                copy.src_y1 + margin <= s64{src_info.size.height}))) {
                if (const ImageId group = FindSurfaceBlitImage(
                        src_info, src_addr, static_cast<u32>(copy.src_x1 + margin),
                        static_cast<u32>(copy.src_y1 + margin), true);
                    group && (!src_id || slot_images[group].modification_tick >=
                                             slot_images[src_id].modification_tick)) {
                    src_id = group;
                }
            }
            if (VideoCore::FrameDiag::Enabled() &&
                (src_id != exact_src_id || dst_id != exact_dst_id)) {
                static std::map<std::string, u64> kinds;
                const auto size_of = [this](ImageId id) {
                    return id ? std::format("{}x{}", slot_images[id].info.size.width,
                                            slot_images[id].info.size.height)
                              : std::string{"none"};
                };
                const std::string key = std::format(
                    "src {} {}x{} rect {},{}-{},{} image {} -> {} | dst {} {}x{} rect {},{}-{},{} "
                    "image {} -> {} | filter {}",
                    static_cast<u32>(src_info.format), src_info.size.width, src_info.size.height,
                    copy.src_x0, copy.src_y0, copy.src_x1, copy.src_y1, size_of(exact_src_id),
                    size_of(src_id), static_cast<u32>(dst_info.format), dst_info.size.width,
                    dst_info.size.height, copy.dst_x0, copy.dst_y0, copy.dst_x1, copy.dst_y1,
                    size_of(exact_dst_id), size_of(dst_id), static_cast<u32>(copy.filter));
                const u64 count = ++kinds[key];
                if (kinds.size() < 256 && (count == 1 || count == 100 || count == 10000)) {
                    LOG_INFO(HW_GPU, "Surface model blit (x{}): {}", count, key);
                }
            }
            if (src_id == dst_id && exact_src_id != exact_dst_id) {
                // Two surfaces that share an image now: the blit's rectangles could overlap in
                // it. Their own images, as before.
                src_id = exact_src_id;
                dst_id = exact_dst_id;
                surface_blit_dst = false;
            }
        }
        if (!src_id) {
            src_id = InsertImage(src_info, src_addr, RelaxedOptions{});
        }
        if (!dst_id) {
            dst_id = InsertImage(dst_info, dst_addr, RelaxedOptions{});
        }
    } while (has_deleted_images);
    const ImageBase& src_image = slot_images[src_id];
    const ImageBase& dst_image = slot_images[dst_id];
    const bool native_bgr = runtime.HasNativeBgr();
    if (GetFormatType(dst_info.format) != GetFormatType(dst_image.info.format) ||
        GetFormatType(src_info.format) != GetFormatType(src_image.info.format) ||
        !VideoCore::Surface::IsViewCompatible(dst_info.format, dst_image.info.format, false,
                                              native_bgr) ||
        !VideoCore::Surface::IsViewCompatible(src_info.format, src_image.info.format, false,
                                              native_bgr)) {
        // Make sure the images match the expected format.
        do {
            has_deleted_images = false;
            src_id = FindOrInsertImage(src_info, src_addr, RelaxedOptions{});
            dst_id = FindOrInsertImage(dst_info, dst_addr, RelaxedOptions{});
        } while (has_deleted_images);
    }
    if (surface_blit_dst) {
        // Written in the destination surface's layout (guest reads of the memory get it), and
        // texture views decided on its smaller images are decided again.
        ImageBase& written = slot_images[dst_id];
        if (written.info.size.width != dst_info.size.width ||
            written.info.size.height != dst_info.size.height) {
            written.written_layout = dst_info;
        } else {
            written.written_layout.reset();
        }
        DropSurfaceOwnViews(dst_id);
    }
    return {BlitImages{
        .dst_id = dst_id,
        .src_id = src_id,
        .dst_format = dst_info.format,
        .src_format = src_info.format,
    }};
}

template <class P>
bool TextureCache<P>::IsSurfaceModelEnabled() const noexcept {
    const bool enabled = IsSurfaceModelActive();
    return enabled;
}

template <class P>
ImageId TextureCache<P>::FindSurfaceBlitImage(const ImageInfo& info, GPUVAddr gpu_addr,
                                              u32 width, u32 height, bool gpu_written) {
    // The largest image of the surface (same address, format, a single 2D level and layer) that
    // holds texels [0, width) x [0, height); for a read, one the GPU wrote.
    if (info.type != ImageType::e2D || info.resources.levels != 1 ||
        info.resources.layers != 1) {
        return ImageId{};
    }
    const std::optional<DAddr> cpu_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    if (!cpu_addr) {
        return ImageId{};
    }
    ImageId best_id{};
    ForEachImageInRegion(*cpu_addr, CalculateGuestSizeInBytes(info), [&](ImageId existing_id,
                                                                        ImageBase& existing) {
        const ImageInfo& e = existing.info;
        if (existing.gpu_addr != gpu_addr || True(existing.flags & ImageFlagBits::Remapped) ||
            True(existing.flags & ImageFlagBits::Sparse) || existing.bcn ||
            e.type != ImageType::e2D || e.resources.levels != 1 || e.resources.layers != 1 ||
            e.num_samples != 1 || !IsSameSurfaceFormat(e.format, info.format) ||
            e.size.width < width || e.size.height < height ||
            (gpu_written && !existing.IsSafeGpuCopy()) ||
            (info.rescaleable && !e.rescaleable) || (info.downscaleable && !e.downscaleable)) {
            return false;
        }
        if (best_id) {
            const ImageBase& best = slot_images[best_id];
            const u64 area = u64{e.size.width} * e.size.height;
            const u64 best_area = u64{best.info.size.width} * best.info.size.height;
            if (area < best_area ||
                (area == best_area && existing.modification_tick <= best.modification_tick)) {
                return false;
            }
        }
        best_id = existing_id;
        return false;
    });
    return best_id;
}

template <class P>
ImageId TextureCache<P>::FindSurfaceDmaImage(const ImageInfo& info, GPUVAddr gpu_addr,
                                             bool is_upload) {
    // Surface model: a surface without an image of its layout is held by a larger image of it
    // (render targets and blits write those). The copy engine copies raw bytes at texel offsets
    // from the top-left, so the newest written single-level 2D image there holding the surface's
    // rows (in bytes) and height has them at the same coordinates.
    if (info.type == ImageType::Linear || info.resources.levels != 1 ||
        info.resources.layers != 1) {
        return ImageId{};
    }
    const std::optional<DAddr> cpu_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    if (!cpu_addr) {
        return ImageId{};
    }
    // The copy engine describes surfaces in its own texel size (often bytes): compare rows in
    // bytes.
    const u64 row_bytes = u64{info.size.width} * VideoCore::Surface::BytesPerBlock(info.format);
    ImageId best_id{};
    ForEachImageInRegion(*cpu_addr, CalculateGuestSizeInBytes(info), [&](ImageId existing_id,
                                                                        ImageBase& existing) {
        const ImageInfo& e = existing.info;
        if (existing.gpu_addr != gpu_addr || True(existing.flags & ImageFlagBits::Remapped) ||
            True(existing.flags & ImageFlagBits::Sparse) || existing.bcn ||
            e.type != ImageType::e2D || e.resources.levels != 1 || e.resources.layers != 1 ||
            e.num_samples != 1 || VideoCore::Surface::DefaultBlockWidth(e.format) != 1 ||
            u64{e.size.width} * VideoCore::Surface::BytesPerBlock(e.format) < row_bytes ||
            row_bytes % VideoCore::Surface::BytesPerBlock(e.format) != 0 ||
            e.size.height < info.size.height ||
            (!is_upload && !existing.IsSafeGpuCopy())) {
            return false;
        }
        if (!best_id || existing.modification_tick > slot_images[best_id].modification_tick) {
            best_id = existing_id;
        }
        return false;
    });
    return best_id;
}

template <class P>
ImageId TextureCache<P>::FindDMAImage(const ImageInfo& info, GPUVAddr gpu_addr) {
    std::optional<DAddr> cpu_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    if (!cpu_addr) {
        cpu_addr = gpu_memory->GpuToCpuAddress(gpu_addr, CalculateGuestSizeInBytes(info));
        if (!cpu_addr) {
            return ImageId{};
        }
    }
    ImageId image_id{};
    boost::container::small_vector<ImageId, 8> image_ids;
    const auto lambda = [&](ImageId existing_image_id, ImageBase& existing_image) {
        if (True(existing_image.flags & ImageFlagBits::Remapped)) {
            return false;
        }
        if (info.type == ImageType::Linear || existing_image.info.type == ImageType::Linear)
            [[unlikely]] {
            const bool strict_size = True(existing_image.flags & ImageFlagBits::Strong);
            const ImageInfo& existing = existing_image.info;
            if (existing_image.gpu_addr == gpu_addr && existing.type == info.type &&
                existing.pitch == info.pitch &&
                IsPitchLinearSameSize(existing, info, strict_size) &&
                IsViewCompatible(existing.format, info.format, false, true)) {
                image_id = existing_image_id;
                image_ids.push_back(existing_image_id);
                return true;
            }
        } else if (IsSubCopy(info, existing_image, gpu_addr)) {
            image_id = existing_image_id;
            image_ids.push_back(existing_image_id);
            return true;
        }
        return false;
    };
    ForEachImageInRegion(*cpu_addr, CalculateGuestSizeInBytes(info), lambda);
    if (image_ids.size() <= 1) [[likely]] {
        return image_id;
    }
    auto image_ids_compare = [this](ImageId a, ImageId b) {
        auto& image_a = slot_images[a];
        auto& image_b = slot_images[b];
        return image_a.modification_tick < image_b.modification_tick;
    };
    return *std::ranges::max_element(image_ids, image_ids_compare);
}

template <class P>
std::pair<u32, u32> TextureCache<P>::PrepareDmaImage(ImageId dst_id, GPUVAddr base_addr,
                                                     bool mark_as_modified) {
    const auto& image = slot_images[dst_id];
    const auto base = image.TryFindBase(base_addr);
    PrepareImage(dst_id, mark_as_modified, false);
    const auto& new_image = slot_images[dst_id];
    lru_cache.Touch(new_image.lru_index, frame_tick);
    slot_images[dst_id].last_use_tick = frame_tick;
    return std::make_pair(base->level, base->layer);
}

template <class P>
SamplerId TextureCache<P>::FindSampler(const TSCEntry& config, bool compute) {
    if (std::ranges::all_of(config.raw, [](u64 value) { return value == 0; })) {
        return NULL_SAMPLER_ID;
    }
    const auto [pair, is_new] = channel_state->samplers.try_emplace(config);
    if (is_new) {
        pair->second = slot_samplers.insert(runtime, config);
    }
    return pair->second;
}

template <class P>
ImageViewId TextureCache<P>::FindColorBuffer(size_t index) {
    const auto& regs = maxwell3d->regs;
    if (index >= regs.rt_control.count) {
        return ImageViewId{};
    }
    const auto& rt = regs.rt[index];
    const GPUVAddr gpu_addr = rt.Address();
    if (gpu_addr == 0) {
        return ImageViewId{};
    }
    if (rt.format == Tegra::RenderTargetFormat::NONE) {
        return ImageViewId{};
    }
    const ImageInfo info(regs.rt[index], regs.anti_alias_samples_mode);
    return FindRenderTargetView(info, gpu_addr);
}

template <class P>
ImageViewId TextureCache<P>::FindDepthBuffer() {
    const auto& regs = maxwell3d->regs;
    if (!regs.zeta_enable) {
        return ImageViewId{};
    }
    const GPUVAddr gpu_addr = regs.zeta.Address();
    if (gpu_addr == 0) {
        return ImageViewId{};
    }
    // Target-independent rasterization: the depth buffer keeps the raster sample count while
    // the color targets use anti_alias_samples_mode.
    Tegra::Texture::MsaaMode zeta_msaa_mode = regs.anti_alias_samples_mode;
    if (regs.anti_alias_raster != Tegra::Engines::Maxwell3D::Regs::AntiAliasRaster::Mode1x1) {
        const auto raster_mode = static_cast<Tegra::Texture::MsaaMode>(regs.anti_alias_raster);
        bool use_raster = regs.tir_mode == Tegra::Engines::Maxwell3D::Regs::TIRMode::RasterNTargetM;
        if (!use_raster && regs.anti_alias_samples_mode == Tegra::Texture::MsaaMode::Msaa1x1) {
            // Clears can be issued before tir_mode is enabled. Only a depth buffer sized for the
            // raster samples relative to the color target is treated as multisampled, otherwise
            // it ping-pongs between a 1x and a multisampled image every frame.
            const auto& rt0 = regs.rt[0];
            use_raster = rt0.Address() != 0 && rt0.format != Tegra::RenderTargetFormat::NONE &&
                         regs.zeta_size.width == rt0.width * NumSamplesX(raster_mode) &&
                         regs.zeta_size.height == rt0.height * NumSamplesY(raster_mode);
        }
        if (use_raster) {
            zeta_msaa_mode = raster_mode;
        }
    }
    const ImageInfo info(regs.zeta, regs.zeta_size, zeta_msaa_mode);
    return FindRenderTargetView(info, gpu_addr);
}

template <class P>
ImageId TextureCache<P>::FindSameLayoutRenderTarget(const ImageInfo& info, GPUVAddr gpu_addr) {
    // The surface clip bounds what the pass can draw (and the framebuffer's render area).
    const auto& clip = maxwell3d->regs.surface_clip;
    return FindSameLayoutImage(info, gpu_addr, clip.x + clip.width, clip.y + clip.height,
                               "render target", true);
}

template <class P>
ImageId TextureCache<P>::FindSameLayoutImage(const ImageInfo& info, GPUVAddr gpu_addr,
                                             u32 write_right, u32 write_bottom,
                                             const char* writer, bool mip_levels) {
    if (info.type == ImageType::Linear || info.type == ImageType::Buffer) {
        return ImageId{};
    }
    const std::optional<DAddr> cpu_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    if (!cpu_addr) {
        return ImageId{};
    }
    // Images with the same guest layout are the same guest surface: an image smaller than the
    // one a write describes can stand in for it while nothing is written outside it, which the
    // write's own bounds guarantee. Games with dynamic resolution write at a size padded to the
    // layout and sample the unpadded size.
    const u32 clip_right = write_right;
    const u32 clip_bottom = write_bottom;
    ImageId best_id{};
    bool best_is_level = false; ///< best_id is a mip chain with the layout at one of its levels
    const ImageBase* too_small = nullptr; // same layout, but the clip reaches past it
    ForEachImageInRegion(*cpu_addr, CalculateGuestSizeInBytes(info), [&](ImageId existing_id,
                                                                        ImageBase& existing) {
        const ImageInfo& existing_info = existing.info;
        // With mip_levels, a mip level of a larger image whose layout the write describes exactly
        // (a render target drawn into one level of a mip chain, at a size padded to the layout,
        // as dynamic resolution does): the write goes into that level.
        if (mip_levels && existing.gpu_addr != gpu_addr && existing_info.resources.levels > 1 &&
            info.resources.levels == 1 && False(existing.flags & ImageFlagBits::Remapped)) {
            const std::optional<SubresourceBase> base = existing.TryFindBase(gpu_addr);
            if (!base || base->level == 0 ||
                !IsSameLayoutAsLevel(existing_info, static_cast<u32>(base->level), info)) {
                return false;
            }
            const Extent3D level_size = MipSize(existing_info.size, static_cast<u32>(base->level));
            if (level_size.width < clip_right || level_size.height < clip_bottom) {
                too_small = &existing;
                return false;
            }
            if ((info.rescaleable && !existing_info.rescaleable) ||
                (info.downscaleable && !existing_info.downscaleable)) {
                return false;
            }
            // Preferred to a separate image of the target's own size at the same address: the
            // guest samples the level through the mip chain, and drawing into the level directly
            // leaves no copies between the two.
            best_id = existing_id;
            best_is_level = true;
            return false;
        }
        if (best_is_level) {
            return false;
        }
        if (existing.gpu_addr != gpu_addr || True(existing.flags & ImageFlagBits::Remapped) ||
            existing_info.type != info.type || existing_info.format != info.format ||
            existing_info.num_samples != info.num_samples || existing_info.block != info.block ||
            existing_info.tile_width_spacing != info.tile_width_spacing ||
            existing_info.resources.layers != info.resources.layers ||
            // The layer stride only places layers after the first (the 2D engine's surfaces,
            // always one layer, don't set it).
            (info.resources.layers > 1 && existing_info.layer_stride != info.layer_stride) ||
            existing_info.size.depth != info.size.depth ||
            !IsBlockLinearSizeCompatible(existing_info, info, 0, 0, false)) {
            return false;
        }
        if (existing_info.size.width < clip_right || existing_info.size.height < clip_bottom) {
            if (existing_info.size.width < info.size.width ||
                existing_info.size.height < info.size.height) {
                too_small = &existing;
            }
            return false;
        }
        // An image that can't follow the render target's resolution scaling would make the
        // other render targets of the pass scale down with it.
        if ((info.rescaleable && !existing_info.rescaleable) ||
            (info.downscaleable && !existing_info.downscaleable)) {
            return false;
        }
        // The smallest such image is the one the guest samples, so drawing into it leaves no
        // copies between the two.
        if (best_id) {
            const ImageBase& best = slot_images[best_id];
            const u64 area = u64{existing_info.size.width} * existing_info.size.height;
            const u64 best_area = u64{best.info.size.width} * best.info.size.height;
            if (area > best_area ||
                (area == best_area && existing.modification_tick <= best.modification_tick)) {
                return false;
            }
        }
        best_id = existing_id;
        return false;
    });
    if (too_small != nullptr && VideoCore::FrameDiag::Enabled() &&
        (!best_id || slot_images[best_id].info.size.width > too_small->info.size.width)) {
        // The write can't use the smaller image of its layout because it may reach past it: the
        // two then need copies between them (dynamic resolution padding).
        VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::WideClipTargets);
        static std::mutex log_mutex;
        static std::set<std::tuple<std::string, u32, u32, u32, u32, u32, u32>> seen;
        const std::tuple key{std::string{writer}, static_cast<u32>(info.format), info.size.width,
                             info.size.height, too_small->info.size.width, clip_right,
                             clip_bottom};
        std::scoped_lock lock{log_mutex};
        if (seen.size() < 64 && seen.insert(key).second) {
            LOG_INFO(HW_GPU,
                     "{} {} {}x{} at 0x{:x}: the same-layout {}x{} image can't stand in, the "
                     "write reaches {}x{}",
                     writer, info.format, info.size.width, info.size.height, gpu_addr,
                     too_small->info.size.width, too_small->info.size.height, clip_right,
                     clip_bottom);
        }
    }
    return best_id;
}

template <class P>
ImageId TextureCache<P>::FindSurfaceRenderTarget(const ImageInfo& info, GPUVAddr gpu_addr) {
    // EDEN_SURFACE_MODEL: one host image per guest surface. A render target of a size that has no
    // image of its layout draws into the largest image of the same surface (address, format,
    // single 2D level and layer) that covers what it can write (the surface clip), instead of an
    // image of its own: games with dynamic resolution change the size every frame. Texel (x, y)
    // is the same texel in every size, as the copies between sizes have it.
    const bool enabled = IsSurfaceModelActive();
    if (!enabled || info.type != ImageType::e2D || info.resources.levels != 1 ||
        info.resources.layers != 1) {
        return ImageId{};
    }
    const std::optional<DAddr> cpu_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    if (!cpu_addr) {
        return ImageId{};
    }
    const auto& clip = maxwell3d->regs.surface_clip;
    const u32 clip_right = clip.x + clip.width;
    const u32 clip_bottom = clip.y + clip.height;
    ImageId best_id{};
    ForEachImageInRegion(*cpu_addr, CalculateGuestSizeInBytes(info), [&](ImageId existing_id,
                                                                        ImageBase& existing) {
        const ImageInfo& existing_info = existing.info;
        if (existing.gpu_addr != gpu_addr || True(existing.flags & ImageFlagBits::Remapped) ||
            True(existing.flags & ImageFlagBits::Sparse) || existing_info.type != ImageType::e2D ||
            !IsSameSurfaceFormat(existing_info.format, info.format) ||
            existing_info.num_samples != info.num_samples ||
            existing_info.resources.levels != 1 || existing_info.resources.layers != 1 ||
            existing_info.size.width < clip_right || existing_info.size.height < clip_bottom ||
            // The whole target, not only the clip: it records the target's layout for guest
            // reads (written_layout), whose copies must fit in it.
            existing_info.size.width < info.size.width ||
            existing_info.size.height < info.size.height) {
            return false;
        }
        // Scaling must be able to follow the pass, as for the same-layout stand-in.
        if ((info.rescaleable && !existing_info.rescaleable) ||
            (info.downscaleable && !existing_info.downscaleable)) {
            return false;
        }
        // The largest: the other sizes are read from it.
        if (best_id) {
            const ImageBase& best = slot_images[best_id];
            const u64 area = u64{existing_info.size.width} * existing_info.size.height;
            const u64 best_area = u64{best.info.size.width} * best.info.size.height;
            if (area < best_area ||
                (area == best_area && existing.modification_tick <= best.modification_tick)) {
                return false;
            }
        }
        best_id = existing_id;
        return false;
    });
    return best_id;
}

template <class P>
void TextureCache<P>::LogSurfaceTextureDecline(const ImageInfo& info, GPUVAddr gpu_addr) {
    // Only the cases that matter: a larger image of the same surface (address, format) exists,
    // and the texture still gets an image of its own. Each kind logged at its 1st, 10th, 100th...
    const std::optional<DAddr> cpu_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    if (!cpu_addr) {
        return;
    }
    std::string text;
    ForEachImageInRegion(*cpu_addr, CalculateGuestSizeInBytes(info), [&](ImageId,
                                                                        ImageBase& existing) {
        const ImageInfo& e = existing.info;
        if (existing.gpu_addr != gpu_addr || !IsSameSurfaceFormat(e.format, info.format) ||
            e.size.width < info.size.width || e.size.height < info.size.height ||
            (e.size.width == info.size.width && e.size.height == info.size.height)) {
            return false;
        }
        std::string why;
        const auto add = [&why](bool failed, const char* name) {
            if (failed) {
                why += why.empty() ? name : std::string{","} + name;
            }
        };
        add(!existing.IsSafeGpuCopy(), "not-gpu-written");
        add(True(existing.flags & ImageFlagBits::Remapped), "remapped");
        add(True(existing.flags & ImageFlagBits::Sparse), "sparse");
        add(existing.bcn != nullptr, "bcn");
        add(e.type != ImageType::e2D || e.resources.levels != 1 || e.resources.layers != 1 ||
                e.num_samples != 1,
            "larger-not-single-2d");
        add(info.type != ImageType::e2D || info.resources.levels != 1 ||
                info.resources.layers != 1 || info.num_samples != 1,
            "texture-not-single-2d");
        text += std::format(" | larger {}x{} (rescaled {}): {}", e.size.width, e.size.height,
                            True(existing.flags & ImageFlagBits::Rescaled),
                            why.empty() ? "eligible, view type or levels rejected" : why);
        return false;
    });
    if (text.empty()) {
        return;
    }
    static std::map<std::string, u64> kinds;
    const std::string key = std::format("{} {}x{}{}", static_cast<u32>(info.format),
                                        info.size.width, info.size.height, text);
    const u64 count = ++kinds[key];
    if (kinds.size() < 512 &&
        (count == 1 || count == 10 || count == 100 || count == 1000 || count == 10000)) {
        LOG_INFO(HW_GPU, "Surface model (x{}): texture {} at 0x{:x} gets its own image{}", count,
                 std::format("{} {}x{}", static_cast<u32>(info.format), info.size.width,
                             info.size.height),
                 gpu_addr, text);
    }
}

template <class P>
ImageId TextureCache<P>::FindSurfaceTextureImage(const ImageInfo& info, GPUVAddr gpu_addr) {
    if (!IsSurfaceShape(info) || info.num_samples != 1) {
        return ImageId{};
    }
    const std::optional<DAddr> cpu_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    if (!cpu_addr) {
        return ImageId{};
    }
    ImageId best_id{};
    ForEachImageInRegion(*cpu_addr, CalculateGuestSizeInBytes(info), [&](ImageId existing_id,
                                                                        ImageBase& existing) {
        const ImageInfo& existing_info = existing.info;
        // Only GPU-written data the CPU hasn't overwritten since (a surface the GPU produces):
        // memory reused for a texture the CPU writes keeps its own image and upload.
        if (!existing.IsSafeGpuCopy() || existing.gpu_addr != gpu_addr ||
            True(existing.flags & ImageFlagBits::Remapped) ||
            True(existing.flags & ImageFlagBits::Sparse) || existing.bcn ||
            existing_info.type != info.type || !IsSurfaceShape(existing_info) ||
            existing_info.num_samples != 1 ||
            (info.type == ImageType::e3D && existing_info.size.depth != info.size.depth) ||
            !IsSameSurfaceFormat(existing_info.format, info.format) ||
            existing_info.size.width < info.size.width ||
            existing_info.size.height < info.size.height) {
            return false;
        }
        if (best_id) {
            const ImageBase& best = slot_images[best_id];
            const u64 area = u64{existing_info.size.width} * existing_info.size.height;
            const u64 best_area = u64{best.info.size.width} * best.info.size.height;
            if (area < best_area ||
                (area == best_area && existing.modification_tick <= best.modification_tick)) {
                return false;
            }
        }
        best_id = existing_id;
        return false;
    });
    // Only a larger image: one of the texture's own size is the texture.
    if (best_id && slot_images[best_id].info.size.width == info.size.width &&
        slot_images[best_id].info.size.height == info.size.height) {
        return ImageId{};
    }
    return best_id;
}

template <class P>
ImageViewId TextureCache<P>::ExactImageView(ImageViewId id) {
    if (!id || id == NULL_IMAGE_VIEW_ID) {
        return id;
    }
    const std::shared_ptr<const std::pair<ImageInfo, ImageViewInfo>> source =
        slot_image_views[id].logical_source;
    if (!source || slot_image_views[id].logical_size == 0) {
        return id;
    }
    const GPUVAddr gpu_addr = slot_image_views[id].gpu_addr;
    const ImageId image_id = FindOrInsertImage(source->first, gpu_addr);
    if (!image_id) {
        return id;
    }
    const ImageViewId exact_id = FindOrEmplaceImageView(image_id, source->second);
    PrepareImageView(exact_id, false, false);
    return exact_id;
}

template <class P>
void TextureCache<P>::DropSurfaceOwnViews(ImageId group_id) {
    // Texture views decided on a smaller image of the surface (its own image, or a logical view
    // of a medium one) before this larger one was written by the GPU would read the smaller
    // image, refreshed by a copy after every draw into this one. Once this one is GPU-written, a
    // new lookup makes them views of it (CreateImageView): drop them so the texture headers
    // resolve again.
    const ImageBase& group = slot_images[group_id];
    if (!group.IsSafeGpuCopy() || !IsSurfaceShape(group.info)) {
        return;
    }
    const std::optional<DAddr> cpu_addr = gpu_memory->GpuToCpuAddress(group.gpu_addr);
    if (!cpu_addr) {
        return;
    }
    boost::container::small_vector<ImageId, 4> smaller;
    ForEachImageInRegion(*cpu_addr, group.guest_size_bytes, [&](ImageId id, ImageBase& image) {
        if (id != group_id && image.gpu_addr == group.gpu_addr && IsSameSurface(group, image) &&
            image.info.size.width <= group.info.size.width &&
            image.info.size.height <= group.info.size.height) {
            smaller.push_back(id);
        }
        return false;
    });
    for (const ImageId id : smaller) {
        Image& image = slot_images[id];
        boost::container::small_vector<ImageViewId, 4> dropped;
        for (size_t i = 0; i < image.image_view_ids.size();) {
            const ImageViewId view_id = image.image_view_ids[i];
            if (False(slot_image_views[view_id].flags & ImageViewFlagBits::SurfaceOwn)) {
                ++i;
                continue;
            }
            dropped.push_back(view_id);
            image.image_view_ids.erase(image.image_view_ids.begin() + static_cast<ptrdiff_t>(i));
            image.image_view_infos.erase(image.image_view_infos.begin() +
                                         static_cast<ptrdiff_t>(i));
        }
        if (dropped.empty()) {
            continue;
        }
        for (const ImageViewId view_id : dropped) {
            std::ranges::replace(render_targets.color_buffer_ids, view_id, ImageViewId{});
            if (render_targets.depth_buffer_id == view_id) {
                render_targets.depth_buffer_id = ImageViewId{};
            }
        }
        RemoveImageViewReferences(dropped);
        RemoveFramebuffers(dropped);
        ImageNeedsCheck(image);
        for (const ImageViewId view_id : dropped) {
            if constexpr (requires { runtime.gpu_table; }) {
                if (runtime.gpu_table) {
                    runtime.TableReleaseView(view_id);
                }
            }
            sentenced_image_view.Push(std::move(slot_image_views[view_id]));
            slot_image_views.erase(view_id);
        }
        for (size_t c : active_channel_ids) {
            channel_storage[c].graphics_image_table.Invalidate();
            channel_storage[c].compute_image_table.Invalidate();
        }
        has_deleted_images = true;
        static u32 logged = 0;
        if (VideoCore::FrameDiag::Enabled() && ++logged <= 64) {
            LOG_INFO(HW_GPU,
                     "Surface model: {} texture views of {}x{} dropped for the larger {}x{}",
                     dropped.size(), image.info.size.width, image.info.size.height,
                     slot_images[group_id].info.size.width,
                     slot_images[group_id].info.size.height);
        }
    }
}

template <class P>
ImageViewId TextureCache<P>::FindRenderTargetView(const ImageInfo& info, GPUVAddr gpu_addr) {
    // The surface model's largest image first: the surface's other sizes are read from it, so
    // drawing into another image of this size would only add copies into it.
    ImageId image_id = FindSurfaceRenderTarget(info, gpu_addr);
    if (image_id && slot_images[image_id].info.size.width == info.size.width &&
        slot_images[image_id].info.size.height == info.size.height) {
        image_id = ImageId{}; // the target's own size: the usual lookup finds it
    }
    if (image_id) {
        // Written in this size's layout: guest reads of the memory get that layout.
        slot_images[image_id].written_layout = info;
    } else if ((image_id = FindSameLayoutRenderTarget(info, gpu_addr))) {
        // Written in its own layout (the same-layout stand-ins have it too).
        slot_images[image_id].written_layout.reset();
    }
    if (!image_id) {
        bool delete_state = has_deleted_images;
        do {
            has_deleted_images = false;
            image_id = FindOrInsertImage(info, gpu_addr);
            delete_state |= has_deleted_images;
        } while (has_deleted_images);
        has_deleted_images = delete_state;
    }
    if (!image_id) {
        return NULL_IMAGE_VIEW_ID;
    }
    // Drawn into, whatever the target's size: texture views decided on smaller images of the
    // surface become views of this one.
    DropSurfaceOwnViews(image_id);
    Image& image = slot_images[image_id];
    const ImageViewType view_type = RenderTargetImageViewType(info);
    SubresourceBase base;
    if (image.info.type == ImageType::Linear) {
        base = SubresourceBase{.level = 0, .layer = 0};
    } else {
        base = image.TryFindBase(gpu_addr).value();
    }
    const s32 layers = image.info.type == ImageType::e3D ? info.size.depth : info.resources.layers;
    const SubresourceRange range{
        .base = base,
        .extent = {.levels = 1, .layers = layers},
    };
    return FindOrEmplaceImageView(image_id, ImageViewInfo(view_type, info.format, range));
}

template <class P>
template <typename Func>
void TextureCache<P>::ForEachImageInRegion(DAddr cpu_addr, size_t size, Func&& func) {
    using FuncReturn = typename std::invoke_result<Func, ImageId, Image&>::type;
    constexpr bool BOOL_BREAK = std::is_same_v<FuncReturn, bool>;
    boost::container::small_vector<ImageId, 32> images;
    boost::container::small_vector<ImageMapId, 32> maps;
    ForEachCPUPage(cpu_addr, size, [this, &images, &maps, cpu_addr, size, func](u64 page) {
        const auto it = page_table.find(page);
        if (it == page_table.end()) {
            if constexpr (BOOL_BREAK) {
                return false;
            } else {
                return;
            }
        }
        for (const ImageMapId map_id : it->second) {
            ImageMapView& map = slot_map_views[map_id];
            if (map.picked) {
                continue;
            }
            if (!map.Overlaps(cpu_addr, size)) {
                continue;
            }
            map.picked = true;
            maps.push_back(map_id);
            Image& image = slot_images[map.image_id];
            if (True(image.flags & ImageFlagBits::Picked)) {
                continue;
            }
            image.flags |= ImageFlagBits::Picked;
            images.push_back(map.image_id);
            if constexpr (BOOL_BREAK) {
                if (func(map.image_id, image)) {
                    return true;
                }
            } else {
                func(map.image_id, image);
            }
        }
        if constexpr (BOOL_BREAK) {
            return false;
        }
    });
    for (const ImageId image_id : images) {
        slot_images[image_id].flags &= ~ImageFlagBits::Picked;
    }
    for (const ImageMapId map_id : maps) {
        slot_map_views[map_id].picked = false;
    }
}

template <class P>
template <typename Func>
void TextureCache<P>::ForEachImageInRegionGPU(size_t as_id, GPUVAddr gpu_addr, size_t size,
                                              Func&& func) {
    using FuncReturn = typename std::invoke_result<Func, ImageId, Image&>::type;
    constexpr bool BOOL_BREAK = std::is_same_v<FuncReturn, bool>;
    boost::container::small_vector<ImageId, 8> images;
    auto storage_id = getStorageID(as_id);
    if (!storage_id) {
        return;
    }
    auto& gpu_page_table = gpu_page_table_storage[*storage_id * 2];
    ForEachGPUPage(gpu_addr, size,
                   [this, &gpu_page_table, &images, gpu_addr, size, func](u64 page) {
                       const auto it = gpu_page_table.find(page);
                       if (it == gpu_page_table.end()) {
                           if constexpr (BOOL_BREAK) {
                               return false;
                           } else {
                               return;
                           }
                       }
                       for (const ImageId image_id : it->second) {
                           Image& image = slot_images[image_id];
                           if (True(image.flags & ImageFlagBits::Picked)) {
                               continue;
                           }
                           if (!image.OverlapsGPU(gpu_addr, size)) {
                               continue;
                           }
                           image.flags |= ImageFlagBits::Picked;
                           images.push_back(image_id);
                           if constexpr (BOOL_BREAK) {
                               if (func(image_id, image)) {
                                   return true;
                               }
                           } else {
                               func(image_id, image);
                           }
                       }
                       if constexpr (BOOL_BREAK) {
                           return false;
                       }
                   });
    for (const ImageId image_id : images) {
        slot_images[image_id].flags &= ~ImageFlagBits::Picked;
    }
}

template <class P>
template <typename Func>
void TextureCache<P>::ForEachSparseImageInRegion(size_t as_id, GPUVAddr gpu_addr, size_t size,
                                                 Func&& func) {
    using FuncReturn = typename std::invoke_result<Func, ImageId, Image&>::type;
    constexpr bool BOOL_BREAK = std::is_same_v<FuncReturn, bool>;
    boost::container::small_vector<ImageId, 8> images;
    auto storage_id = getStorageID(as_id);
    if (!storage_id) {
        return;
    }
    auto& sparse_page_table = gpu_page_table_storage[*storage_id * 2 + 1];
    ForEachGPUPage(gpu_addr, size,
                   [this, &sparse_page_table, &images, gpu_addr, size, func](u64 page) {
                       const auto it = sparse_page_table.find(page);
                       if (it == sparse_page_table.end()) {
                           if constexpr (BOOL_BREAK) {
                               return false;
                           } else {
                               return;
                           }
                       }
                       for (const ImageId image_id : it->second) {
                           Image& image = slot_images[image_id];
                           if (True(image.flags & ImageFlagBits::Picked)) {
                               continue;
                           }
                           if (!image.OverlapsGPU(gpu_addr, size)) {
                               continue;
                           }
                           image.flags |= ImageFlagBits::Picked;
                           images.push_back(image_id);
                           if constexpr (BOOL_BREAK) {
                               if (func(image_id, image)) {
                                   return true;
                               }
                           } else {
                               func(image_id, image);
                           }
                       }
                       if constexpr (BOOL_BREAK) {
                           return false;
                       }
                   });
    for (const ImageId image_id : images) {
        slot_images[image_id].flags &= ~ImageFlagBits::Picked;
    }
}

template <class P>
template <typename Func>
void TextureCache<P>::ForEachSparseSegment(ImageBase& image, Func&& func) {
    using FuncReturn = typename std::invoke_result<Func, GPUVAddr, DAddr, size_t>::type;
    constexpr bool RETURNS_BOOL = std::is_same_v<FuncReturn, bool>;
    const auto segments = gpu_memory->GetSubmappedRange(image.gpu_addr, image.guest_size_bytes);
    for (const auto& [gpu_addr, size] : segments) {
        std::optional<DAddr> cpu_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
        ASSERT(cpu_addr);
        if constexpr (RETURNS_BOOL) {
            if (func(gpu_addr, *cpu_addr, size)) {
                break;
            }
        } else {
            func(gpu_addr, *cpu_addr, size);
        }
    }
}

template <class P>
ImageViewId TextureCache<P>::FindOrEmplaceImageView(ImageId image_id, const ImageViewInfo& info) {
    Image& image = slot_images[image_id];
    if (const ImageViewId image_view_id = image.FindView(info); image_view_id) {
        return image_view_id;
    }
    const ImageViewId image_view_id = slot_image_views.insert(runtime, info, image_id, image, slot_images);
    image.InsertView(info, image_view_id);
    return image_view_id;
}

template <class P>
void TextureCache<P>::RegisterImage(ImageId image_id) {
    ImageBase& image = slot_images[image_id];
    ASSERT_MSG(False(image.flags & ImageFlagBits::Registered),
               "Trying to register an already registered image");
    image.flags |= ImageFlagBits::Registered;
    u64 tentative_size = (std::max)(image.guest_size_bytes, image.unswizzled_size_bytes);
    if ((IsPixelFormatASTC(image.info.format) &&
         True(image.flags & ImageFlagBits::AcceleratedUpload)) ||
        True(image.flags & ImageFlagBits::Converted)) {
        tentative_size = TranscodedAstcSize(tentative_size, image.info.format);
    }
    image.accounted_bytes = Common::AlignUp(tentative_size, 1024);
    if constexpr (requires { slot_images[image_id].IsSparseResident(); }) {
        if (slot_images[image_id].IsSparseResident()) {
            // Counted per bound tile instead (RefreshSparseResident).
            image.accounted_bytes = 0;
        }
    }
    total_used_memory += image.accounted_bytes;
    image.lru_index = lru_cache.Insert(image_id, frame_tick);
    image.last_use_tick = frame_tick;

    ForEachGPUPage(image.gpu_addr, image.guest_size_bytes, [this, image_id](u64 page) {
        (*channel_state->gpu_page_table)[page].push_back(image_id);
    });
    if (False(image.flags & ImageFlagBits::Sparse)) {
        auto map_id =
            slot_map_views.insert(image.gpu_addr, image.cpu_addr, image.guest_size_bytes, image_id);
        ForEachCPUPage(image.cpu_addr, image.guest_size_bytes,
                       [this, map_id](u64 page) { page_table[page].push_back(map_id); });
        image.map_view_id = map_id;
        return;
    }
    boost::container::small_vector<ImageViewId, 16> sparse_maps;
    ForEachSparseSegment(
        image, [this, image_id, &sparse_maps](GPUVAddr gpu_addr, DAddr cpu_addr, size_t size) {
            auto map_id = slot_map_views.insert(gpu_addr, cpu_addr, size, image_id);
            ForEachCPUPage(cpu_addr, size,
                           [this, map_id](u64 page) { page_table[page].push_back(map_id); });
            sparse_maps.push_back(map_id);
        });
    sparse_views.emplace(image_id, std::move(sparse_maps));
    ForEachGPUPage(image.gpu_addr, image.guest_size_bytes, [this, image_id](u64 page) {
        (*channel_state->sparse_page_table)[page].push_back(image_id);
    });
}

template <class P>
void TextureCache<P>::UnregisterImage(ImageId image_id) {
    Image& image = slot_images[image_id];
    ASSERT_MSG(True(image.flags & ImageFlagBits::Registered),
               "Trying to unregister an already registered image");
    image.flags &= ~ImageFlagBits::Registered;
    image.flags &= ~ImageFlagBits::BadOverlap;
    lru_cache.Free(image.lru_index);
    const auto& clear_page_table =
        [image_id](u64 page, ::Common::unordered_map<u64, std::vector<ImageId>, Common::IdentityHash<u64>>& selected_page_table) {
            const auto page_it = selected_page_table.find(page);
            if (page_it == selected_page_table.end()) {
                ASSERT_MSG(false, "Unregistering unregistered page={:#x}", page << YUZU_PAGEBITS);
                return;
            }
            std::vector<ImageId>& image_ids = page_it->second;
            const auto vector_it = std::ranges::find(image_ids, image_id);
            if (vector_it == image_ids.end()) {
                ASSERT_MSG(false, "Unregistering unregistered image in page={:#x}",
                           page << YUZU_PAGEBITS);
                return;
            }
            image_ids.erase(vector_it);
        };
    ForEachGPUPage(image.gpu_addr, image.guest_size_bytes, [this, &clear_page_table](u64 page) {
        clear_page_table(page, (*channel_state->gpu_page_table));
    });
    if (False(image.flags & ImageFlagBits::Sparse)) {
        const auto map_id = image.map_view_id;
        ForEachCPUPage(image.cpu_addr, image.guest_size_bytes, [this, map_id](u64 page) {
            const auto page_it = page_table.find(page);
            if (page_it == page_table.end()) {
                ASSERT_MSG(false, "Unregistering unregistered page={:#x}", page << YUZU_PAGEBITS);
                return;
            }
            std::vector<ImageMapId>& image_map_ids = page_it->second;
            const auto vector_it = std::ranges::find(image_map_ids, map_id);
            if (vector_it == image_map_ids.end()) {
                ASSERT_MSG(false, "Unregistering unregistered image in page={:#x}",
                           page << YUZU_PAGEBITS);
                return;
            }
            image_map_ids.erase(vector_it);
        });
        slot_map_views.erase(map_id);
        return;
    }
    ForEachGPUPage(image.gpu_addr, image.guest_size_bytes, [this, &clear_page_table](u64 page) {
        clear_page_table(page, (*channel_state->sparse_page_table));
    });
    auto it = sparse_views.find(image_id);
    ASSERT(it != sparse_views.end());
    auto& sparse_maps = it->second;
    for (auto& map_view_id : sparse_maps) {
        const auto& map_range = slot_map_views[map_view_id];
        const DAddr cpu_addr = map_range.cpu_addr;
        const std::size_t size = map_range.size;
        ForEachCPUPage(cpu_addr, size, [this, image_id](u64 page) {
            const auto page_it = page_table.find(page);
            if (page_it == page_table.end()) {
                ASSERT_MSG(false, "Unregistering unregistered page={:#x}", page << YUZU_PAGEBITS);
                return;
            }
            std::vector<ImageMapId>& image_map_ids = page_it->second;
            auto vector_it = image_map_ids.begin();
            while (vector_it != image_map_ids.end()) {
                ImageMapView& map = slot_map_views[*vector_it];
                if (map.image_id != image_id) {
                    vector_it++;
                    continue;
                }
                if (!map.picked) {
                    map.picked = true;
                }
                vector_it = image_map_ids.erase(vector_it);
            }
        });
        slot_map_views.erase(map_view_id);
    }
    sparse_views.erase(it);
}

template <class P>
void TextureCache<P>::TrackImage(ImageBase& image, ImageId image_id) {
    ASSERT(False(image.flags & ImageFlagBits::Tracked));
    image.flags |= ImageFlagBits::Tracked;
    if (False(image.flags & ImageFlagBits::Sparse)) {
        if (image.cpu_addr < ~(1ULL << 40)) {
            device_memory.UpdatePagesCachedCount(image.cpu_addr, image.texels_extent_bytes, 1);
        }
        return;
    }
    if (True(image.flags & ImageFlagBits::Registered)) {
        auto it = sparse_views.find(image_id);
        ASSERT(it != sparse_views.end());
        auto& sparse_maps = it->second;
        for (auto& map_view_id : sparse_maps) {
            const auto& map = slot_map_views[map_view_id];
            const DAddr cpu_addr = map.cpu_addr;
            const std::size_t size = map.size;
            device_memory.UpdatePagesCachedCount(cpu_addr, size, 1);
        }
        return;
    }
    ForEachSparseSegment(image,
                         [this]([[maybe_unused]] GPUVAddr gpu_addr, DAddr cpu_addr, size_t size) {
                             device_memory.UpdatePagesCachedCount(cpu_addr, size, 1);
                         });
}

template <class P>
void TextureCache<P>::ReleaseWrittenPages(ImageBase& image, DAddr begin, DAddr end) {
    auto& pages = image.released_pages;
    DAddr run_begin = 0;
    size_t run_size = 0;
    const auto flush = [&] {
        if (run_size != 0) {
            device_memory.UpdatePagesCachedCount(run_begin, run_size, -1);
            run_size = 0;
        }
    };
    for (DAddr page = Common::AlignDown(begin, Core::DEVICE_PAGESIZE); page < end;
         page += Core::DEVICE_PAGESIZE) {
        const auto it = std::ranges::lower_bound(pages, page);
        if (it != pages.end() && *it == page) {
            flush();
            continue;
        }
        pages.insert(it, page);
        if (run_size == 0) {
            run_begin = page;
        } else if (run_begin + run_size != page) {
            flush();
            run_begin = page;
        }
        run_size += Core::DEVICE_PAGESIZE;
    }
    flush();
}

template <class P>
void TextureCache<P>::MarkCpuClean(ImageBase& image, ImageId image_id) {
    image.flags &= ~ImageFlagBits::CpuModified;
    // Writes from now on must be seen again, including to the pages whose trapping was turned off
    // after the first write (ReleaseWrittenPages).
    if (!image.released_pages.empty()) {
        RestoreReleasedPages(image);
    }
    if (False(image.flags & ImageFlagBits::Tracked)) {
        TrackImage(image, image_id);
    }
}

template <class P>
void TextureCache<P>::RestoreReleasedPages(ImageBase& image) {
    auto& pages = image.released_pages;
    for (size_t i = 0; i < pages.size();) {
        size_t j = i + 1;
        while (j < pages.size() && pages[j] == pages[j - 1] + Core::DEVICE_PAGESIZE) {
            ++j;
        }
        device_memory.UpdatePagesCachedCount(pages[i], (j - i) * Core::DEVICE_PAGESIZE, 1);
        i = j;
    }
    pages.clear();
}

template <class P>
void TextureCache<P>::UntrackImage(ImageBase& image, ImageId image_id) {
    ASSERT(True(image.flags & ImageFlagBits::Tracked));
    RestoreReleasedPages(image);
    image.flags &= ~ImageFlagBits::Tracked;
    if (False(image.flags & ImageFlagBits::Sparse)) {
        if (image.cpu_addr < ~(1ULL << 40)) {
            device_memory.UpdatePagesCachedCount(image.cpu_addr, image.texels_extent_bytes, -1);
        }
        return;
    }
    ASSERT(True(image.flags & ImageFlagBits::Registered));
    auto it = sparse_views.find(image_id);
    ASSERT(it != sparse_views.end());
    auto& sparse_maps = it->second;
    for (auto& map_view_id : sparse_maps) {
        const auto& map = slot_map_views[map_view_id];
        const DAddr cpu_addr = map.cpu_addr;
        const std::size_t size = map.size;
        device_memory.UpdatePagesCachedCount(cpu_addr, size, -1);
    }
}

template <class P>
void TextureCache<P>::DeleteImage(ImageId image_id, bool immediate_delete) {
    ImageBase& image = slot_images[image_id];
    std::erase(uncompress_pending, image_id);
    if (image_id.index < image_serials.size()) {
        image_serials[image_id.index] = 0;
    }
    if (image.HasScaled()) {
        total_used_memory -= GetScaledImageSizeBytes(image);
    }
    total_used_memory -= image.accounted_bytes;
    image.accounted_bytes = 0;
    const GPUVAddr gpu_addr = image.gpu_addr;
    const auto alloc_it = image_allocs_table.find(gpu_addr);
    if (alloc_it == image_allocs_table.end()) {
        ASSERT_MSG(false, "Trying to delete an image alloc that does not exist in address {:#x}",
                   gpu_addr);
        return;
    }
    const ImageAllocId alloc_id = alloc_it->second;
    std::vector<ImageId>& alloc_images = slot_image_allocs[alloc_id].images;
    const auto alloc_image_it = std::ranges::find(alloc_images, image_id);
    if (alloc_image_it == alloc_images.end()) {
        ASSERT_MSG(false, "Trying to delete an image that does not exist");
        return;
    }
    ASSERT_MSG(False(image.flags & ImageFlagBits::Tracked), "Image was not untracked");
    ASSERT_MSG(False(image.flags & ImageFlagBits::Registered), "Image was not unregistered");

    // Mark render targets as dirty
    auto& dirty = maxwell3d->dirty.flags;
    dirty[Dirty::RenderTargets] = true;
    dirty[Dirty::ZetaBuffer] = true;
    for (size_t rt = 0; rt < NUM_RT; ++rt) {
        dirty[Dirty::ColorBuffer0 + rt] = true;
    }
    const std::span<const ImageViewId> image_view_ids = image.image_view_ids;
    for (const ImageViewId image_view_id : image_view_ids) {
        std::ranges::replace(render_targets.color_buffer_ids, image_view_id, ImageViewId{});
        if (render_targets.depth_buffer_id == image_view_id) {
            render_targets.depth_buffer_id = ImageViewId{};
        }
    }
    RemoveImageViewReferences(image_view_ids);
    RemoveFramebuffers(image_view_ids);

    for (const AliasedImage& alias : image.aliased_images) {
        ImageBase& other_image = slot_images[alias.id];
        [[maybe_unused]] const size_t num_removed_aliases =
            std::erase_if(other_image.aliased_images, [image_id](const AliasedImage& other_alias) {
                return other_alias.id == image_id;
            });
        other_image.CheckAliasState();
        ASSERT_MSG(num_removed_aliases == 1, "Invalid number of removed aliases: {}",
                   num_removed_aliases);
    }
    for (const ImageId overlap_id : image.overlapping_images) {
        ImageBase& other_image = slot_images[overlap_id];
        [[maybe_unused]] const size_t num_removed_overlaps = std::erase_if(
            other_image.overlapping_images,
            [image_id](const ImageId other_overlap_id) { return other_overlap_id == image_id; });
        other_image.CheckBadOverlapState();
        ASSERT_MSG(num_removed_overlaps == 1, "Invalid number of removed overlapps: {}",
                   num_removed_overlaps);
    }
    // Texture headers that resolved to its views are resolved again before a draw reads them
    // (the GPU texture table must not keep the views' slots).
    ImageNeedsCheck(image);
    for (const ImageViewId image_view_id : image_view_ids) {
        if constexpr (requires { runtime.gpu_table; }) {
            if (runtime.gpu_table) {
                runtime.TableReleaseView(image_view_id);
            }
        }
        if (!immediate_delete) {
            sentenced_image_view.Push(std::move(slot_image_views[image_view_id]));
        }
        slot_image_views.erase(image_view_id);
    }
    if (!immediate_delete) {
        sentenced_images.Push(std::move(slot_images[image_id]));
    }
    slot_images.erase(image_id);

    alloc_images.erase(alloc_image_it);
    if (alloc_images.empty()) {
        image_allocs_table.erase(alloc_it);
    }
    for (size_t c : active_channel_ids) {
        auto& channel_info = channel_storage[c];
        channel_info.graphics_image_table.Invalidate();
        channel_info.compute_image_table.Invalidate();
    }
    table_diag.table_invalidations += table_diag.enabled;
    table_diag.images_deleted += table_diag.enabled;
    has_deleted_images = true;
}

template <class P>
void TextureCache<P>::RemoveImageViewReferences(std::span<const ImageViewId> removed_views) {
    for (size_t c : active_channel_ids) {
        auto& channel_info = channel_storage[c];
        auto it = channel_info.image_views.begin();
        while (it != channel_info.image_views.end()) {
            const auto found = std::ranges::find(removed_views, it->second);
            if (found != removed_views.end()) {
                it = channel_info.image_views.erase(it);
            } else {
                ++it;
            }
        }
    }
}

template <class P>
void TextureCache<P>::RemoveFramebuffers(std::span<const ImageViewId> removed_views) {
    runtime.FlushDeferredClear();
    auto it = framebuffers.begin();
    while (it != framebuffers.end()) {
        if (it->first.Contains(removed_views)) {
            auto framebuffer_id = it->second;
            ASSERT(framebuffer_id);
            if (framebuffer_id == last_framebuffer_id) {
                last_framebuffer_id = {};
                last_framebuffer_serial = 0;
            }
            sentenced_framebuffers.Push(std::move(slot_framebuffers[framebuffer_id]));
            it = framebuffers.erase(it);
        } else {
            ++it;
        }
    }
}

template <class P>
void TextureCache<P>::MarkModification(ImageBase& image) noexcept {
    static constexpr std::array<const char*, 6> WriteSourceNames{
        "GPU write", "render target", "blit", "buffer copy", "DMA upload", "shader store"};
    NoteWriteRecorded(image, WriteSourceNames[static_cast<size_t>(write_source)]);
    if constexpr (requires { runtime.NoteDepthStencilWrite(); }) {
        // Writes other than drawing (copies, blits, uploads) into a depth-stencil image outdate
        // its snapshots too; drawing is counted per draw by the rasterizer.
        if (write_source != WriteSource::RenderTarget &&
            VideoCore::Surface::GetFormatType(image.info.format) !=
                VideoCore::Surface::SurfaceType::ColorTexture) {
            runtime.NoteDepthStencilWrite();
        }
    }
    image.last_write_source = static_cast<u8>(write_source);
    if (table_diag.enabled && !image.aliased_images.empty()) {
        ++table_diag.aliased_writes[(std::min)(static_cast<size_t>(write_source), size_t{5})];
        table_diag.aliased_written.insert(&image);
        for (const AliasedImage& aliased : image.aliased_images) {
            table_diag.pending_alias_invalidation.insert(&slot_images[aliased.id]);
            table_diag.pending_alias_rt_change.insert(&slot_images[aliased.id]);
        }
    }
    image.flags |= ImageFlagBits::GpuModified;
    image.modification_tick = ++modification_tick;
    image.alias_synced = false;
    AliasesNeedCheck(image);
}

template <class P>
void TextureCache<P>::SynchronizeAliases(ImageId image_id) {
    boost::container::small_vector<const AliasedImage*, 8> aliased_images;
    Image& image = slot_images[image_id];
    bool any_rescaled = True(image.flags & ImageFlagBits::Rescaled);
    bool any_modified = True(image.flags & ImageFlagBits::GpuModified);
    u64 most_recent_tick = image.modification_tick;
    for (const AliasedImage& aliased : image.aliased_images) {
        ImageBase& aliased_image = slot_images[aliased.id];
        if (image.modification_tick < aliased_image.modification_tick) {
            most_recent_tick = (std::max)(most_recent_tick, aliased_image.modification_tick);
            aliased_images.push_back(&aliased);
            any_rescaled |= True(aliased_image.flags & ImageFlagBits::Rescaled);
            any_modified |= True(aliased_image.flags & ImageFlagBits::GpuModified);
        }
    }
    table_diag.alias_syncs_run += table_diag.enabled;
    if (aliased_images.empty()) {
        return;
    }
    if (table_diag.enabled) {
        ++table_diag.alias_syncs_copying;
        table_diag.alias_copies += aliased_images.size();
        static constexpr std::array<const char*, 6> writers{"?", "render target", "blit",
                                                            "buffer copy", "DMA", "shader store"};
        for (const AliasedImage* const aliased : aliased_images) {
            const ImageBase& source = slot_images[aliased->id];
            const bool same_kind = source.info.format == image.info.format &&
                                   source.info.type == image.info.type &&
                                   source.info.block == image.info.block &&
                                   source.info.resources.levels == image.info.resources.levels &&
                                   source.info.resources.layers == image.info.resources.layers;
            const std::string key = std::format(
                "{} {}x{}x{} L{}x{} <- {} {}x{}x{} L{}x{} ({}{}, by {})", image.info.format,
                image.info.size.width, image.info.size.height, image.info.size.depth,
                image.info.resources.levels, image.info.resources.layers, source.info.format,
                source.info.size.width, source.info.size.height, source.info.size.depth,
                source.info.resources.levels, source.info.resources.layers,
                source.gpu_addr == image.gpu_addr ? "same address" : "offset",
                same_kind ? ", same format and layout: size only" : "",
                writers[(std::min)(size_t{source.last_write_source}, writers.size() - 1)]);
            if (table_diag.alias_copy_kinds.size() < 4096 ||
                table_diag.alias_copy_kinds.contains(key)) {
                ++table_diag.alias_copy_kinds[key];
            }
        }
    }
    const bool can_rescale = ImageCanRescale(image);
    if (any_rescaled) {
        if (can_rescale) {
            ScaleUp(image);
        } else {
            ScaleDown(image);
        }
    }
    image.alias_synced = most_recent_tick != image.modification_tick || image.alias_synced;
    image.modification_tick = most_recent_tick;
    AliasesNeedCheck(image);
    if (any_modified) {
        image.flags |= ImageFlagBits::GpuModified;
    }
    std::ranges::sort(aliased_images, [this](const AliasedImage* lhs, const AliasedImage* rhs) {
        const ImageBase& lhs_image = slot_images[lhs->id];
        const ImageBase& rhs_image = slot_images[rhs->id];
        return lhs_image.modification_tick < rhs_image.modification_tick;
    });
    if (VideoCore::FrameDiag::Enabled()) {
        for (const AliasedImage* const aliased : aliased_images) {
            const ImageBase& source = slot_images[aliased->id];
            if (source.gpu_addr != image.gpu_addr ||
                source.info.size.width == image.info.size.width) {
                continue;
            }
            static constexpr std::array source_names{"unknown", "render target", "2D blit",
                                                     "buffer copy", "DMA upload", "shader store"};
            static std::mutex log_mutex;
            static std::set<std::tuple<u32, u32, u32, u8>> seen;
            const std::tuple key{static_cast<u32>(image.info.format), source.info.size.width,
                                 image.info.size.width, source.last_write_source};
            std::scoped_lock lock{log_mutex};
            if (seen.size() < 64 && seen.insert(key).second) {
                LOG_INFO(HW_GPU, "Alias copy {} {}x{} -> {}x{} at 0x{:x}: the source was last "
                                 "written by {}",
                         image.info.format, source.info.size.width, source.info.size.height,
                         image.info.size.width, image.info.size.height, image.gpu_addr,
                         source_names[(std::min)(size_t{source.last_write_source},
                                                 source_names.size() - 1)]);
            }
        }
    }
    // Copies run oldest first, so one that covers the whole image makes the ones before it
    // invisible: they are skipped (games with dynamic resolution leave an image per size, and a
    // new size would otherwise copy from every one of them).
    for (size_t i = aliased_images.size(); i-- > 1;) {
        if (AliasCopyCovers(image, *aliased_images[i])) {
            VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::AliasCopiesSkipped, i);
            aliased_images.erase(aliased_images.begin(), aliased_images.begin() + static_cast<std::ptrdiff_t>(i));
            break;
        }
    }
    const auto& resolution = Settings::values.resolution_info;
    for (const AliasedImage* const aliased : aliased_images) {
        if (!resolution.active || !any_rescaled) {
            CopyImage(image_id, aliased->id, aliased->copies);
            continue;
        }
        Image& aliased_image = slot_images[aliased->id];
        if (!can_rescale) {
            ScaleDown(aliased_image);
            CopyImage(image_id, aliased->id, aliased->copies);
            continue;
        }
        ScaleUp(aliased_image);
        CopyImage(image_id, aliased->id, aliased->copies);
    }
}

template <class P>
void TextureCache<P>::PrepareImage(ImageId image_id, bool is_modification, bool invalidate,
                                   std::source_location location) {
    prepare_line = location.line();
    Image& image = slot_images[image_id];
    if (invalidate) {
        image.flags &= ~ImageFlagBits::GpuModified;
        image.partial_refresh = false;
        image.partial_ranges.clear();
        MarkCpuClean(image, image_id);
    } else {
        const std::vector<TexelRect> covered =
            image.aliased_images.empty() ? std::vector<TexelRect>{} : AliasCopyRects(image);
        RefreshContents(image, image_id, covered);
        if (!image.aliased_images.empty()) {
            SynchronizeAliases(image_id);
        }
    }
    if (is_modification) {
        MarkModification(image);
    }
    lru_cache.Touch(image.lru_index, frame_tick);
    image.last_use_tick = frame_tick;
    image.used_by_commands = true;
}

template <class P>
void TextureCache<P>::PrepareImageView(ImageViewId image_view_id, bool is_modification,
                                       bool invalidate, std::source_location location) {
    if (!image_view_id) {
        return;
    }
    const ImageViewBase& image_view = slot_image_views[image_view_id];
    if (image_view.IsBuffer()) {
        return;
    }
    const ImageId image_id = image_view.image_id;
    PrepareImage(image_id, is_modification, invalidate, location);
    Image& image = slot_images[image_id];
    if (image.bcn_fill_failed && image.bcn_fill_failed->load(std::memory_order_acquire)) {
        image.bcn_replace = true; // Its BCn data couldn't be read (it holds zeros).
        ImageNeedsCheck(image);
    }
    if (image.bcn_replace) {
        // Its guest data is (a BCn image) no longer or (an ASTC image) now the texture the BCn
        // cache holds: drop it. Deleting invalidates the descriptor tables, and the callers
        // resolve their views again (has_deleted_images), which makes the right image.
        if (True(image.flags & ImageFlagBits::Tracked)) {
            UntrackImage(image, image_id);
        }
        UnregisterImage(image_id);
        DeleteImage(image_id);
    }
}

template <class P>
void TextureCache<P>::ReportImageCopy(const Image& dst, const Image& src,
                                      std::span<const ImageCopy> copies) {
    const u32 block_w = VideoCore::Surface::DefaultBlockWidth(dst.info.format);
    const u32 block_h = VideoCore::Surface::DefaultBlockHeight(dst.info.format);
    u64 bytes = 0;
    for (const ImageCopy& copy : copies) {
        bytes += u64{Common::DivCeil(copy.extent.width, block_w)} *
                 Common::DivCeil(copy.extent.height, block_h) * copy.extent.depth *
                 copy.dst_subresource.num_layers *
                 VideoCore::Surface::BytesPerBlock(dst.info.format);
    }
    VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::AliasCopyBytes, bytes);
    // Logs each kind of copy (formats and sizes) the first time it is seen.
    static std::mutex copy_kinds_mutex;
    static std::unordered_map<u64, u32> copy_kinds;
    const ImageCopy& first = copies.front();
    const u64 key = (u64{static_cast<u32>(src.info.format)} << 56) ^
                    (u64{static_cast<u32>(dst.info.format)} << 48) ^
                    (u64{first.extent.width} << 32) ^ (u64{first.extent.height} << 16) ^
                    copies.size();
    std::scoped_lock lock{copy_kinds_mutex};
    if (VideoCore::FrameDiag::Enabled() && src.gpu_addr == dst.gpu_addr &&
        IsSameSurfaceFormat(src.info.format, dst.info.format) &&
        src.info.size.width >= dst.info.size.width &&
        src.info.size.height >= dst.info.size.height && IsSameSurface(src, dst)) {
        // A smaller image of a surface refreshed from its larger one: who still reads it.
        static std::map<std::string, u64> refreshes;
        std::string views;
        for (const ImageViewId id : dst.image_view_ids) {
            const ImageViewBase& view = slot_image_views[id];
            views += std::format(" [type {} {}x{} {}{}]", static_cast<u32>(view.type),
                                 view.size.width, view.size.height,
                                 True(view.flags & ImageViewFlagBits::SurfaceOwn)
                                     ? "texture path"
                                     : "other path",
                                 view.logical_source ? ", logical source" : "");
        }
        const std::string refresh_key = std::format("{} {}x{} <- {}x{}:{}",
                                                    static_cast<u32>(dst.info.format),
                                                    dst.info.size.width, dst.info.size.height,
                                                    src.info.size.width, src.info.size.height,
                                                    views);
        const u64 count = ++refreshes[refresh_key];
        if (refreshes.size() < 512 &&
            (count == 1 || count == 10 || count == 100 || count == 1000 || count == 10000)) {
            LOG_INFO(HW_GPU, "Surface model (x{}): smaller image refreshed from its larger one: "
                             "{} (prepare at line {})",
                     count, refresh_key, prepare_line);
        }
    }
    if (VideoCore::FrameDiag::Enabled()) {
        // Copy volume by pair of images (formats and sizes), the largest logged every second.
        struct PairVolume {
            u64 bytes = 0;
            u64 count = 0;
            std::string name;
        };
        static std::unordered_map<u64, PairVolume> volumes;
        static auto last_report = std::chrono::steady_clock::now();
        const u64 pair_key = (u64{static_cast<u32>(src.info.format)} << 56) ^
                             (u64{static_cast<u32>(dst.info.format)} << 48) ^
                             (u64{src.info.size.width} << 36) ^
                             (u64{src.info.size.height} << 24) ^
                             (u64{dst.info.size.width} << 12) ^ dst.info.size.height ^
                             (u64{prepare_line} << 40) ^ (u64{src.info.num_samples} << 52) ^
                             (u64{dst.info.num_samples} << 60);
        PairVolume& volume = volumes[pair_key];
        if (volume.name.empty()) {
            volume.name = std::format("{} {}x{}{} -> {} {}x{}{} (prepare at line {})",
                                      static_cast<u32>(src.info.format), src.info.size.width,
                                      src.info.size.height,
                                      src.info.num_samples > 1
                                          ? std::format(" {}x MSAA", src.info.num_samples)
                                          : std::string{},
                                      static_cast<u32>(dst.info.format), dst.info.size.width,
                                      dst.info.size.height,
                                      dst.info.num_samples > 1
                                          ? std::format(" {}x MSAA", dst.info.num_samples)
                                          : std::string{},
                                      prepare_line);
        }
        volume.bytes += bytes;
        ++volume.count;
        const auto now = std::chrono::steady_clock::now();
        if (now - last_report >= std::chrono::seconds{1}) {
            last_report = now;
            std::vector<const PairVolume*> sorted;
            u64 total = 0;
            for (const auto& [k, v] : volumes) {
                sorted.push_back(&v);
                total += v.bytes;
            }
            std::ranges::sort(sorted, [](const PairVolume* a, const PairVolume* b) {
                return a->bytes > b->bytes;
            });
            const bool any_msaa = std::ranges::any_of(sorted, [](const PairVolume* v) {
                return v->name.find("MSAA") != std::string::npos;
            });
            if (total >= 64ULL << 20 || any_msaa) {
                std::string text;
                for (size_t i = 0; i < std::min<size_t>(sorted.size(), 6); ++i) {
                    text += std::format(" | {}: {} MiB x{}", sorted[i]->name,
                                        sorted[i]->bytes >> 20, sorted[i]->count);
                }
                LOG_INFO(HW_GPU, "Image copies last second: {} MiB{}", total >> 20, text);
            }
            volumes.clear();
        }
    }
    if (copy_kinds.size() < 256 && copy_kinds.emplace(key, 0).second) {
        LOG_INFO(HW_GPU,
                 "Image copy kind: {} {}x{} (gpu 0x{:x}) -> {} {}x{} (gpu 0x{:x}), {} regions, "
                 "first {}x{}x{} layers {}, {} KiB, rescaled {}",
                 src.info.format, src.info.size.width, src.info.size.height, src.gpu_addr,
                 dst.info.format, dst.info.size.width, dst.info.size.height, dst.gpu_addr,
                 copies.size(), first.extent.width, first.extent.height, first.extent.depth,
                 first.dst_subresource.num_layers, bytes / 1024,
                 True(src.flags & ImageFlagBits::Rescaled));
    }
}

template <class P>
void TextureCache<P>::CopyImage(ImageId dst_id, ImageId src_id, std::vector<ImageCopy> copies) {
    Image& dst = slot_images[dst_id];
    Image& src = slot_images[src_id];
    NoteWriteRecorded(dst, "image copy (alias sync)");
    if (dst.bcn) {
        // It can't take the guest's data: replaced by the guest's own image on its next use
        // (PrepareImageView), which takes its aliases' copies then.
        dst.bcn_replace = true;
        ImageNeedsCheck(dst);
        return;
    }
    if (src.bcn) {
        dst.used_by_commands = true;
        CopyFromGuestImage(dst, src, copies);
        return;
    }
    dst.used_by_commands = true;
    src.used_by_commands = true;
    const bool is_rescaled = True(src.flags & ImageFlagBits::Rescaled);
    if (is_rescaled) {
        ASSERT(True(dst.flags & ImageFlagBits::Rescaled));
        const bool both_2d{src.info.type == ImageType::e2D && dst.info.type == ImageType::e2D};
        const auto& resolution = Settings::values.resolution_info;
        for (auto& copy : copies) {
            copy.src_offset.x = resolution.ScaleUp(copy.src_offset.x);
            copy.dst_offset.x = resolution.ScaleUp(copy.dst_offset.x);
            copy.extent.width = resolution.ScaleUp(copy.extent.width);
            if (both_2d) {
                copy.src_offset.y = resolution.ScaleUp(copy.src_offset.y);
                copy.dst_offset.y = resolution.ScaleUp(copy.dst_offset.y);
                copy.extent.height = resolution.ScaleUp(copy.extent.height);
            }
        }
    }
    if (VideoCore::FrameDiag::Enabled()) {
        ReportImageCopy(dst, src, copies);
    }
    const auto dst_format_type = GetFormatType(dst.info.format);
    const auto src_format_type = GetFormatType(src.info.format);
    if (src_format_type == dst_format_type) {
        if constexpr (HAS_EMULATED_COPIES) {
            if (!runtime.CanImageBeCopied(dst, src)) {
                return runtime.EmulateCopyImage(dst, src, copies);
            }
        }
        return runtime.CopyImage(dst, src, copies);
    }
    UNIMPLEMENTED_IF(dst.info.type != ImageType::e2D);
    UNIMPLEMENTED_IF(src.info.type != ImageType::e2D);
    if (runtime.ShouldReinterpret(dst, src)) {
        return runtime.ReinterpretImage(dst, src, copies);
    }
    for (const ImageCopy& copy : copies) {
        UNIMPLEMENTED_IF(copy.dst_subresource.num_layers != 1);
        UNIMPLEMENTED_IF(copy.src_subresource.num_layers != 1);
        UNIMPLEMENTED_IF(copy.src_offset != Offset3D{});
        UNIMPLEMENTED_IF(copy.dst_offset != Offset3D{});

        const SubresourceBase dst_base{
            .level = copy.dst_subresource.base_level,
            .layer = copy.dst_subresource.base_layer,
        };
        const SubresourceBase src_base{
            .level = copy.src_subresource.base_level,
            .layer = copy.src_subresource.base_layer,
        };
        const SubresourceExtent dst_extent{.levels = 1, .layers = 1};
        const SubresourceExtent src_extent{.levels = 1, .layers = 1};
        const SubresourceRange dst_range{.base = dst_base, .extent = dst_extent};
        const SubresourceRange src_range{.base = src_base, .extent = src_extent};
        PixelFormat dst_format = dst.info.format;
        if (GetFormatType(src.info.format) == SurfaceType::DepthStencil &&
            GetFormatType(dst_format) == SurfaceType::ColorTexture &&
            BytesPerBlock(dst_format) == 4) {
            dst_format = PixelFormat::A8B8G8R8_UNORM;
        }
        const ImageViewInfo dst_view_info(ImageViewType::e2D, dst_format, dst_range);
        const ImageViewInfo src_view_info(ImageViewType::e2D, src.info.format, src_range);
        const auto [dst_framebuffer_id, dst_view_id] = RenderTargetFromImage(dst_id, dst_view_info);
        Framebuffer* const dst_framebuffer = &slot_framebuffers[dst_framebuffer_id];
        const ImageViewId src_view_id = FindOrEmplaceImageView(src_id, src_view_info);
        ImageView& dst_view = slot_image_views[dst_view_id];
        ImageView& src_view = slot_image_views[src_view_id];
        [[maybe_unused]] const Extent3D expected_size{
            .width = (std::min)(dst_view.size.width, src_view.size.width),
            .height = (std::min)(dst_view.size.height, src_view.size.height),
            .depth = (std::min)(dst_view.size.depth, src_view.size.depth),
        };
        const Extent3D scaled_extent = [is_rescaled, expected_size]() {
            if (!is_rescaled) {
                return expected_size;
            }
            const auto& resolution = Settings::values.resolution_info;
            return Extent3D{
                .width = resolution.ScaleUp(expected_size.width),
                .height = resolution.ScaleUp(expected_size.height),
                .depth = expected_size.depth,
            };
        }();
        UNIMPLEMENTED_IF(copy.extent != scaled_extent);

        runtime.ConvertImage(dst_framebuffer, dst_view, src_view);
    }
}

template <class P>
void TextureCache<P>::BindRenderTarget(ImageViewId* old_id, ImageViewId new_id) {
    if (*old_id == new_id) {
        return;
    }
    if (new_id) {
        const ImageViewBase& old_view = slot_image_views[new_id];
        // Depth-stencil images that download apart are read back when the guest reads them
        // (DownloadDepthStencil), not by the asynchronous image flush (which overlaps them).
        if (True(old_view.flags & ImageViewFlagBits::PreemtiveDownload) &&
            !slot_images[old_view.image_id].CanSplitDepthStencil()) {
            const PendingDownload new_download{true, 0, old_view.image_id};
            uncommitted_downloads.emplace_back(new_download);
        }
    }
    *old_id = new_id;
}

template <class P>
std::pair<FramebufferId, ImageViewId> TextureCache<P>::RenderTargetFromImage(
    ImageId image_id, const ImageViewInfo& view_info) {
    const ImageViewId view_id = FindOrEmplaceImageView(image_id, view_info);
    const ImageBase& image = slot_images[image_id];
    const bool is_rescaled = True(image.flags & ImageFlagBits::Rescaled);
    const bool is_color = GetFormatType(image.info.format) == SurfaceType::ColorTexture;
    const ImageViewId color_view_id = is_color ? view_id : ImageViewId{};
    const ImageViewId depth_view_id = is_color ? ImageViewId{} : view_id;
    Extent3D extent = MipSize(image.info.size, view_info.range.base.level);
    if (is_rescaled) {
        const auto& resolution = Settings::values.resolution_info;
        extent.width = resolution.ScaleUp(extent.width);
        if (image.info.type == ImageType::e2D) {
            extent.height = resolution.ScaleUp(extent.height);
        }
    }
    const u32 num_samples = image.info.num_samples;
    const auto [samples_x, samples_y] = SamplesLog2(num_samples);
    const FramebufferId framebuffer_id = GetFramebufferId(RenderTargets{
        .color_buffer_ids = {color_view_id},
        .depth_buffer_id = depth_view_id,
        .size = {extent.width >> samples_x, extent.height >> samples_y},
        .is_rescaled = is_rescaled,
    });
    return {framebuffer_id, view_id};
}

template <class P>
bool TextureCache<P>::ClearOverwrites(ImageViewId id, std::optional<size_t> color_index) {
    if (!id) {
        return true;
    }
    const ImageViewBase& image_view = slot_image_views[id];
    const ImageBase& image = slot_images[image_view.image_id];
    const auto& regs = maxwell3d->regs;
    const auto& clear = regs.clear_surface;
    // A clear writes one level of one layer.
    if (image.info.resources.levels > 1 || image.info.resources.layers > 1 || clear.layer != 0) {
        return false;
    }
    // Every channel, of this target: a clear writes the render target it names (and the
    // depth-stencil target for its depth and stencil parts), only the channels it selects.
    if (color_index) {
        if (clear.RT != *color_index || !clear.R || !clear.G || !clear.B || !clear.A) {
            return false;
        }
    } else {
        const auto type = VideoCore::Surface::GetFormatType(image.info.format);
        const bool has_depth = type == VideoCore::Surface::SurfaceType::Depth ||
                               type == VideoCore::Surface::SurfaceType::DepthStencil;
        const bool has_stencil = type == VideoCore::Surface::SurfaceType::Stencil ||
                                 type == VideoCore::Surface::SurfaceType::DepthStencil;
        if ((has_depth && !clear.Z) ||
            (has_stencil && (!clear.S || (regs.stencil_front_mask & 0xFF) != 0xFF))) {
            return false;
        }
    }
    // Every texel: the cleared area is the render area (the surface clip and every bound target,
    // the smallest of them) cut by the scissor if the clear uses it.
    const u32 width = image.info.size.width;
    const u32 height = image.info.size.height;
    if (regs.surface_clip.width < width || regs.surface_clip.height < height) {
        return false;
    }
    const auto covers = [&](ImageViewId target) {
        if (!target) {
            return true;
        }
        const ImageViewBase& view = slot_image_views[target];
        return view.size.width >= width && view.size.height >= height;
    };
    if (!std::ranges::all_of(render_targets.color_buffer_ids, covers) ||
        !covers(render_targets.depth_buffer_id)) {
        return false;
    }
    if (regs.clear_control.use_scissor != 0) {
        const auto& scissor = regs.scissor_test[0];
        if (scissor.min_x != 0 || scissor.min_y != 0 || scissor.max_x < width ||
            scissor.max_y < height) {
            return false;
        }
    }
    return true;
}

template <class P>
void TextureCache<P>::CreateChannel(struct Tegra::Control::ChannelState& channel) {
    VideoCommon::ChannelSetupCaches<TextureCacheChannelInfo>::CreateChannel(channel);
    const auto it = channel_map.find(channel.bind_id);
    auto* this_state = &channel_storage[it->second];
    const auto& this_as_ref = address_spaces[channel.memory_manager->GetID()];
    this_state->gpu_page_table = &gpu_page_table_storage[this_as_ref.storage_id * 2];
    this_state->sparse_page_table = &gpu_page_table_storage[this_as_ref.storage_id * 2 + 1];
}

/// Bind a channel for execution.
template <class P>
void TextureCache<P>::OnGPUASRegister([[maybe_unused]] size_t map_id) {
    gpu_page_table_storage.emplace_back();
    gpu_page_table_storage.emplace_back();
}

} // namespace VideoCommon
