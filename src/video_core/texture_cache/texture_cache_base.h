// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once
#include "video_core/host1x/vic_gpu.h"

#include <atomic>
#include <deque>
#include <limits>
#include <mutex>
#include <source_location>
#include <span>
#include <type_traits>
// TODO: find out which don't require stable iters
#include <chrono>
#include <string_view>
#include <cstdlib>
#include <unordered_map>
#include <unordered_set>
#include "common/container/unordered_map.h"
#include "common/container/unordered_set.h"
#include <vector>
#include <boost/container/small_vector.hpp>
#include <boost/container/static_vector.hpp>
#include <queue>

#include "common/common_types.h"
#include "common/hash.h"
#include "common/literals.h"
#include "common/lru_cache.h"
#include <ranges>
#include "common/scratch_buffer.h"
#include "common/slot_vector.h"
#include "common/thread_worker.h"
#include "video_core/compatible_formats.h"
#include "video_core/control/channel_state_cache.h"
#include "video_core/delayed_destruction_ring.h"
#include "video_core/engines/fermi_2d.h"
#include "video_core/surface.h"
#include "video_core/texture_cache/descriptor_table.h"
#include "video_core/texture_cache/bcn_cache.h"
#include "video_core/texture_cache/image_base.h"
#include "video_core/texture_cache/image_info.h"
#include "video_core/texture_cache/image_view_base.h"
#include "video_core/texture_cache/render_targets.h"
#include "video_core/texture_cache/types.h"
#include "video_core/textures/texture.h"

namespace Tegra {
namespace Control {
struct ChannelState;
}
} // namespace Tegra

namespace VideoCommon {

using Tegra::Texture::TICEntry;
using Tegra::Texture::TSCEntry;
using VideoCore::Surface::PixelFormat;
using namespace Common::Literals;

struct ImageViewInOut {
    u32 index{};
    bool blacklist{};
    /// Bound as a storage image (Vulkan: its image gets storage usage, Image::AddStorageUsage).
    bool storage{};
    /// Takes the id resolved for the previous entry instead of looking up `index`.
    bool copy_previous{};
    ImageViewId id{};
    /// An element of a texture array (a descriptor with count > 1) rather than a single binding.
    /// The sampler header index paired with `index` (GPU texture table verification).
    u32 sampler_index{};
    /// The binding can read a view of the top-left part of a larger image (surface model):
    /// a single 2D texture of a graphics shader with surface model support, or an entry of a GPU
    /// table array (both clamp to the logical size). Others, storage images included (their
    /// reads past the edge return zero), get an image of the texture's own (ExactImageView).
    bool logical_ok{};
    /// Diagnostics: why a graphics binding can't (bit 0 array, 1 not 2D, 2 multisample, 3 stage
    /// without surface model support).
    u8 logical_reason{};
};

struct AsyncDecodeContext {
    ImageId image_id;
    Common::ScratchBuffer<u8> decoded_data;
    boost::container::small_vector<BufferImageCopy, 16> copies;
    std::mutex mutex;
    std::atomic_bool complete;
};

using TextureCacheGPUMap = ::Common::unordered_map<u64, std::vector<ImageId>, Common::IdentityHash<u64>>;

class TextureCacheChannelInfo : public ChannelInfo {
public:
    TextureCacheChannelInfo() = delete;
    TextureCacheChannelInfo(Tegra::Control::ChannelState& state) noexcept;
    TextureCacheChannelInfo(const TextureCacheChannelInfo& state) = delete;
    TextureCacheChannelInfo& operator=(const TextureCacheChannelInfo&) = delete;

    DescriptorTable<TICEntry> graphics_image_table;
    DescriptorTable<TSCEntry> graphics_sampler_table;
    DescriptorTable<TICEntry> compute_image_table;
    DescriptorTable<TSCEntry> compute_sampler_table;

    // TODO: still relies on bad iterators :(
    std::unordered_map<TICEntry, ImageViewId> image_views;
    std::unordered_map<TSCEntry, SamplerId> samplers;

    TextureCacheGPUMap* gpu_page_table = nullptr;
    TextureCacheGPUMap* sparse_page_table = nullptr;
};

template <class P>
class TextureCache : public VideoCommon::ChannelSetupCaches<TextureCacheChannelInfo> {
    /// Address shift for caching images into a hash table
    static constexpr u64 YUZU_PAGEBITS = 20;

    /// Implement blits as copies between framebuffers
    static constexpr bool FRAMEBUFFER_BLITS = P::FRAMEBUFFER_BLITS;
    /// True when some copies have to be emulated
    static constexpr bool HAS_EMULATED_COPIES = P::HAS_EMULATED_COPIES;
    /// True when the API can provide info about the memory of the device.
    static constexpr bool HAS_DEVICE_MEMORY_INFO = P::HAS_DEVICE_MEMORY_INFO;
    /// True when the API can do asynchronous texture downloads.
    static constexpr bool IMPLEMENTS_ASYNC_DOWNLOADS = P::IMPLEMENTS_ASYNC_DOWNLOADS;

    static constexpr size_t UNSET_CHANNEL{(std::numeric_limits<size_t>::max)()};

#ifdef YUZU_LEGACY
    static constexpr s64 TARGET_THRESHOLD = 3_GiB;
#else
    static constexpr s64 TARGET_THRESHOLD = 4_GiB;
#endif

    static constexpr s64 DEFAULT_EXPECTED_MEMORY = 1_GiB + 125_MiB;
    static constexpr s64 DEFAULT_CRITICAL_MEMORY = 1_GiB + 625_MiB;
    static constexpr u64 HEAP_PRESSURE_HEADROOM = 512_MiB;
    /// Sparse images at least this large (guest size) are only collected under real device
    /// memory pressure, after LARGE_IMAGE_IDLE_FRAMES without use.
    static constexpr u64 LARGE_IMAGE_BYTES = 64_MiB;
    static constexpr u64 LARGE_IMAGE_IDLE_FRAMES = 600;
    /// More pending ranges than this and a partial refresh becomes a whole one.
    static constexpr size_t MAX_PARTIAL_RANGES = 65536;
    static constexpr size_t GC_EMERGENCY_COUNTS = 2;

    using Runtime = typename P::Runtime;
    using Image = typename P::Image;
    using ImageAlloc = typename P::ImageAlloc;
    using ImageView = typename P::ImageView;
    using Sampler = typename P::Sampler;
    using Framebuffer = typename P::Framebuffer;
    using AsyncBuffer = typename P::AsyncBuffer;
    using BufferType = typename P::BufferType;

    struct PendingUnswizzle {
        ImageId image_id;
        VideoCommon::ImageInfo info;
        size_t current_offset = 0;
        size_t total_size = 0;
        AsyncBuffer staging_buffer;
        size_t last_submitted_offset = 0;
        size_t bytes_per_slice;
        bool initialized = false;
    };

    struct BlitImages {
        ImageId dst_id;
        ImageId src_id;
        PixelFormat dst_format;
        PixelFormat src_format;
    };

public:
    explicit TextureCache(Runtime&, Tegra::MaxwellDeviceMemoryManager&);

    /// Notify the cache that a new frame has been queued
    void TickFrame();

    /// A draw samples this view (bound alone, or from an array without read feedback).
    void NoteSampled(ImageViewId id);
    /// Position in the order of guest writes and draws (read feedback).
    [[nodiscard]] u64 NextAccessSeq() noexcept {
        return ++access_seq;
    }
    /// Position of the last guest write to any image's texels.
    [[nodiscard]] u64 LastWriteSeq() const noexcept {
        return last_write_seq;
    }
    /// The GPU reports that a draw at access_seq read these levels of an image.
    void NoteFeedbackRead(ImageId id, u64 serial, u64 seq, u32 levels);
    /// The image's creation serial, for read feedback.
    [[nodiscard]] u64 ImageSerial(ImageId id) const noexcept {
        return slot_images[id].serial;
    }

    /// Return a constant reference to the given image view id
    [[nodiscard]] const ImageView& GetImageView(ImageViewId id) const noexcept;

    /// Return a reference to the given image view id
    [[nodiscard]] ImageView& GetImageView(ImageViewId id) noexcept;

    /// Get the imageview from the graphics descriptor table in the specified index
    [[nodiscard]] ImageView& GetImageView(u32 index) noexcept;

    /// Mark an image as modified from the GPU
    void MarkModification(ImageId id) noexcept;

    /// Changes whenever the guest's render target setup does.
    [[nodiscard]] u64 RenderTargetsSerial() const noexcept {
        return render_targets_serial;
    }

    /// What writes an image on the GPU, kept per image for diagnostics (alias copies).
    enum class WriteSource : u8 { Unknown, RenderTarget, Blit, BufferCopy, DmaUpload, ShaderStore };
    void MarkModification(ImageId id, WriteSource source) noexcept {
        write_source = source;
        MarkModification(id);
        write_source = WriteSource::Unknown;
    }
    void SetWriteSource(WriteSource source) noexcept {
        write_source = source;
    }

    /// Fill image_view_ids with the graphics/compute images in indices
    void FillImageViews(std::span<ImageViewInOut> views, bool compute, bool blacklist = true);

    /// Handle feedback loops during draws.
    void CheckFeedbackLoop(std::span<const ImageViewInOut> views);
    /// After a draw's feedback checks: whether it writes its depth or stencil attachment (later
    /// reads of it in the render pass then need a barrier).
    void NoteDrawDepthStencilWrite(bool writes) noexcept;
    /// The guest's texture barrier (later draws may read what earlier ones wrote to the render
    /// targets): returns false when it must end the render pass now; otherwise it does so only
    /// before a later draw of this render pass that samples a bound attachment.
    [[nodiscard]] bool DeferTextureBarrier();
    /// A depth or stencil clear inside a render pass: a write later reads of the attachment wait
    /// for.
    void NoteDepthStencilClear() noexcept {
        depth_clear_unseen = true;
    }

    /// Image of the bound depth-stencil attachment, or an invalid id when none is bound
    [[nodiscard]] ImageId ActiveDepthImage() const noexcept {
        return (rt_active_mask & (1u << NUM_RT)) != 0 ? rt_depth_image_id : ImageId{};
    }

    [[nodiscard]] Image& GetImage(ImageId id) noexcept {
        return slot_images[id];
    }

    [[nodiscard]] Runtime& GetRuntime() noexcept {
        return runtime;
    }

    /// Get the sampler from the graphics/compute descriptor table in the specified index
    Sampler* GetSampler(u32 index, bool compute);

    /// Get the sampler id from the graphics/compute descriptor table in the specified index
    SamplerId GetSamplerId(u32 index, bool compute);

    /// Return a constant reference to the given sampler id
    [[nodiscard]] const Sampler& GetSampler(SamplerId id) const noexcept;

    /// Return a reference to the given sampler id
    [[nodiscard]] Sampler& GetSampler(SamplerId id) noexcept;

    /// Refresh the state for graphics/compute image view and sampler descriptors
    void SynchronizeDescriptors(bool compute);

    /// The guest invalidated its texture header cache or its sampler cache: entries are read
    /// from memory again on their next use.
    void DescriptorCacheInvalidated(bool sampler);

    /// Diagnostics (EDEN_BINDLESS_COST): graphics table reads from memory and trusted, written
    /// table pages, guest header/sampler cache invalidations, remapped pages, tracked pages.
    struct DescriptorTableStats {
        u64 tic_memory_reads, tic_trusted_reads, tsc_memory_reads, tsc_trusted_reads;
        u64 prepared_reads, unprepared_reads; ///< texture reads that skipped / did the prepare
        /// GPU table model: texture reads of entries without attention (verified, and those
        /// that didn't match), with attention, and entries cleared
        u64 model_checks, model_mismatches, model_flagged, model_cleared;
        u64 model_mapping_changes, trusted_mismatches;
        u64 page_writes, header_invalidations, sampler_invalidations, remaps, tracked_pages;
    };
    [[nodiscard]] DescriptorTableStats TakeDescriptorTableStats();

    /// Descriptor table entries read with a value they didn't have at their last read (or for
    /// the first time since the table was refreshed), counted for the EDEN_FRAME_DIAG reuse report.
    [[nodiscard]] u64 DescriptorEntryChanges() const noexcept {
        return descriptor_entry_changes;
    }

    /// EDEN_BINDLESS_COST: what a persistent texture table would involve (graphics, GPU thread).
    /// Times are taken on one draw in 32 (`timing`), counts on every draw.
    /// Downloads recorded by a garbage collector sweep, written to guest memory after it.
    struct GcDownload {
        GPUVAddr gpu_addr;
        ImageInfo layout;
        boost::container::small_vector<BufferImageCopy, 16> copies;
        std::span<u8> data;
    };
    std::vector<GcDownload> gc_downloads;
    void CheckFeedbackLoopImpl(std::span<const ImageViewInOut> views);
    /// Whether a draw of the render pass being recorded wrote depth or stencil (since the last
    /// barrier ending it): reads of the depth attachment then need one.
    [[nodiscard]] bool DepthWrittenInPass() const noexcept;
    [[nodiscard]] bool SamplesBoundAttachment(std::span<const ImageViewInOut> views) const;
    static constexpr u64 NO_PASS = ~0ULL;
    u64 depth_write_pass = NO_PASS;      ///< RenderPassEnds() when depth was last written
    bool depth_clear_unseen = false;     ///< a depth clear no barrier has followed yet
    u64 texture_barrier_pass = NO_PASS;  ///< RenderPassEnds() of a deferred texture barrier
    /// Images the garbage collector removes once their download (recorded at `tick`) is done,
    /// unless they are used, written or CPU-modified in the meantime.
    struct PendingEviction {
        ImageId id;
        u64 serial;
        u64 tick;
        u64 modification_tick;
        u64 last_use_tick;
        GcDownload download;
        /// Held (deferred) until written to guest memory, so no other download reuses it.
        std::optional<decltype(std::declval<Runtime&>().DownloadStagingBuffer(0, true))> staging;
    };
    std::vector<PendingEviction> pending_evictions;
    void FinishPendingEvictions();

    struct TableDiag {
        bool enabled;
        bool timing;
        bool draw_saw_change;
        u64 timed_draws, config_ns, sampler_ns, fill_ns; ///< timed draws: texture loop, its
                                                       ///< sampler lookups, FillImageViews
        u64 tic_read_ns, view_lookup_ns, mark_ns, prepare_ns; ///< timed draws, in FillImageViews
        u64 tic_reads, tic_content_changes, tic_generation_misses, view_changes;
        u64 tsc_reads, tsc_content_changes;
        u64 dirty_prepares, alias_syncs, table_invalidations, images_deleted;
        u64 draws_with_content_change;
        u64 timed_samplers, timed_elements; ///< clock reads to subtract from the timed phases
        /// GPU writes to images that have aliases (by kind of write), the distinct images among
        /// them, alias syncs run and those that copied.
        std::array<u64, 6> aliased_writes;
        std::unordered_set<const void*> aliased_written;
        u64 alias_syncs_run, alias_syncs_copying, alias_copies;
        /// Alias copies by kind: formats, sizes, same address, and what last wrote the source.
        std::unordered_map<std::string, u64> alias_copy_kinds;
        /// GPU table measurements: guest texture data cache invalidations and frames; images
        /// made CPU-dirty (and their bytes) against refreshes done; aliases that a sync at
        /// invalidations / render target changes would copy (pending since their source's
        /// last write).
        u64 data_cache_invalidations, frames;
        u64 cpu_dirty, cpu_dirty_bytes, refreshes, refresh_bytes;
        std::unordered_set<const void*> cpu_dirty_images;
        std::unordered_set<const void*> pending_alias_invalidation, pending_alias_rt_change;
        u64 alias_flush_invalidation, alias_flush_rt_change;
        /// ...of the CPU-dirty images, those a texture read prepared before (in the table)
        u64 cpu_dirty_read, cpu_dirty_read_bytes;
        std::unordered_set<const void*> cpu_dirty_read_images;
        std::vector<u64> used_tic, used_tsc; ///< bitsets of the indices read since the last log
    };
    TableDiag table_diag{.enabled = std::getenv("EDEN_BINDLESS_COST") != nullptr};

    void NoteCpuDirty(const ImageBase& image) {
        if (table_diag.enabled) {
            ++table_diag.cpu_dirty;
            table_diag.cpu_dirty_bytes += image.guest_size_bytes;
            table_diag.cpu_dirty_images.insert(&image);
            if (image.slot_index < image_states.size() &&
                image_states[image.slot_index].prepared_frame != ~0ULL) {
                ++table_diag.cpu_dirty_read;
                table_diag.cpu_dirty_read_bytes += image.guest_size_bytes;
                table_diag.cpu_dirty_read_images.insert(&image);
            }
        }
    }
    /// The guest invalidated its texture data cache (TableDiag).
    void NoteDataCacheInvalidation() {
        if (table_diag.enabled) {
            ++table_diag.data_cache_invalidations;
            table_diag.alias_flush_invalidation += table_diag.pending_alias_invalidation.size();
            table_diag.pending_alias_invalidation.clear();
        }
    }

    static void MarkTableDiagUse(std::vector<u64>& bits, u32 index) {
        if (bits.size() <= index / 64) {
            bits.resize(index / 64 + 1);
        }
        bits[index / 64] |= u64{1} << (index % 64);
    }

    /// Graphics texture and sampler header table sizes (limits + 1).
    [[nodiscard]] std::pair<u32, u32> GraphicsTableSizes() const noexcept {
        return {channel_state->graphics_image_table.current_limit + 1,
                channel_state->graphics_sampler_table.current_limit + 1};
    }

    /// Updates the Render Targets if they can be rescaled
    /// @retval True if the Render Targets have been rescaled.
    bool RescaleRenderTargets();

    /// Update bound render targets and upload memory if necessary
    /// @param is_clear True when the render targets are being used for clears
    void UpdateRenderTargets(bool is_clear);

    /// Find a framebuffer with the currently bound render targets
    /// UpdateRenderTargets should be called before this
    Framebuffer* GetFramebuffer();

    /// Mark images in a range as modified from the CPU
    void WriteMemory(DAddr cpu_addr, size_t size);

    bool AccelerateVic(const Tegra::Host1x::VicGpuJob& job,
                       const std::function<bool(std::span<Image*>)>& render);

    /// Replaces the contents of the images fully inside a range that a GPU buffer wrote, with the
    /// data of that buffer
    template <typename BufferHandle>
    void UpdateImagesFromBuffer(DAddr cpu_addr, size_t size, BufferHandle buffer,
                                u64 buffer_offset);

    /// Download contents of host images to guest memory in a region
    void DownloadMemory(DAddr cpu_addr, size_t size);

    std::optional<VideoCore::RasterizerDownloadArea> GetFlushArea(DAddr cpu_addr, u64 size);

    /// Remove images in a region
    void UnmapMemory(DAddr cpu_addr, size_t size);

    /// Remove images in a region
    void UnmapGPUMemory(size_t as_id, GPUVAddr gpu_addr, size_t size);

    /// Blit an image with the given parameters
    bool BlitImage(const Tegra::Engines::Fermi2D::Surface& dst,
                   const Tegra::Engines::Fermi2D::Surface& src,
                   const Tegra::Engines::Fermi2D::Config& copy);

    /// Try to find a cached image view in the given CPU address
    [[nodiscard]] std::pair<ImageView*, bool> TryFindFramebufferImageView(
        const Tegra::FramebufferConfig& config, DAddr cpu_addr);

    /// Return true when there are uncommitted images to be downloaded
    [[nodiscard]] bool HasUncommittedFlushes() const noexcept;

    /// Return true when the caller should wait for async downloads
    [[nodiscard]] bool ShouldWaitAsyncFlushes() const noexcept;

    /// Commit asynchronous downloads
    void CommitAsyncFlushes();

    /// Pop asynchronous downloads
    void PopAsyncFlushes();

    [[nodiscard]] ImageId DmaImageId(const Tegra::DMA::ImageOperand& operand, bool is_upload);

    /// Queues an async readback of a D24S8 region into guest memory, with depth and stencil
    /// downloaded separately and repacked when the download completes.
    bool DownloadDepthStencilToGuest(Image* image, const BufferImageCopy& copy, GPUVAddr address,
                                     size_t size);

    [[nodiscard]] std::pair<Image*, BufferImageCopy> DmaBufferImageCopy(
        const Tegra::DMA::ImageCopy& copy_info, const Tegra::DMA::BufferOperand& buffer_operand,
        const Tegra::DMA::ImageOperand& image_operand, ImageId image_id, bool modifies_image);

    void DownloadImageIntoBuffer(Image* image, BufferType buffer, size_t buffer_offset,
                                 std::span<const VideoCommon::BufferImageCopy> copies,
                                 GPUVAddr address = 0, size_t size = 0);

    /// Return true when a CPU region is modified from the GPU
    [[nodiscard]] bool IsRegionGpuModified(DAddr addr, size_t size);

    [[nodiscard]] bool IsRescaling() const noexcept;

    [[nodiscard]] bool IsRescaling(const ImageViewBase& image_view) const noexcept;

    /// Create channel state.
    void CreateChannel(Tegra::Control::ChannelState& channel) final override;

    /// Prepare an image to be used
    void PrepareImage(ImageId image_id, bool is_modification, bool invalidate,
                      std::source_location location = std::source_location::current());
    /// Diagnostics: the code line of the PrepareImage running (copy volume by caller).
    u32 prepare_line = 0;

    std::recursive_mutex mutex;

private:
    /// Iterate over all page indices in a range
    template <typename Func>
    static void ForEachCPUPage(DAddr addr, size_t size, Func&& func) {
        static constexpr bool RETURNS_BOOL = std::is_same_v<std::invoke_result<Func, u64>, bool>;
        const u64 page_end = (addr + size - 1) >> YUZU_PAGEBITS;
        for (u64 page = addr >> YUZU_PAGEBITS; page <= page_end; ++page) {
            if constexpr (RETURNS_BOOL) {
                if (func(page)) {
                    break;
                }
            } else {
                func(page);
            }
        }
    }

    template <typename Func>
    static void ForEachGPUPage(GPUVAddr addr, size_t size, Func&& func) {
        static constexpr bool RETURNS_BOOL = std::is_same_v<std::invoke_result<Func, u64>, bool>;
        const u64 page_end = (addr + size - 1) >> YUZU_PAGEBITS;
        for (u64 page = addr >> YUZU_PAGEBITS; page <= page_end; ++page) {
            if constexpr (RETURNS_BOOL) {
                if (func(page)) {
                    break;
                }
            } else {
                func(page);
            }
        }
    }

    void OnGPUASRegister(size_t map_id) final override;

    /// Runs the Garbage Collector.
    void RunGarbageCollector();

    /// Find or create an image view in the guest descriptor table
    ImageViewId VisitImageView(u32 index, bool compute);

public:
    /// GPU texture table draws (Vulkan, TextureDescriptor::gpu_table arrays). A draw touches the
    /// handle of each element its table arrays can read: entries needing attention are resolved
    /// (sampler entries now, texture entries by TableResolveTouched, which prepares their images
    /// as reads do), and the texture header indices are kept for TableDepthReads.
    void TableBeginDraw() noexcept {
        table_touched.clear();
        table_touched_noted.clear();
        table_reads.clear();
    }
    /// `note_sampled`: the stage has no read feedback, so resolving the texture entry counts as
    /// sampling it (NoteSampled); with feedback only the GPU's report does.
    void TableTouch(u32 texture_index, u32 sampler_index, bool note_sampled) {
        const auto& images = channel_state->graphics_image_table;
        if (texture_index <= images.current_limit) {
            table_reads.push_back(texture_index);
            if (images.NeedsAttention(texture_index)) {
                // Table arrays read logical sizes from the slots (surface model), so an entry
                // may be the top-left part of a larger image.
                table_touched.push_back({.index = texture_index, .logical_ok = true});
                table_touched_noted.push_back(note_sampled);
            }
        }
        const auto& samplers = channel_state->graphics_sampler_table;
        if (sampler_index <= samplers.current_limit && samplers.NeedsAttention(sampler_index)) {
            (void)GetSamplerId(sampler_index, false);
        }
    }
    /// Resolves the touched texture entries; returns them (their views, for feedback checks).
    std::span<const ImageViewInOut> TableResolveTouched() {
        FillImageViews(std::span(table_touched.data(), table_touched.size()), false, false);
        for (size_t i = 0; i < table_touched.size(); ++i) {
            if (table_touched_noted[i]) {
                NoteSampled(table_touched[i].id);
            }
        }
        return table_touched;
    }
    /// Texture header indices this draw's table arrays read whose view is of the bound depth
    /// image (another view than the attachment's), with those views.
    void TableDepthReads(std::vector<std::pair<u32, ImageViewId>>& out) const;
    /// Whether the draw reads a bound render target or depth image through the GPU texture table.
    [[nodiscard]] bool TableReadsBoundAttachment() const;

    /// The draw's GPU texture table reads (table_reads) of an image: element index and view.
    void TableImageReads(ImageId image_id, std::vector<std::pair<u32, ImageViewId>>& out) const;

    /// Color target slots sampled while rendered, rendered in the feedback loop layout
    /// (NoteColorTargetReads; cleared when the render targets change).
    [[nodiscard]] u32 FeedbackTargetMask() const noexcept {
        return feedback_rt_mask;
    }

    /// Whether the last draw (NoteColorTargetReads) sampled a target rendered in the feedback
    /// loop layout (diagnostics).
    [[nodiscard]] bool FeedbackReadThisDraw() const noexcept {
        return feedback_read_this_draw;
    }

    /// Color target slots the last draw (NoteColorTargetReads) samples while they are bound,
    /// whatever the layout (diagnostics: EDEN_FEEDBACK_CLASSIFY).
    [[nodiscard]] u32 FeedbackReadSlotsThisDraw() const noexcept {
        return feedback_read_slots;
    }

    /// The image of a bound color target (UpdateRenderTargets).
    [[nodiscard]] ImageId RenderTargetImage(size_t index) const noexcept {
        return rt_image_id[index];
    }
    /// Marks bound color targets this draw samples (ImageBase::read_while_attached).
    void NoteColorTargetReads(std::span<const ImageViewInOut> views);
    /// Replaces the images NoteColorTargetReads marked with uncompressed ones.
    void ReplacePendingCompressed();
    /// Whether depth or stencil was written in the render pass being recorded since it began
    /// (a barrier before reads of the depth attachment is needed only then).
    [[nodiscard]] bool DepthFeedbackBarrierNeeded() const noexcept {
        return DepthWrittenInPass();
    }
    /// A barrier ended the render pass (writes before it are visible to reads after it).
    void NoteFeedbackBarrier() noexcept {
        depth_clear_unseen = false;
    }
    /// The version of the channel's slot map for this draw (GpuTextureTable::Publish).
    [[nodiscard]] std::optional<u32> TablePublish();
    /// The view the slot map holds for a texture header index a table array reads (after
    /// TableResolveTouched): the null view past the table's limit, as the shader reads there.
    [[nodiscard]] ImageViewId TableEntryView(u32 index) const noexcept {
        const auto& table = channel_state->graphics_image_table;
        return index <= table.current_limit ? ImageViewId{table.entries[index].table_view}
                                            : NULL_IMAGE_VIEW_ID;
    }
    void TableMarkAttention(u32 index) noexcept {
        channel_state->graphics_image_table.MarkAttention(index);
    }
    [[nodiscard]] size_t CurrentChannelId() const noexcept {
        return static_cast<size_t>(current_channel_id);
    }

    /// GPU texture table: whether the graphics entry's table copy can be used as is, and its
    /// slot.
    [[nodiscard]] bool TextureEntryReady(u32 index) const noexcept {
        const auto& table = channel_state->graphics_image_table;
        return index <= table.current_limit && !table.NeedsAttention(index);
    }
    [[nodiscard]] u32 TextureEntrySlot(u32 index) const noexcept {
        return channel_state->graphics_image_table.entries[index].table_slot;
    }
    [[nodiscard]] bool SamplerEntryReady(u32 index) const noexcept {
        const auto& table = channel_state->graphics_sampler_table;
        return index <= table.current_limit && !table.NeedsAttention(index);
    }

private:
    /// The full resolution of a texture header (VisitImageView); `trusted`: the result stays
    /// valid until an event marks the entry (GPU table model).
    ImageViewId ResolveImageView(u32 index, bool compute, bool& trusted);
    SamplerId ResolveSamplerId(u32 index, bool compute, bool& trusted);

    /// Find or create a framebuffer with the given render target parameters
    FramebufferId GetFramebufferId(const RenderTargets& key);

    /// Refresh the contents (pixel data) of an image
    [[nodiscard]] bool IsDownloadable(const ImageBase& image) const noexcept;

    /// `covered`: texels the alias copies about to run overwrite. Guest data is uploaded only
    /// for the swizzle blocks they don't cover entirely (none when they cover everything);
    /// everything else a refresh does still is.
    void RefreshContents(Image& image, ImageId image_id, std::span<const TexelRect> covered = {});
    /// The texels of a single-level, single-layer 2D image that the alias's copies write.
    void AddAliasCopyRects(const Image& image, const AliasedImage& aliased,
                           std::vector<TexelRect>& rects) const;
    /// Those of the aliases SynchronizeAliases would copy now (modified after the image).
    [[nodiscard]] std::vector<TexelRect> AliasCopyRects(const Image& image) const;
    /// Whether one copy from the alias covers the whole image, so whatever it held is lost.
    [[nodiscard]] bool AliasCopyCovers(const Image& image, const AliasedImage& aliased) const;

    /// Uploads only the given byte ranges of a sparse image; false when its layout isn't one
    /// UnswizzleImageRanges handles (the caller then uploads all of it).
    bool TryPartialRefresh(Image& image, std::span<const std::pair<u64, u64>> ranges);
    bool TryPartialRefreshBatch(Image& image, std::span<const std::pair<u64, u64>> ranges);

    /// A GPU-decoded ASTC image whose refreshes can decode only the block rows written.
    [[nodiscard]] bool IsPartialAstcRefreshable(const Image& image) const;

    /// Decodes only the block rows of each level that `ranges` (bytes from gpu_addr) touch;
    /// false when a whole upload is needed.
    bool TryPartialAstcRefresh(Image& image, std::span<const std::pair<u64, u64>> ranges);

    /// For a mostly unmapped sparse image: zero-fills it on the GPU and uploads only its mapped
    /// pages. False when it doesn't apply (the caller uploads all of it).
    bool TryUploadMappedPagesOnly(Image& image);

    /// Records a range of a partially refreshed image, falling back to a whole refresh when
    /// there are too many.
    void AddPartialRange(Image& image, ImageId image_id, u64 begin, u64 end);

    /// Refreshes a sparse resident image: binds tiles to newly mapped pages and unbinds them
    /// from unmapped ones, then uploads the pages that were bound now or are in `dirty`
    /// (every mapped page when `dirty` is null).
    void RefreshSparseResident(Image& image, const std::vector<std::pair<u64, u64>>* dirty);

    /// Rebuilds a registered sparse image's CPU page views from its current GPU mapping.
    void RefreshSparseRegistration(Image& image, ImageId image_id);

    /// Upload data from guest to an image
    template <typename StagingBuffer>
    void UploadImageContents(Image& image, StagingBuffer& staging_buffer);

    /// Logs ASTC uploads whose data looks like unwritten memory (EDEN_TEX_GARBAGE=1).
    void ReportAstcGarbage(const Image& image, std::span<const u8> data, bool partial = false);

    /// The BCn cache entry that can replace a new ASTC image (BcnCacheDir), and which of its
    /// levels the guest already holds; no entry when there is none.
    [[nodiscard]] BcnCreation FindBcnReplacement(const ImageInfo& info, GPUVAddr gpu_addr);
    /// The BCn cache entry whose texture the guest data at gpu_addr is, whole and exactly
    /// (usable by this GPU), or nullptr.
    /// The entry equal to the guest texture in every level or, failing that, in levels
    /// [levels_first, levels_end) (the ones its views can sample; the others may still be
    /// streaming in).
    [[nodiscard]] BcnMatch MatchBcnEntry(const ImageInfo& info, GPUVAddr gpu_addr,
                                         u32 levels_first = 0, u32 levels_end = ~0U);
    /// A BCn image's levels [first, end) are about to be sampled: those not verified yet must
    /// equal its entry's, or the image is replaced (bcn_replace) before the view is used.
    void VerifyBcnLevels(Image& image, u32 first, u32 end);
    /// Whether an upload unswizzles on the GPU (see UploadImageContents).
    [[nodiscard]] bool UseGpuUnswizzle(const Image& image) const;
    /// From this size, as where the CPU unswizzle starts splitting the work over threads.
    static constexpr u64 GPU_UNSWIZZLE_2D_MIN_BYTES = 512_KiB;
    /// A BCn replacement holds the cache's blocks (BC7, BC1...) where its guest texture has ASTC
    /// ones: it is for sampling only. Copies and blits never read or write it as guest data.
    /// Removes a BCn image now (its data is its guest memory), so a new lookup makes the guest's
    /// own image. Returns whether it was one.
    bool DropBcnImage(ImageId image_id);
    /// Copies into dst what src's guest data holds, decoded as the guest's own image of it holds
    /// it: a copy from a BCn replacement reads that instead of the cache's blocks.
    void CopyFromGuestImage(Image& dst, const Image& src, std::span<const ImageCopy> copies);
    /// Set while a lookup must not make BCn replacements (one for a blit, say).
    bool bcn_creation_blocked = false;
    /// The level range of the texture header whose view is being made (CreateImageView), for
    /// the BCn lookup of an image made for it.
    u32 creating_view_levels_first = 0;
    u32 creating_view_levels_end = ~0U;
    /// Whether the BCn cache has an entry for exactly this guest data (whatever its format).
    [[nodiscard]] bool BcnCacheHolds(const ImageInfo& info, std::span<const u8> guest);

    /// Uploads a BcnCached image from the cache, or marks it stale when its data isn't cached.
    void RefreshBcnImage(Image& image);

    /// BCn cache export of complete ASTC textures (BcnExportDir).
    void MaybeExportAstc(Image& image, std::span<const u8> guest);
    /// Exports the candidates whose guest data stayed the same for a while (see MaybeExportAstc).
    void ExportStableAstc();

    /// Create a new image view from a guest descriptor
    [[nodiscard]] ImageViewId CreateImageView(const TICEntry& config);

    /// Find or create an image from the given parameters
    [[nodiscard]] ImageId FindOrInsertImage(const ImageInfo& info, GPUVAddr gpu_addr,
                                            RelaxedOptions options = RelaxedOptions{});

    /// Find an image from the given parameters
    [[nodiscard]] ImageId FindImage(const ImageInfo& info, GPUVAddr gpu_addr,
                                    RelaxedOptions options);

    /// Create an image from the given parameters
    [[nodiscard]] ImageId InsertImage(const ImageInfo& info, GPUVAddr gpu_addr,
                                      RelaxedOptions options);

    /// Synchronously downloads a D24S8 image with depth and stencil in separate regions
    void DownloadDepthStencil(Image& image);
    /// DownloadDepthStencil of a rescaled image: from the scaled image, point-sampled on the CPU.
    void DownloadScaledDepthStencil(Image& image);

    /// Create a new image and join perfectly matching existing images
    /// Remove joined images from the cache
    [[nodiscard]] ImageId JoinImages(const ImageInfo& info, GPUVAddr gpu_addr, DAddr cpu_addr);

    [[nodiscard]] ImageId FindDMAImage(const ImageInfo& info, GPUVAddr gpu_addr);
    /// Surface model: the image holding a copy engine surface without an image of its layout.
    [[nodiscard]] ImageId FindSurfaceDmaImage(const ImageInfo& info, GPUVAddr gpu_addr,
                                              bool is_upload);

    /// Return a blit image pair from the given guest blit parameters
    [[nodiscard]] std::optional<BlitImages> GetBlitImages(
        const Tegra::Engines::Fermi2D::Surface& dst, const Tegra::Engines::Fermi2D::Surface& src,
        const Tegra::Engines::Fermi2D::Config& copy);

    /// Find or create a sampler from a guest descriptor sampler
    [[nodiscard]] SamplerId FindSampler(const TSCEntry& config, bool compute);

    /// Find or create an image view for the given color buffer index
    [[nodiscard]] ImageViewId FindColorBuffer(size_t index);

    /// Find or create an image view for the depth buffer
    [[nodiscard]] ImageViewId FindDepthBuffer();

    /// Find or create a view for a render target with the given image parameters
    [[nodiscard]] ImageViewId FindRenderTargetView(const ImageInfo& info, GPUVAddr gpu_addr);

    /// Find an image with the same guest memory layout as a render target, whose size differs
    /// only within the layout's padding and covers the surface clip
    [[nodiscard]] ImageId FindSameLayoutRenderTarget(const ImageInfo& info, GPUVAddr gpu_addr);
    /// EDEN_SURFACE_MODEL: the largest image of the same surface (address, format, single 2D
    /// level) that covers what a render target of another size can write, to draw into.
    [[nodiscard]] ImageId FindSurfaceRenderTarget(const ImageInfo& info, GPUVAddr gpu_addr);
    /// Surface model, stage 2: the largest image of the same surface that is larger than a
    /// texture of `info` at gpu_addr, to read the texture as its top-left part.
    /// Drops texture views decided on smaller images of a surface whose larger image is now
    /// GPU-written (they resolve again as views of it).
    void DropSurfaceOwnViews(ImageId group_id);
    [[nodiscard]] bool IsSurfaceModelEnabled() const noexcept;
    /// Surface model: the surface's largest image holding [0, width) x [0, height) (2D engine).
    [[nodiscard]] ImageId FindSurfaceBlitImage(const ImageInfo& info, GPUVAddr gpu_addr, u32 width,
                                               u32 height, bool gpu_written);
    /// Diagnostics: why a texture of a surface gets an image of its own (FrameDiag).
    void LogSurfaceTextureDecline(const ImageInfo& info, GPUVAddr gpu_addr);
    [[nodiscard]] ImageId FindSurfaceTextureImage(const ImageInfo& info, GPUVAddr gpu_addr);
    /// For a view of the top-left part of a larger image: a view of an image of the texture's own
    /// (made or found), aliased with the larger one. Other views are returned as they are.
    [[nodiscard]] ImageViewId ExactImageView(ImageViewId id);
    /// The smallest image with the guest layout of `info` at gpu_addr that covers what a write
    /// reaches ([0, write_right) x [0, write_bottom)), to write into it instead (nothing is
    /// written outside it, so nothing is lost and no copies are needed). With mip_levels, also a
    /// level of a mip chain with that layout (IsSameLayoutAsLevel).
    [[nodiscard]] ImageId FindSameLayoutImage(const ImageInfo& info, GPUVAddr gpu_addr,
                                              u32 write_right, u32 write_bottom,
                                              const char* writer, bool mip_levels = false);

    /// Whether the image, or an alias drawn to after it, holds data newer than guest memory
    [[nodiscard]] bool HasGpuModifiedData(ImageId image_id) const;

    /// Whether any image in a surface's memory holds data newer than guest memory
    [[nodiscard]] bool IsSurfaceGpuModified(const ImageInfo& info, GPUVAddr gpu_addr);

    /// The newest image starting at gpu_addr with info's bytes per block, for format deduction
    [[nodiscard]] const ImageBase* FormatHintImage(const ImageInfo& info, GPUVAddr gpu_addr);

    /// Iterates over all the images in a region calling func
    template <typename Func>
    void ForEachImageInRegion(DAddr cpu_addr, size_t size, Func&& func);

    template <typename Func>
    void ForEachImageInRegionGPU(size_t as_id, GPUVAddr gpu_addr, size_t size, Func&& func);

    template <typename Func>
    void ForEachSparseImageInRegion(size_t as_id, GPUVAddr gpu_addr, size_t size, Func&& func);

    /// Iterates over all the images in a region calling func
    template <typename Func>
    void ForEachSparseSegment(ImageBase& image, Func&& func);

    /// Find or create an image view in the given image with the passed parameters
    [[nodiscard]] ImageViewId FindOrEmplaceImageView(ImageId image_id, const ImageViewInfo& info);

    /// Register image in the page table
    void RegisterImage(ImageId image);

    /// Unregister image from the page table
    void UnregisterImage(ImageId image);

    /// Track CPU reads and writes for image
    void TrackImage(ImageBase& image, ImageId image_id);

    /// Stop tracking CPU reads and writes for image
    /// Stops tracking the pages of [begin, end) for an image that records its written ranges.
    void ReleaseWrittenPages(ImageBase& image, DAddr begin, DAddr end);

    /// Tracks an image's released pages again.
    void RestoreReleasedPages(ImageBase& image);
    /// The image matches its guest memory again without a refresh (invalidated by a full GPU
    /// write, or loaded from a GPU buffer): clears CpuModified and traps CPU writes again.
    void MarkCpuClean(ImageBase& image, ImageId image_id);

    void UntrackImage(ImageBase& image, ImageId image_id);

    /// Delete image from the cache
    void DeleteImage(ImageId image, bool immediate_delete = false);

    /// Remove image views references from the cache
    void RemoveImageViewReferences(std::span<const ImageViewId> removed_views);

    /// Remove framebuffers using the given image views from the cache
    void RemoveFramebuffers(std::span<const ImageViewId> removed_views);

    /// Mark an image as modified from the GPU
    void MarkModification(ImageBase& image) noexcept;

    /// Records that a GPU write to the image is being recorded now (ImageBase::write_submission).
    void NoteWriteRecorded(ImageBase& image, const char* writer = "modification") noexcept {
        if constexpr (requires { runtime.CurrentSubmission(); }) {
            image.write_submission = runtime.CurrentSubmission();
            image.last_writer = writer;
        }
    }

    /// Whether a readback of the image can be done apart from the work recorded since the last
    /// submission: its writes are all in submitted work, it isn't a bound render target (draws
    /// keep writing those), and reading it records no other GPU work (scaling down, MSAA,
    /// split depth-stencil).
    [[nodiscard]] bool CanDownloadApart(ImageId image_id, const Image& image) const;

    /// Synchronize image aliases, copying data if needed
    void SynchronizeAliases(ImageId image_id);

    /// Prepare an image view to be used
    void PrepareImageView(ImageViewId image_view_id, bool is_modification, bool invalidate,
                          std::source_location location = std::source_location::current());

    void ReportImageCopy(const Image& dst, const Image& src, std::span<const ImageCopy> copies);

    /// Execute copies from one image to the other, even if they are incompatible
    void CopyImage(ImageId dst_id, ImageId src_id, std::vector<ImageCopy> copies);

    /// Bind an image view as render target, downloading resources preemtively if needed
    void BindRenderTarget(ImageViewId* old_id, ImageViewId new_id);

    /// Create a render target from a given image and image view parameters
    [[nodiscard]] std::pair<FramebufferId, ImageViewId> RenderTargetFromImage(
        ImageId, const ImageViewInfo& view_info);

    /// Returns true if the current clear parameters clear the whole image of a given image view
    /// Whether the clear being prepared overwrites every texel of the view's image (so its guest
    /// data needn't be uploaded first). color_index: the view's render target index; none for the
    /// depth-stencil target.
    [[nodiscard]] bool ClearOverwrites(ImageViewId id, std::optional<size_t> color_index);

    [[nodiscard]] std::pair<u32, u32> PrepareDmaImage(ImageId dst_id, GPUVAddr base_addr,
                                                      bool mark_as_modified);

    bool ImageCanRescale(ImageBase& image);
    void InvalidateScale(Image& image);
    /// ignore_contents: the image holds nothing yet (its guest data is uploaded on first use),
    /// so nothing is copied into the scaled copy.
    bool ScaleUp(Image& image, bool ignore_contents = false);
    bool ScaleDown(Image& image);
    u64 GetScaledImageSizeBytes(const ImageBase& image);

    void QueueAsyncDecode(Image& image, ImageId image_id);
    void TickAsyncDecode();

    void QueueAsyncUnswizzle(Image& image, ImageId image_id);
    void TickAsyncUnswizzle();

    Runtime& runtime;
    std::unordered_map<DAddr, u64> vic_output_ranges;

    Tegra::MaxwellDeviceMemoryManager& device_memory;
    /// Write tracking of the graphics descriptor tables (EDEN_HEADER_TRACKING=0 turns it off:
    /// every entry is read on every use, as before).
    std::shared_ptr<DescriptorTableTracker> descriptor_tracker =
        std::make_shared<DescriptorTableTracker>(device_memory);
    bool header_tracking = [] {
        const char* const value = std::getenv("EDEN_HEADER_TRACKING");
        return value == nullptr || std::string_view{value} != "0";
    }();
    std::deque<TextureCacheGPUMap> gpu_page_table_storage;

    RenderTargets render_targets;
    u64 render_targets_serial = 0;
    u32 rt_active_mask = 0;
    u32 feedback_rt_mask = 0; ///< FeedbackTargetMask
    bool feedback_read_this_draw = false; ///< FeedbackReadThisDraw
    u32 feedback_read_slots = 0;          ///< FeedbackReadSlotsThisDraw
    std::array<ImageId, 8> rt_image_id{};
    ImageId rt_depth_image_id{};
    u64 texture_bindings_serial = 0;
    u64 descriptor_entry_changes = 0;
    u64 header_invalidations = 0;
    u64 prepared_reads = 0;
    u64 unprepared_reads = 0;
    u64 sampler_invalidations = 0;
    u64 last_feedback_loop_serial = 0;
    u64 last_feedback_texture_serial = 0;
    bool last_feedback_loop_result = false;
    FramebufferId last_framebuffer_id{};
    u64 last_framebuffer_serial = 0;

    ::Common::unordered_map<RenderTargets, FramebufferId> framebuffers;
    ::Common::unordered_map<u64, std::vector<ImageMapId>, Common::IdentityHash<u64>> page_table;
    ::Common::unordered_map<ImageId, boost::container::small_vector<ImageViewId, 16>> sparse_views;

    DAddr virtual_invalid_space{};

    bool has_deleted_images = false;
    bool is_rescaling = false;
    u64 total_used_memory = 0;
    u64 minimum_memory;
    u64 expected_memory;
    u64 critical_memory;
    size_t gpu_unswizzle_maxsize = 0;
    size_t swizzle_chunk_size = 0;
    u32 swizzle_slices_per_batch = 0;

    struct BufferDownload {
        GPUVAddr address;
        size_t size;
        // Split depth/stencil readback that has to be repacked before it is written back
        bool split_depth_stencil = false;
        bool stencil_low = false;
        bool depth_float = false;
        size_t stencil_offset = 0;
        u32 width = 0;
        u32 height = 0;
        u32 row_length = 0;
        // The image was rescaled, so the patch was copied at its scaled size and is
        // point-sampled down to the guest size into a separate output region
        bool from_scaled = false;
        u32 src_width = 0;
        u32 src_height = 0;
        u32 guest_x = 0;
        u32 guest_y = 0;
        u32 scaled_x = 0;
        u32 scaled_y = 0;
        u32 up_scale = 1;
        u32 down_shift = 0;
        size_t out_offset = 0;
    };

    struct PendingDownload {
        bool is_swizzle;
        size_t async_buffer_id;
        Common::SlotId object_id;
    };

    Common::SlotVector<Image> slot_images;
    Common::SlotVector<ImageMapView> slot_map_views;
    Common::SlotVector<ImageView> slot_image_views;
    Common::SlotVector<ImageAlloc> slot_image_allocs;
    Common::SlotVector<Sampler> slot_samplers;
    Common::SlotVector<Framebuffer> slot_framebuffers;
    Common::SlotVector<BufferDownload> slot_buffer_downloads;

    // TODO: This data structure is not optimal and it should be reworked

    std::vector<PendingDownload> uncommitted_downloads;
    std::deque<std::vector<PendingDownload>> committed_downloads;
    std::vector<AsyncBuffer> uncommitted_async_buffers;
    std::deque<std::vector<AsyncBuffer>> async_buffers;
    std::deque<AsyncBuffer> async_buffers_death_ring;

    struct LRUItemParams {
        using ObjectType = ImageId;
        using TickType = u64;
    };
    Common::LeastRecentlyUsedCache<LRUItemParams> lru_cache;

 #ifdef YUZU_LEGACY
    static constexpr size_t TICKS_TO_DESTROY = 6;
 #else
    static constexpr size_t TICKS_TO_DESTROY = 8;
#endif
    DelayedDestructionRing<Image, TICKS_TO_DESTROY> sentenced_images;
    DelayedDestructionRing<ImageView, TICKS_TO_DESTROY> sentenced_image_view;
    DelayedDestructionRing<Framebuffer, TICKS_TO_DESTROY> sentenced_framebuffers;

    ::Common::unordered_map<GPUVAddr, ImageAllocId> image_allocs_table;

    Common::ScratchBuffer<u8> swizzle_data_buffer;
    Common::ScratchBuffer<u8> unswizzle_data_buffer;
    Common::ScratchBuffer<u8> bcn_lookup_buffer;
    u64 modification_tick = 0;
    u64 frame_tick = 0;
    WriteSource write_source = WriteSource::Unknown;
    /// UpdateRenderTargets is preparing its targets for a clear (diagnostics).
    bool preparing_clear = false;

    /// ASTC textures to export once their guest data stops changing: while a game streams a
    /// texture into reused memory, it holds parts of the previous texture, which no completeness
    /// check can tell apart. Keyed by guest address.
    struct AstcExportCandidate {
        ImageInfo info;
        Tegra::MemoryManager* gpu_memory = nullptr;
        u64 hash = 0;
        std::chrono::steady_clock::time_point since;
        bool prevented = false; ///< logged as never read (read feedback)
        bool settled = false;   ///< counted as settled (read feedback diagnostics)
        bool unread_checked = false; ///< checked once as never read (diagnostics)
        bool cache_checked = false; ///< looked up in the BCn cache before any read (feedback)
        /// Read feedback: the levels offered to SaveAstcLevels since the image's last write
        /// (its last_write_seq then).
        u32 offered = 0;
        u64 offered_write_seq = 0;
    };
    std::unordered_map<GPUVAddr, AstcExportCandidate> astc_export_candidates;
    u64 access_seq = 0;
    u64 last_write_seq = 0;
    /// Read feedback check: settled textures every level of which draws carried, by whether a
    /// shader read every level (counted once per texture data).
    u64 settled_read = 0;
    u64 settled_unread = 0;
    std::unordered_set<u64> settled_seen;
    /// Guest data every level of which was offered to SaveAstcLevels: not a candidate again.
    std::unordered_set<u64> astc_levels_offered;
    u64 next_image_serial = 0;
    /// Creation serial of each live image by slot, so late GPU reports skip reused slots.
    std::vector<u64> image_serials;

    /// Per image slot: whether a texture read has anything to do. Kept small and apart from the
    /// images so reads that find nothing to do don't touch the image or its view.
    struct ImageState {
        u64 prepared_frame = ~0ULL; ///< frame of the last read that prepared it
        u32 levels_sampled = 0;     ///< its levels_sampled_since_write then
        bool needs_check = true;    ///< an event since then may need work on the next read
        const std::atomic<bool>* fill_failed = nullptr; ///< its BCn fill's result, if any
        /// GPU table model: graphics texture table entries (channel, index) that resolved to it,
        /// marked when an event touches it; too many: every entry is marked instead.
        std::array<std::pair<u32, u32>, 3> referrers{};
        u8 num_referrers = 0;
        bool referrers_overflow = false;
    };
    std::vector<ImageState> image_states;
    /// GPU texture table draws: touched entries needing attention, and indices read.
    std::vector<ImageViewInOut> table_touched;
    std::vector<u8> table_touched_noted; ///< per table_touched entry: TableTouch's note_sampled
    std::vector<u32> table_reads;
    /// Marked by NoteColorTargetReads, replaced before the next draw's textures are resolved.
    std::vector<ImageId> uncompress_pending;
    /// Surfaces (address, format) read while bound: their new images are created uncompressed.
    std::unordered_set<u64> uncompressed_surfaces;
    [[nodiscard]] static u64 SurfaceKey(GPUVAddr addr, PixelFormat format) noexcept {
        return addr ^ (static_cast<u64>(format) << 56);
    }
    /// EDEN_IMAGE_READ_STATE=0: every texture read prepares its image, as before.
    bool use_image_states = [] {
        const char* const value = std::getenv("EDEN_IMAGE_READ_STATE");
        return value == nullptr || std::string_view{value} != "0";
    }();

    /// Something happened that a read of the image must handle (CPU write, alias change, BCn
    /// replacement): the next read prepares it.
    void ImageNeedsCheck(const ImageBase& image) noexcept {
        if (image.slot_index < image_states.size()) {
            NeedsCheck(image_states[image.slot_index]);
        }
    }
    void AliasesNeedCheck(const ImageBase& image) noexcept {
        for (const AliasedImage& aliased : image.aliased_images) {
            if (aliased.id.index < image_states.size()) {
                NeedsCheck(image_states[aliased.id.index]);
            }
        }
    }
    void NeedsCheck(ImageState& state) noexcept {
        state.needs_check = true;
        if (state.referrers_overflow) {
            MarkAllTextureTables();
            return;
        }
        for (u8 i = 0; i < state.num_referrers; ++i) {
            const auto [channel, index] = state.referrers[i];
            if (std::ranges::find(active_channel_ids, channel) != active_channel_ids.end()) {
                channel_storage[channel].graphics_image_table.MarkAttention(index);
            }
        }
    }
    void AddReferrer(ImageState& state, u32 index) noexcept {
        const std::pair<u32, u32> referrer{static_cast<u32>(current_channel_id), index};
        for (u8 i = 0; i < state.num_referrers; ++i) {
            if (state.referrers[i] == referrer) {
                return;
            }
        }
        if (state.num_referrers == state.referrers.size()) {
            state.referrers_overflow = true;
            return;
        }
        state.referrers[state.num_referrers++] = referrer;
    }
    void MarkAllTextureTables() noexcept {
        for (const size_t c : active_channel_ids) {
            channel_storage[c].graphics_image_table.MarkAllAttention();
            channel_storage[c].graphics_sampler_table.MarkAllAttention();
        }
    }

    /// GPU table model verification (EDEN_GPU_TABLE_VERIFY=1): reads of entries without
    /// attention compared with the full path's result.
    bool verify_model = [] {
        const char* const value = std::getenv("EDEN_GPU_TABLE_VERIFY");
        return value != nullptr && std::string_view{value} != "0";
    }();
    u64 model_checks = 0, model_mismatches = 0, model_cleared = 0, model_flagged = 0;
    u64 seen_fill_failures = 0;
    std::pair<u64, u64> model_mapping{};
    u64 model_mapping_changes = 0;
    void NoteModelMismatch(bool sampler, u32 index, u32 model, u32 actual);

    Common::ThreadWorker texture_decode_worker{1, "TextureDecoder", {},
                                               Common::ThreadPlacement::Efficiency};
    std::vector<std::unique_ptr<AsyncDecodeContext>> async_decodes;

    std::deque<PendingUnswizzle> unswizzle_queue;
    u8 current_unswizzle_frame;

    // Join caching
    boost::container::small_vector<ImageId, 4> join_overlap_ids;
    ::Common::unordered_set<ImageId> join_overlaps_found;
    boost::container::small_vector<ImageId, 4> join_left_aliased_ids;
    boost::container::small_vector<ImageId, 4> join_right_aliased_ids;
    ::Common::unordered_set<ImageId> join_ignore_textures;
    boost::container::small_vector<ImageId, 4> join_bad_overlap_ids;
    struct JoinCopy {
        bool is_alias;
        ImageId id;
    };
    boost::container::small_vector<JoinCopy, 4> join_copies_to_do;
    ::Common::unordered_map<ImageId, size_t> join_alias_indices;
};

} // namespace VideoCommon
