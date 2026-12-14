// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <functional>
#include <span>
#include <optional>
#include <mutex>
#include <deque>
#include <boost/container/small_vector.hpp>

#include "video_core/texture_cache/texture_cache_base.h"

#include "shader_recompiler/shader_info.h"
#include "video_core/renderer_vulkan/vk_feedback_targets.h"
#include "video_core/renderer_vulkan/vk_compute_pass.h"
#include "video_core/renderer_vulkan/vk_vic_import.h"
#include "video_core/renderer_vulkan/vk_gpu_texture_table.h"
#include "video_core/renderer_vulkan/vk_read_feedback.h"
#include "video_core/renderer_vulkan/vk_render_pass_cache.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/texture_cache/image_view_base.h"
#include "video_core/texture_cache/util.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Settings {
struct ResolutionScalingInfo;
}

namespace Vulkan {

using Common::SlotVector;
using VideoCommon::ImageId;
using VideoCommon::NUM_RT;
using VideoCommon::Region2D;
using VideoCore::Surface::PixelFormat;

class BlitImageHelper;
class DescriptorPool;
class Device;
class Image;
class ImageView;
class Framebuffer;
class Sampler;
class RenderPassCache;
class StagingBufferPool;
class Scheduler;

/// 64 KiB tiles of device memory for sparse resident images, carved from larger allocations.
/// Freed tiles are reused only once the GPU is past the tick they were freed at.
class SparseTilePool {
public:
    static constexpr VkDeviceSize TileSize = 64 * 1024;

    struct Tile {
        VkDeviceMemory memory{};
        VkDeviceSize offset{};
        u32 chunk{};
    };

    explicit SparseTilePool(const Device& device_);
    ~SparseTilePool();

    SparseTilePool(const SparseTilePool&) = delete;
    SparseTilePool& operator=(const SparseTilePool&) = delete;

    /// With `after`, takes the tile right after it in its allocation when that one is free, so
    /// neighbouring pages can be bound as one region (one driver call instead of one per page).
    [[nodiscard]] std::optional<Tile> Allocate(u32 memory_type,
                                               const std::optional<Tile>& after = std::nullopt);

    /// A zero-filled region of at least `tiles` tiles of this memory type, shared (bound
    /// aliased) by every page that has no data of its own. Null when it can't be made.
    [[nodiscard]] std::optional<Tile> ZeroRegion(u32 memory_type, u32 tiles, Scheduler& scheduler);

    void Free(const Tile& tile, u64 tick);

    /// Records a zero fill of the tile, run at the start of the next submission.
    void RecordZeroFill(const Tile& tile, Scheduler& scheduler);

    /// Makes tiles freed at or before completed_tick available again.
    void Tick(u64 completed_tick);

private:
    static constexpr u32 ChunkTiles = 512; // 32 MiB allocations

    struct Chunk {
        vk::DeviceMemory memory;
        u32 memory_type{};
        std::vector<u32> free_slots;
        VkBuffer buffer{}; ///< over the whole chunk, for zero fills
    };

    const Device& device;
    std::mutex mutex;
    std::vector<Chunk> chunks;
    std::deque<std::pair<Tile, u64>> pending_free;
    struct ZeroRegionEntry {
        u32 memory_type;
        u32 tiles;
        vk::DeviceMemory memory;
    };
    std::vector<ZeroRegionEntry> zero_regions;
};

/// A sampled descriptor of a draw that might read the draw's own depth-stencil attachment.
struct AttachmentSample {
    VkDescriptorImageInfo* descriptor;
    ImageId image_id;
    VideoCommon::SubresourceRange range;
    VkComponentMapping swizzle;
    VkImageAspectFlags aspect;
    Shader::TextureType type;
};

using AttachmentSamples = boost::container::small_vector<AttachmentSample, 4>;

/// A draw's sampled-image descriptor and its image: the descriptors of images rendered in the
/// feedback loop layout name that layout (GraphicsPipeline::ApplyFeedbackLayouts).
struct ColorSample {
    VkDescriptorImageInfo* descriptor;
    VkImage image;
};

using ColorSamples = boost::container::small_vector<ColorSample, 16>;

/// What of an image view chooses its sampler variant: the same for every sampler, so views with
/// equal traits share a GPU texture table sampler class.
struct SamplerViewTraits {
    bool supports_anisotropy;
    bool is_integer;
    bool supports_minmax;
    bool requires_border_format;
    bool is_srgb;
    /// The view's swizzle when it isn't identity and the device needs border colors swizzled;
    /// zero otherwise.
    std::array<VkComponentSwizzle, 4> swizzle;

    bool operator==(const SamplerViewTraits&) const noexcept = default;
};

class TextureCacheRuntime {
public:
    explicit TextureCacheRuntime(const Device& device_, Scheduler& scheduler_,
                                 MemoryAllocator& memory_allocator_,
                                 StagingBufferPool& staging_buffer_pool_,
                                 BlitImageHelper& blit_image_helper_,
                                 RenderPassCache& render_pass_cache_,
                                 DescriptorPool& descriptor_pool,
                                 ComputePassDescriptorQueue& compute_pass_descriptor_queue);

    void Finish();
    bool CanRenderVic(const Image& image) const;
    using VicInputs = std::vector<std::shared_ptr<VicImportedFrame>>;
    std::optional<VicInputs> PrepareVicInputs(const Tegra::Host1x::VicGpuJob& job);
    void RenderVic(std::span<Image*> images, const Tegra::Host1x::VicGpuJob& job, const VicInputs& inputs);
    bool ReadVicSurface(const std::shared_ptr<Tegra::Host1x::VicGpuState>& state, std::span<u8> bytes, bool raw_slot = false);

    StagingBufferRef UploadStagingBuffer(size_t size, bool deferred = false);

    StagingBufferRef DownloadStagingBuffer(size_t size, bool deferred = false);

    void FreeDeferredStagingBuffer(StagingBufferRef& ref);

    void TickFrame();

    void FlushDeferredClear();

    u64 GetDeviceLocalMemory() const;

    u64 GetDeviceMemoryUsage() const;

    bool CanReportMemoryUsage() const;

    bool CanDownloadMsaa(const VideoCommon::ImageInfo& info) const;

    [[nodiscard]] VkImage AcquireMsaaScratchImage(const VkImageCreateInfo& image_ci);

    void ReleaseMsaaScratchImage(VkImage image);

    void BlitImage(Framebuffer* dst_framebuffer, ImageView& dst, ImageView& src,
                   const Region2D& dst_region, const Region2D& src_region,
                   Tegra::Engines::Fermi2D::Filter filter,
                   Tegra::Engines::Fermi2D::Operation operation);

    void CopyImage(Image& dst, Image& src, std::span<const VideoCommon::ImageCopy> copies);

    void CopyImageMSAA(Image& dst, Image& src, std::span<const VideoCommon::ImageCopy> copies);

    bool ShouldReinterpret(Image& dst, Image& src);

    void ReinterpretImage(Image& dst, Image& src, std::span<const VideoCommon::ImageCopy> copies);

    void ConvertImage(Framebuffer* dst, ImageView& dst_view, ImageView& src_view);

    bool CanAccelerateImageUpload(Image&) const noexcept {
        return false;
    }

    bool CanUploadMSAA() const noexcept {
        return true;
    }

    void AccelerateImageUpload(Image&, const StagingBufferRef&,
                               std::span<const VideoCommon::SwizzleParameters>,
                               u32 z_start, u32 z_count);

    /// Uploads into a BcnCached image, per level: 0 = zeros (placeholder), 1 = from the cache
    /// payload (for each layer, every level), 2 = untouched.
    /// Whether images in this BCn cache format can be created and sampled on this device.
    bool SupportsBcnFormat(VideoCommon::BcnFormat format) const;

    bool UploadBcn(Image& image, const VideoCommon::BcnCacheEntry& entry,
                   VideoCommon::BcnPayload* payload, std::span<const u8> sources);
    ~TextureCacheRuntime();

    /// Called before the images are destroyed at shutdown: sparse images aren't recycled then.
    void BeginTeardown() noexcept {
        tearing_down = true;
    }
    bool tearing_down = false;

    /// Reads BCn payloads into staging memory in parallel (see BcnFillWorkers).
    std::unique_ptr<VideoCommon::BcnFillWorkers> bcn_fill;
    bool bcn_cached_staging = false;

    /// Decodes only the given block rows of each level of an ASTC image.
    void AccelerateAstcRows(Image& image, const StagingBufferRef& map,
                            std::span<const VideoCommon::SwizzleParameters> swizzles,
                            std::span<const std::pair<u32, u32>> rows) {
        astc_decoder_pass->Assemble(image, map, swizzles, rows);
    }

    void InsertUploadMemoryBarrier() {}

    void TransitionImageLayout(Image& image);

    /// The scheduler's current tick: work recorded now is submitted with it (TextureCache's
    /// ImageBase::write_submission).
    [[nodiscard]] u64 CurrentSubmission() const noexcept;

    /// TextureCache::DownloadMemory: Image::DownloadApart.
    bool DownloadApart(Image& image, const StagingBufferRef& map,
                       std::span<const VideoCommon::BufferImageCopy> copies);

    bool HasBrokenTextureViewFormats() const noexcept {
        // No known Vulkan driver has broken image views
        return false;
    }

    bool HasNativeBgr() const noexcept {
        // All known Vulkan drivers can natively handle BGR textures
        return true;
    }

    [[nodiscard]] VkBuffer GetTemporaryBuffer(size_t needed_size);

    struct ResolveShadow {
        vk::Image image;
        vk::ImageView view;
        VkFormat format = VK_FORMAT_UNDEFINED;
        VkExtent2D extent{};
        u32 layers = 0;
        VkImageAspectFlags aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
        bool up_to_date = false;
    };

    [[nodiscard]] VkImageView GetOrCreateResolveShadow(VkImage msaa_image, VkFormat format,
                                                       VkExtent2D extent, u32 layers,
                                                       VkImageAspectFlags aspect_mask);

    [[nodiscard]] const ResolveShadow* GetValidResolveShadow(VkImage msaa_image) const;

    /// Multisampled stand-in for a single-sampled color target rendered with a TIR depth buffer
    [[nodiscard]] VkImageView GetOrCreateTirColorScratch(VkImage color_image, VkFormat format,
                                                         VkExtent2D extent, u32 layers,
                                                         VkSampleCountFlagBits samples);

    void InvalidateResolveShadow(VkImage msaa_image);

    void MarkResolveShadowUpToDate(VkImage msaa_image);

    void EraseResolveShadow(VkImage msaa_image);
    /// Destroys an image and views of it once the GPU has finished the work recorded until now.
    void RetireImage(vk::Image image, std::vector<vk::ImageView> views);

    std::span<const VkFormat> ViewFormats(PixelFormat format) {
        return view_formats[static_cast<std::size_t>(format)];
    }

    void BarrierFeedbackLoop();

    /// Copies the sampled subresource of a depth-stencil attachment that the draw also writes,
    /// returning a view of the copy to sample instead, or a null handle if unsupported.
    /// render_targets_serial: the texture cache's, identifying the guest's render target setup.
    [[nodiscard]] VkImageView SnapshotAttachment(Image& image, const AttachmentSample& sample,
                                                 u64 render_targets_serial);

    /// A depth-stencil image was written other than by drawing: its snapshots are outdated.
    void NoteDepthStencilWrite();

    bool IsFormatDitherable(VideoCore::Surface::PixelFormat format);
    bool IsFormatScalable(VideoCore::Surface::PixelFormat format);

    VkFormat GetSupportedFormat(VkFormat requested_format, VkFormatFeatureFlags required_features) const;

    const Device& device;
    Scheduler& scheduler;
    MemoryAllocator& memory_allocator;
    StagingBufferPool& staging_buffer_pool;
    SparseTilePool sparse_tiles;
    /// Surface model, stage 2 (SurfaceLogicalEnabled): single 2D textures may be bound as the
    /// top-left part of a larger image.
    bool surface_logical = false;
    /// Destroyed sparse images, every page bound back to the zero tile and nothing else held,
    /// for an image with the same guest layout to reuse: binding a large image to zeros takes the
    /// driver tens of milliseconds (RADV updates its page tables in vkQueueBindSparse).
    struct RecycledSparseImage {
        VideoCommon::ImageInfo info;
        VkImageCreateInfo create_info{};
        vk::Image image;
        u32 memory_type = 0;
        std::optional<SparseTilePool::Tile> zero_tile;
        u32 zero_box_pages = 1;
        u64 ready_tick = 0;  ///< The tick of the rebind to zeros
        u32 unused_frames = 0;
        bool spare = false;  ///< Made by MakeSparseSpare, never used
    };
    std::vector<RecycledSparseImage> recycled_sparse;
    struct RetiredImage {
        u64 tick;
        vk::Image image;
        std::vector<vk::ImageView> views;
    };
    std::vector<RetiredImage> retired_images; ///< RetireImage
    /// Adds to recycled_sparse; when it is full, the oldest goes first (once the GPU is done with
    /// its binds to zeros).
    void AddRecycledSparse(RecycledSparseImage&& image);
    /// The kind of sparse image a spare is made like: an image of the same kind takes the spare
    /// instead of binding itself to zeros, which then happens ahead of time.
    struct SparseSpareRequest {
        VideoCommon::ImageInfo info;
        VkImageCreateInfo create_info{};
        VideoCommon::SparsePageLayout layout;
        u32 memory_type = 0;
        std::optional<SparseTilePool::Tile> zero_tile;
        u32 zero_box_pages = 1;
        VkImageAspectFlags aspect_mask{};
    };
    /// Asks for a spare like an image just created, unless enough of its kind are kept or asked for.
    void RequestSparseSpare(SparseSpareRequest&& request);
    /// Makes at most one asked-for spare (one per frame: each costs the driver milliseconds).
    void MakeSparseSpare();
    std::deque<SparseSpareRequest> sparse_spare_requests;
    /// Set by the texture cache while it creates an image the BCn cache can replace.
    const VideoCommon::BcnCacheEntry* pending_bcn = nullptr;
    /// Set by the texture cache around creating an image of a surface that draws have sampled
    /// while it was bound as a color target: created uncompressed (with storage usage).
    bool pending_uncompressed = false;
    BlitImageHelper& blit_image_helper;
    RenderPassCache& render_pass_cache;
    DescriptorPool& vic_descriptor_pool;
    ComputePassDescriptorQueue& vic_descriptor_queue;
    VicVulkanViewCache vic_view_cache;
    std::optional<VicPass> vic_pass;
    /// EDEN_READ_FEEDBACK only.
    std::optional<ReadFeedback> read_feedback;

    /// GPU texture table (EDEN_GPU_TABLE=1 where supported): slots of the image views and
    /// samplers resolved by the descriptor tables (TextureCache's GPU table model).
    std::optional<GpuTextureTable> gpu_table;
    std::vector<u32> table_view_slots;                 ///< by image view slot index
    std::unordered_map<u32, u32> table_sampler_bases;  ///< by sampler slot index
    std::vector<SamplerViewTraits> table_sampler_classes;
    bool table_verify = false;
    u64 table_checks = 0, table_mismatches = 0, table_unwritten = 0, table_backfill_writes = 0,
        table_no_slot = 0;
    using TableViewLookup = std::function<ImageView&(VideoCommon::ImageViewId)>;
    using TableSamplerLookup = std::function<Sampler&(VideoCommon::SamplerId)>;
    /// The view's slot, written for every kind in use; NO_SLOT when none is free.
    u32 TableAssignView(VideoCommon::ImageViewId id, ImageView& view, ImageView& null_view);
    void TableReleaseView(VideoCommon::ImageViewId id);
    void TableWriteView(u32 slot, u32 kind, ImageView& view, ImageView& null_view);
    /// A kind not seen before: written into every live view slot (before any draw reads it).
    void TableAddKind(u32 kind, const TableViewLookup& views);
    /// The sampler slot for the sampler and the view's class. A sampler's slots are written for
    /// every class when they are allocated, and a new class is written for every live sampler.
    /// NO_SLOT when slots or classes run out.
    u32 TableSamplerSlot(VideoCommon::SamplerId id, Sampler& sampler, const ImageView& view,
                         const TableSamplerLookup& samplers);
    /// The view's sampler class (a new one is written for every live sampler); NO_SLOT when
    /// classes run out.
    u32 TableSamplerClass(const ImageView& view, const TableSamplerLookup& samplers);
    /// The sampler's first sampler slot (written for every class); NO_SLOT when slots run out.
    u32 TableSamplerBase(VideoCommon::SamplerId id, Sampler& sampler);
    /// The slot map entry of a texture header that resolved to `id` (TEXTURE_TABLE_ENTRY_*).
    u32 TableTextureEntry(VideoCommon::ImageViewId id, ImageView& view, ImageView& null_view,
                          bool rescaled, const TableSamplerLookup& samplers);
    void TableReleaseSampler(VideoCommon::SamplerId id);
    /// Points the channel's texture entry at a snapshot of `view`'s image (SnapshotAttachment)
    /// in a slot of its own, written for `kinds`, until it is resolved again; false when no
    /// snapshot or slot could be had.
    /// Points GPU texture table element `index` of the channel, for this draw, at a slot of
    /// the same view in the feedback loop layout (its image is rendered in it).
    bool TableFeedbackLayout(size_t channel, u32 index, ImageView& view,
                             std::span<const u32> kinds);

    bool TableSnapshot(size_t channel, u32 index, ImageView& view, Image& image,
                       std::span<const u32> kinds, u64 render_targets_serial);
    /// Returns finished slots and map blocks; `wait`: after waiting for all submitted work.
    void CollectTable(bool wait);
    [[nodiscard]] u64 CurrentTick() const noexcept;
    /// Render passes ended so far (Scheduler::RenderPassEnds).
    [[nodiscard]] u64 RenderPassEnds() const noexcept;
    /// Whether draws may read through the GPU texture table (reads the feedback checks can't see).
    [[nodiscard]] bool HasTextureTable() const noexcept {
        return gpu_table.has_value();
    }
    /// Whether the GPU has finished the work recorded before `tick`.
    [[nodiscard]] bool IsTickFree(u64 tick) const noexcept;
    /// EDEN_GPU_TABLE_VERIFY: an array element written by today's path, compared with the
    /// table's descriptors for it. A slot the table never wrote is a mismatch.
    void TableVerify(u32 slot, std::optional<u32> kind, VkImageView image_view, u32 sampler_slot,
                     VkSampler sampler);
    /// Once the running game is known: read feedback whenever its textures are exported.
    void StartReadFeedback();
    ReadFeedback* GetReadFeedback() noexcept {
        return read_feedback ? &*read_feedback : nullptr;
    }
    std::optional<VicPass> vic_import_pass;
    vk::Sampler vic_import_sampler;
    struct PendingVicImport { u64 tick{}; std::shared_ptr<VicImportedFrame> frame; };
    std::deque<PendingVicImport> pending_vic_imports;
    struct RetiredVicBuffer {
        u64 tick{};
        vk::Buffer buffer;
    };
    std::vector<RetiredVicBuffer> retired_vic_buffers;
    void RetireVicResources();
    u64 vic_import_count{}, vic_yuv_upload_bytes{}, vic_input_count{};
    std::string vic_last_import_failure;
    struct VicSurface {
        std::weak_ptr<Tegra::Host1x::VicGpuState> owner;
        vk::Buffer buffer;
        vk::Buffer slot_buffer;
        u64 size{}, slot_size{};
        u64 tick{};
    };
    std::unordered_map<const Tegra::Host1x::VicGpuState*, VicSurface> vic_surfaces;
    std::optional<ASTCDecoderPass> astc_decoder_pass;

    std::optional<BlockLinearUnswizzle3DPass> bl3d_unswizzle_pass;
    std::optional<BlockLinearUnswizzle2DBufferPass> bl2d_buffer_unswizzle_pass;
    const Settings::ResolutionScalingInfo& resolution;
    std::array<std::vector<VkFormat>, VideoCore::Surface::MaxPixelFormat> view_formats;

    static constexpr size_t indexing_slots = 8 * sizeof(size_t);
    std::array<vk::Buffer, indexing_slots> buffers{};
    struct MsaaScratchKey {
        VkFormat format;
        VkImageType type;
        u32 width;
        u32 height;
        u32 depth;
        u32 levels;
        u32 layers;
        VkImageUsageFlags usage;
        VkImageCreateFlags flags;

        bool operator==(const MsaaScratchKey&) const noexcept = default;
    };

    struct MsaaScratchImage {
        MsaaScratchKey key;
        vk::Image image;
        u64 tick;
        u32 unused_frames;
    };

    std::vector<MsaaScratchImage> msaa_scratch_images;
    ::Common::unordered_map<VkImage, ResolveShadow> resolve_shadows;
    struct TirColorScratch {
        vk::Image image;
        vk::ImageView view;
        VkFormat format = VK_FORMAT_UNDEFINED;
        VkExtent2D extent{};
        u32 layers = 0;
        VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    };
    ::Common::unordered_map<VkImage, TirColorScratch> tir_color_scratch;
    std::vector<std::pair<u64, ResolveShadow>> pending_resolve_shadows;
    struct AttachmentSnapshot {
        vk::Image image;
        vk::ImageView view;
        VkFormat format = VK_FORMAT_UNDEFINED;
        VkExtent2D extent{};
        u32 level = 0;
        u32 base_layer = 0;
        u32 layers = 0;
        VkImageViewType view_type{};
        VkImageAspectFlags aspect = 0;
        VkComponentMapping swizzle{};
        u64 used_tick = 0;                ///< Last tick that used it (when it can be freed)
        u32 unused_frames = 0;
        bool initialized = false;
        VkImage source = VK_NULL_HANDLE;  ///< Attachment the snapshot was taken from
        u64 source_id = 0;                ///< Its Image::unique_id
        u64 render_targets_serial = 0;    ///< The guest render targets at the copy
        u64 depth_writes = 0;             ///< Scheduler::DepthWrites() at the copy
        u64 texture_invalidations = 0;    ///< Scheduler::TextureDataCacheInvalidations() then
    };
    std::vector<AttachmentSnapshot> attachment_snapshots;
};

class Framebuffer {
public:
    explicit Framebuffer(TextureCacheRuntime& runtime, std::span<ImageView*, NUM_RT> color_buffers,
                         ImageView* depth_buffer, const VideoCommon::RenderTargets& key);

    explicit Framebuffer(TextureCacheRuntime& runtime, ImageView* color_buffer,
                         ImageView* depth_buffer, VkExtent2D extent, bool is_rescaled);

    ~Framebuffer();

    Framebuffer(const Framebuffer&) = delete;
    Framebuffer& operator=(const Framebuffer&) = delete;

    Framebuffer(Framebuffer&&) = default;
    Framebuffer& operator=(Framebuffer&&) = default;

    void CreateFramebuffer(TextureCacheRuntime& runtime,
                           std::span<ImageView*, NUM_RT> color_buffers, ImageView* depth_buffer,
                           bool is_rescaled = false);

    [[nodiscard]] VkFramebuffer Handle() const noexcept {
        return *framebuffer;
    }

    [[nodiscard]] VkRenderPass RenderPass() const noexcept {
        return renderpass;
    }

    [[nodiscard]] const RenderPassKey& RenderPassKeyBase() const noexcept {
        return render_pass_key;
    }

    [[nodiscard]] VkRenderPass RenderPassVariant(u32 color_clear_mask, bool depth_stencil_clear,
                                                 u32 color_discard_mask,
                                                 bool depth_stencil_discard,
                                                 u32 color_feedback_mask = 0) const;

    [[nodiscard]] VkExtent2D RenderArea() const noexcept {
        return render_area;
    }

    [[nodiscard]] VkSampleCountFlagBits Samples() const noexcept {
        return samples;
    }

    [[nodiscard]] u32 NumColorBuffers() const noexcept {
        return num_color_buffers;
    }

    [[nodiscard]] u32 NumImages() const noexcept {
        return num_images;
    }

    [[nodiscard]] const std::array<VkImage, 9>& Images() const noexcept {
        return images;
    }

    [[nodiscard]] const std::array<VkImageSubresourceRange, 9>& ImageRanges() const noexcept {
        return image_ranges;
    }

    [[nodiscard]] bool HasAspectColorBit(size_t index) const noexcept {
        return (image_ranges.at(rt_map[index]).aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) != 0;
    }

    [[nodiscard]] bool HasAspectDepthBit() const noexcept {
        return has_depth;
    }

    [[nodiscard]] bool HasAspectStencilBit() const noexcept {
        return has_stencil;
    }

    [[nodiscard]] bool IsRescaled() const noexcept {
        return is_rescaled;
    }

    [[nodiscard]] bool DiscardsMsaaColor() const noexcept {
        return discard_msaa_color;
    }

    [[nodiscard]] bool DiscardsMsaaDepthStencil() const noexcept {
        return discard_msaa_depth_stencil;
    }

    /// Records that a render pass has begun, so its resolve attachments will hold valid contents
    /// once it ends.
    void MarkResolveShadowsUpToDate() const;

private:
    /// Builds a framebuffer for single-sampled color targets drawn with a multisampled depth
    /// buffer (target-independent rasterization). Color is rendered into multisampled scratch
    /// images that resolve into the real targets at the end of the pass.
    void CreateMixedSamplesFramebuffer(TextureCacheRuntime& runtime,
                                       std::span<ImageView*, NUM_RT> color_buffers,
                                       std::span<const VkImageView> attachments,
                                       RenderPassKey renderpass_key, u32 layers,
                                       VkExtent2D extent);

    /// Fetches the render pass for the key from the cache and remembers it for variants.
    void UseRenderPass(TextureCacheRuntime& runtime, const RenderPassKey& renderpass_key);

    /// Creates the Vulkan framebuffer for the current render pass and render area.
    void CreateVkFramebuffer(TextureCacheRuntime& runtime,
                             std::span<const VkImageView> attachments, u32 layers);

    static constexpr size_t NUM_MEMOIZED_RENDER_PASS_VARIANTS = 8;

    vk::Framebuffer framebuffer;
    VkRenderPass renderpass{};
    VkExtent2D render_area{};
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    u32 num_color_buffers = 0;
    u32 num_images = 0;
    std::array<VkImage, 9> images{};
    std::array<VkImageSubresourceRange, 9> image_ranges{};
    std::array<size_t, NUM_RT> rt_map{};
    bool has_depth{};
    bool has_stencil{};
    bool is_rescaled{};
    std::array<VkImage, 9> resolve_shadow_images{};
    u32 num_resolve_shadows = 0;
    TextureCacheRuntime* runtime_ptr{nullptr};
    RenderPassKey render_pass_key{};
    RenderPassCache* render_pass_cache{nullptr};
    bool discard_msaa_color{};
    bool discard_msaa_depth_stencil{};
    mutable std::array<u32, NUM_MEMOIZED_RENDER_PASS_VARIANTS> variant_keys{};
    mutable std::array<VkRenderPass, NUM_MEMOIZED_RENDER_PASS_VARIANTS> variant_render_passes{};
    mutable u32 num_memoized_variants{};
};

class Image : public VideoCommon::ImageBase {
public:
    explicit Image(TextureCacheRuntime&, const VideoCommon::ImageInfo& info, GPUVAddr gpu_addr,
                   VAddr cpu_addr);
    explicit Image(const VideoCommon::NullImageParams&);

    ~Image();

    Image(const Image&) = delete;
    Image& operator=(const Image&) = delete;

    Image(Image&&) = default;
    Image& operator=(Image&&) = default;

    void UploadMemory(VkBuffer buffer, VkDeviceSize offset,
                      std::span<const VideoCommon::BufferImageCopy> copies);

    void UploadMemory(const StagingBufferRef& map,
                      std::span<const VideoCommon::BufferImageCopy> copies);

    /// Replaces the image contents with its block linear guest data held in a GPU buffer.
    /// Returns false when the image layout is not supported.
    bool UploadSwizzledFromBuffer(VkBuffer buffer, VkDeviceSize offset);

    /// Whether UploadSwizzledFromBuffer can take this image's guest data as it is.
    [[nodiscard]] bool CanUnswizzleOnGpu() const;

    void DownloadMemory(VkBuffer buffer, size_t offset,
                        std::span<const VideoCommon::BufferImageCopy> copies);

    void DownloadMemory(std::span<VkBuffer> buffers, std::span<size_t> offsets,
                        std::span<const VideoCommon::BufferImageCopy> copies);

    /// Reads the image back in a submission of its own (Scheduler::RunApart), waiting for it;
    /// false (nothing recorded) for images whose readback needs more than a copy.
    bool DownloadApart(const StagingBufferRef& map,
                       std::span<const VideoCommon::BufferImageCopy> copies);

    void DownloadMemory(const StagingBufferRef& map,
                        std::span<const VideoCommon::BufferImageCopy> copies);

    /// True for single-sample D24S8 images stored as D24_UNORM_S8_UINT, or as
    /// D32_SFLOAT_S8_UINT on hosts without D24S8. Depth and stencil can then be downloaded
    /// into separate buffer regions and repacked on the CPU.
    [[nodiscard]] bool CanSplitDepthStencil() const;
    /// True if the host stores this D24S8 image as D32_SFLOAT_S8_UINT
    [[nodiscard]] bool IsDepthFloat() const;
    /// When non-zero, depth/stencil downloads place stencil (1 byte per texel) at
    /// buffer offset + stencil_split_offset + copy.buffer_offset / 4 instead of over the depth.
    size_t stencil_split_offset = 0;
    /// With stencil_split_offset, copy from the scaled image if the image is rescaled (the
    /// copies are then in scaled coordinates) instead of scaling it down first.
    bool copy_from_scaled = false;

    void AllocateComputeUnswizzleImage();

    [[nodiscard]] VkImage Handle() const noexcept {
        return *(this->*current_image);
    }

    [[nodiscard]] VkImageAspectFlags AspectMask() const noexcept {
        return aspect_mask;
    }

    [[nodiscard]] VkImageUsageFlags UsageFlags() const noexcept {
        return (this->*current_image).UsageFlags();
    }

    /// Returns true when the image is already initialized and mark it as initialized
    [[nodiscard]] bool ExchangeInitialization() noexcept {
        return std::exchange(initialized, true);
    }

    VkImageView StorageImageView(s32 level) noexcept;
    VkImageView VicStorageImageView() noexcept;

    bool IsRescaled() const noexcept;

    bool ScaleUp(bool ignore = false);

    /// Gives a color render target storage usage, which images get only on demand
    /// (ImageUsageFlags): replaces its host images with storage-capable copies. Returns true when
    /// it did, so the caller drops the image's views and framebuffers (as after a rescale).
    bool AddStorageUsage();

    /// Keeps a color render target that draws sample while rendering it correct: with
    /// VK_EXT_attachment_feedback_loop_layout, gives it feedback loop usage (it stays compressed;
    /// passes sampling it use the feedback loop layout), otherwise storage usage (no
    /// compression). Replaces its host images; returns true when it did, as AddStorageUsage.
    bool KeepReadableWhileBound();

    /// Whether passes can render the image in the feedback loop layout.
    [[nodiscard]] bool HasFeedbackLoopUsage() const noexcept;

    bool ScaleDown(bool ignore = false);

    /// The image only has memory where guest pages are mapped (one 64 KiB tile per page).
    [[nodiscard]] bool IsSparseResident() const noexcept {
        return sparse != nullptr;
    }

    [[nodiscard]] const VideoCommon::SparsePageLayout& SparseLayout() const noexcept {
        return sparse->layout;
    }

    [[nodiscard]] bool IsPageResident(u32 page) const noexcept {
        return page < sparse->tiles.size() && sparse->tiles[page].has_value();
    }

    /// Binds a tile to each page in `bind` and unbinds each page in `unbind`. Pages outside the
    /// image's texels are never bound.
    void UpdateResidency(std::span<const u32> bind, std::span<const u32> unbind);

    /// Memory bound to the image's own tiles.
    [[nodiscard]] u64 ResidentBytes() const noexcept;

    /// Uploads into pages that have their own tiles (TextureCache's sparse refresh), without the
    /// guard of other writes.
    void UploadSparsePages(const StagingBufferRef& map,
                           std::span<const VideoCommon::BufferImageCopy> copies);

    /// Called before the GPU writes the image: a sparse resident image whose unmapped pages
    /// share the zero region first gets its own zero-filled tile for every page, so the write
    /// can't reach the shared memory.
    void PrepareSparseWrite();

    u64 allocation_tick;
    /// Unique per image ever made (handles can be reused after an image is destroyed).
    u64 unique_id = 0;

    friend class BlockLinearUnswizzle3DPass;

private:
    bool BlitScaleHelper(bool scale_up);

    /// The bind of one page of the sparse image to this memory.
    [[nodiscard]] VkSparseImageMemoryBind SparsePageBind(u32 page, VkDeviceMemory memory,
                                                         VkDeviceSize offset) const;

    /// Creates original_image as a sparse resident image when the guest layout and the device
    /// allow it; false leaves it to the regular path.
    bool TryCreateSparseResident();

    /// Submits sparse binds for original_image after the work already submitted, and waits
    /// for them to be in place.
    /// after_earlier_work: the binds wait for the work submitted before them (it may use the
    /// pages). Not needed for an image's first binds, before anything used it.
    /// Takes a recycled sparse image with this guest layout and host create info, if one is kept.
    /// Asks the runtime for a spare like this image (a sparse one with a zero tile).
    void RequestSpare();
    bool TryReuseSparseImage(const VideoCommon::SparsePageLayout& layout,
                             const VkImageCreateInfo& create_info);

    /// Returns the binds' tick (0 when the CPU waited for them). Without after_earlier_work they
    /// still wait for wait_tick, when not 0.
    u64 SubmitSparseBinds(std::span<const VkSparseImageMemoryBind> binds,
                          bool after_earlier_work = true, u64 wait_tick = 0);

    struct SparseState {
        VideoCommon::SparsePageLayout layout;
        u32 memory_type{};
        std::vector<std::optional<SparseTilePool::Tile>> tiles;
        /// Pages without a tile of their own are bound to a shared zero region, at first in
        /// boxes of zero_box_pages pages (whole slabs or rows of pages, fewer binds).
        std::optional<SparseTilePool::Tile> zero_tile;
        u32 zero_box_pages = 1;
        bool zero_bound = false;
        /// Every page has its own tile (the image was written by the GPU): unmapping a page
        /// zero-fills its tile instead of rebinding the zero region.
        bool materialized = false;
        bool uploading_pages = false;
        /// The tick the image was made in, and whether its residency was updated since: its
        /// first update in that tick comes before any work that uses it.
        u64 created_tick = 0;
        bool updated = false;
        /// A recycled image (TextureCacheRuntime::recycled_sparse): its first binds wait for the
        /// previous owner's rebind to zeros, which could otherwise overtake them.
        u64 recycled_after_tick = 0;
        /// The tick of the image's latest binds.
        u64 last_bind_tick = 0;
        /// What the image was created with (pNext cleared), to match images for recycling.
        VkImageCreateInfo create_info{};
    };
    std::unique_ptr<SparseState> sparse;

    bool NeedsScaleHelper() const;

    Scheduler* scheduler{};
    TextureCacheRuntime* runtime{};

    vk::Image original_image;
    vk::Image scaled_image;

    vk::Buffer compute_unswizzle_buffer;
    VkDeviceSize compute_unswizzle_buffer_size = 0;
    bool has_compute_unswizzle_buffer = false;

    void AllocateComputeUnswizzleBuffer(u32 max_slices);

    /// Replaces the host images by copies created with the current usage (storage_forced,
    /// extra_usage); false (nothing replaced) when the copy lacks `required_usage`.
    bool ReplaceHostImages(VkImageUsageFlags required_usage);

    // Use a pointer to field because it is relative, so that the object can be
    // moved without breaking the reference.
    vk::Image Image::*current_image{};

    std::vector<vk::ImageView> storage_image_views;
    bool storage_forced = false; ///< created, or replaced, with storage usage (AddStorageUsage)
    VkImageUsageFlags extra_usage = 0; ///< feedback loop usage (KeepReadableWhileBound)
    vk::ImageView vic_storage_view;
    VkImageAspectFlags aspect_mask = 0;
    bool initialized = false;

    std::optional<Framebuffer> scale_framebuffer;
    std::optional<Framebuffer> normal_framebuffer;
    std::unique_ptr<ImageView> scale_view;
    std::unique_ptr<ImageView> normal_view;
};

class ImageView : public VideoCommon::ImageViewBase {
public:
    explicit ImageView(TextureCacheRuntime&, const VideoCommon::ImageViewInfo&, ImageId, Image&);
    explicit ImageView(TextureCacheRuntime&, const VideoCommon::ImageViewInfo&, ImageId, Image&,
                       const SlotVector<Image>&);
    explicit ImageView(TextureCacheRuntime&, const VideoCommon::ImageInfo&,
                       const VideoCommon::ImageViewInfo&, GPUVAddr);
    explicit ImageView(TextureCacheRuntime&, const VideoCommon::NullImageViewParams&);

    ~ImageView();

    ImageView(const ImageView&) = delete;
    ImageView& operator=(const ImageView&) = delete;

    ImageView(ImageView&&) = default;
    ImageView& operator=(ImageView&&) = default;

    [[nodiscard]] VkImageView DepthView();

    [[nodiscard]] VkImageView StencilView();

    [[nodiscard]] VkImageView ColorView();

    [[nodiscard]] VkImageView StorageView(Shader::TextureType texture_type,
                                          Shader::ImageFormat image_format);

    [[nodiscard]] bool IsRescaled() const noexcept;

    [[nodiscard]] VkImageView Handle(Shader::TextureType texture_type) const noexcept {
        return *image_views[static_cast<size_t>(texture_type)];
    }

    [[nodiscard]] VkImage ImageHandle() const noexcept {
        return image_handle;
    }

    [[nodiscard]] VkImageView RenderTarget() const noexcept {
        return render_target;
    }

    [[nodiscard]] VkSampleCountFlagBits Samples() const noexcept {
        return samples;
    }

    [[nodiscard]] bool SupportsDepthComparison() const noexcept {
        return supports_depth_comparison;
    }

    [[nodiscard]] bool RequiresBorderColorFormat() const noexcept {
        return requires_border_color_format;
    }

    [[nodiscard]] bool SupportsMinmaxFilter() const noexcept {
        return supports_minmax_filter;
    }

    [[nodiscard]] const VkComponentMapping& Swizzle() const noexcept {
        return swizzle_mapping;
    }

    [[nodiscard]] VkImageAspectFlags SampledAspectMask() const noexcept {
        return sampled_aspect_mask;
    }

    [[nodiscard]] bool HasIdentitySwizzle() const noexcept {
        return has_identity_swizzle;
    }

    [[nodiscard]] GPUVAddr GpuAddr() const noexcept {
        return gpu_addr;
    }

    [[nodiscard]] u32 BufferSize() const noexcept {
        return buffer_size;
    }

private:
    struct StorageViews {
        std::array<vk::ImageView, Shader::NUM_TEXTURE_TYPES> signeds;
        std::array<vk::ImageView, Shader::NUM_TEXTURE_TYPES> unsigneds;
    };

    [[nodiscard]] vk::ImageView MakeView(VkFormat vk_format, VkImageAspectFlags aspect_mask,
                                         std::optional<Shader::TextureType> texture_type = std::nullopt);

    const Device* device = nullptr;
    const SlotVector<Image>* slot_images = nullptr;

    std::array<vk::ImageView, Shader::NUM_TEXTURE_TYPES> image_views;
    std::optional<StorageViews> storage_views;
    vk::ImageView typeless_storage_view;
    vk::ImageView depth_view;
    vk::ImageView stencil_view;
    vk::ImageView color_view;
    vk::Image null_image;
    VkImage image_handle = VK_NULL_HANDLE;
    VkImageView render_target = VK_NULL_HANDLE;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    u32 buffer_size = 0;

    VkComponentMapping swizzle_mapping{};
    VkImageAspectFlags sampled_aspect_mask = 0;

    bool supports_depth_comparison = false;
    bool requires_border_color_format = false;
    bool supports_minmax_filter = false;
    bool has_identity_swizzle = true;
};

class ImageAlloc : public VideoCommon::ImageAllocBase {};

class CustomBorderColorBudget {
public:
    CustomBorderColorBudget() = default;
    ~CustomBorderColorBudget();

    CustomBorderColorBudget(const CustomBorderColorBudget&) = delete;
    CustomBorderColorBudget& operator=(const CustomBorderColorBudget&) = delete;

    CustomBorderColorBudget(CustomBorderColorBudget&& rhs) noexcept;
    CustomBorderColorBudget& operator=(CustomBorderColorBudget&& rhs) noexcept;

    bool TryAcquire(const Device& device, size_t count);

private:
    void Release() noexcept;

    const Device* device_ptr = nullptr;
    size_t held = 0;
};

/// EDEN_BINDLESS_COST: distinct sampler variant keys and HandleFor calls since the last call.
[[nodiscard]] std::pair<size_t, u64> TakeSamplerVariantDiag();

class Sampler {
public:
    explicit Sampler(TextureCacheRuntime&, const Tegra::Texture::TSCEntry&);

    [[nodiscard]] VkSampler Handle() const noexcept {
        return *variants.front().sampler;
    }

    using ViewTraits = SamplerViewTraits;
    [[nodiscard]] static ViewTraits TraitsOf(const Device& device,
                                             const ImageView& image_view) noexcept;

    [[nodiscard]] VkSampler HandleFor(const ImageView& image_view, bool is_depth);
    [[nodiscard]] VkSampler HandleFor(const ViewTraits& traits);

    /// Both u and v clamp to the edge (a texture read as part of a larger image needs that).
    [[nodiscard]] bool ClampsToEdge() const noexcept {
        return clamps_to_edge;
    }

private:
    bool clamps_to_edge = false;
    struct VariantKey {
        bool reduce_anisotropy;
        bool force_nearest;
        bool drop_reduction;
        bool drop_custom_border;
        bool srgb_border;
        std::array<VkComponentSwizzle, 4> swizzle;

        bool operator==(const VariantKey&) const noexcept = default;

        [[nodiscard]] bool HasSwizzle() const noexcept {
            return swizzle != std::array<VkComponentSwizzle, 4>{};
        }
    };

    struct Variant {
        VariantKey key;
        vk::Sampler sampler;
    };

    static constexpr size_t MAX_VARIANTS = 32;

    [[nodiscard]] VariantKey MakeKey(const ViewTraits& traits) const noexcept;
    [[nodiscard]] VkSampler Find(const VariantKey& key) const noexcept;
    VkSampler Emplace(VariantKey key);

    CustomBorderColorBudget custom_border_color_budget;
    std::vector<Variant> variants;

    const Device* device_ptr{nullptr};
    VkSamplerCreateInfo base_ci{};
    VkSamplerReductionModeEXT reduction_mode{VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE_EXT};
    std::array<float, 4> border_color{};
    std::array<float, 4> srgb_border_color{};
    f32 default_anisotropy{1.0f};

    bool has_added_anisotropy{};
    bool has_linear_filtering{};
    bool has_depth_comparison{};
    bool has_minmax_reduction{};
    bool has_custom_border_colors{};
    bool has_srgb_border_color{};
    bool needs_swizzle_mapping{};
};

struct TextureCacheParams {
    static constexpr bool FRAMEBUFFER_BLITS = false;
    static constexpr bool HAS_EMULATED_COPIES = false;
    static constexpr bool HAS_DEVICE_MEMORY_INFO = true;
    static constexpr bool IMPLEMENTS_ASYNC_DOWNLOADS = true;
    static constexpr bool HAS_MSAA_DOWNLOADS = true;

    using Runtime = Vulkan::TextureCacheRuntime;
    using Image = Vulkan::Image;
    using ImageAlloc = Vulkan::ImageAlloc;
    using ImageView = Vulkan::ImageView;
    using Sampler = Vulkan::Sampler;
    using Framebuffer = Vulkan::Framebuffer;
    using AsyncBuffer = Vulkan::StagingBufferRef;
    using BufferType = VkBuffer;
};

using TextureCache = VideoCommon::TextureCache<TextureCacheParams>;

/// The render pass targets sampled while rendered (TextureCache::FeedbackTargetMask) that are
/// attachments of the framebuffer, with every target slot of their images. Images rendered
/// through other attachments (multisampled scratch images of a mixed-samples framebuffer) are
/// left out: the draws don't write them while sampling them.
template <class Cache>
[[nodiscard]] FeedbackTargets MakeFeedbackTargets(Cache& cache, const Framebuffer& framebuffer) {
    FeedbackTargets targets;
    const u32 mask = cache.FeedbackTargetMask();
    if (mask == 0) {
        return targets;
    }
    const auto& attachments = framebuffer.Images();
    const auto attachments_end = attachments.begin() + framebuffer.NumImages();
    for (u32 slot = 0; slot < VideoCommon::NUM_RT; ++slot) {
        if ((mask & (1u << slot)) == 0) {
            continue;
        }
        const VideoCommon::ImageId image_id = cache.RenderTargetImage(slot);
        if (!image_id) {
            continue;
        }
        const VkImage handle = cache.GetImage(image_id).Handle();
        if (std::find(attachments.begin(), attachments_end, handle) == attachments_end ||
            std::find(targets.images.begin(), targets.images.begin() + targets.count, handle) !=
                targets.images.begin() + targets.count) {
            continue;
        }
        targets.images[targets.count] = handle;
        targets.ranges[targets.count] = VkImageSubresourceRange{
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = VK_REMAINING_MIP_LEVELS,
            .baseArrayLayer = 0,
            .layerCount = VK_REMAINING_ARRAY_LAYERS,
        };
        ++targets.count;
    }
    // Every slot rendering one of the images is in the feedback loop layout with it.
    for (u32 slot = 0; slot < VideoCommon::NUM_RT; ++slot) {
        const VideoCommon::ImageId image_id = cache.RenderTargetImage(slot);
        if (!image_id) {
            continue;
        }
        const VkImage handle = cache.GetImage(image_id).Handle();
        if (std::find(targets.images.begin(), targets.images.begin() + targets.count, handle) !=
            targets.images.begin() + targets.count) {
            targets.mask |= 1u << slot;
        }
    }
    return targets;
}

} // namespace Vulkan
