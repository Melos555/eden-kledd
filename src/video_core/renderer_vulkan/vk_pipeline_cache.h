// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <condition_variable>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <mutex>
#include <type_traits>
#include "common/container/unordered_map.h"
#include <unordered_set>
#include <vector>

#include "common/common_types.h"
#include "common/thread_worker.h"
#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/value.h"
#include "shader_recompiler/frontend/maxwell/control_flow.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/object_pool.h"
#include "shader_recompiler/profile.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/renderer_vulkan/fixed_pipeline_state.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_compute_pipeline.h"
#include "video_core/renderer_vulkan/vk_graphics_pipeline.h"
#include "video_core/renderer_vulkan/vk_pipeline_library.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/shader_cache.h"

namespace Core {
class System;
}

namespace Shader::IR {
struct Program;
}

namespace VideoCore {
class ShaderNotify;
}

namespace Vulkan {

using Maxwell = Tegra::Engines::Maxwell3D::Regs;

struct ComputePipelineCacheKey {
    u64 unique_hash;
    u32 shared_memory_size;
    std::array<u32, 3> workgroup_size;

    size_t Hash() const noexcept;

    bool operator==(const ComputePipelineCacheKey& rhs) const noexcept;

    bool operator!=(const ComputePipelineCacheKey& rhs) const noexcept {
        return !operator==(rhs);
    }
};
static_assert(std::has_unique_object_representations_v<ComputePipelineCacheKey>);
static_assert(std::is_trivially_copyable_v<ComputePipelineCacheKey>);
static_assert(std::is_trivially_constructible_v<ComputePipelineCacheKey>);

} // namespace Vulkan

namespace std {

template <>
struct hash<Vulkan::ComputePipelineCacheKey> {
    size_t operator()(const Vulkan::ComputePipelineCacheKey& k) const noexcept {
        return k.Hash();
    }
};

} // namespace std

namespace Vulkan {

class ComputePipeline;
class DescriptorPool;
class Device;
class PipelineStatistics;
class RenderPassCache;
class Scheduler;

using VideoCommon::ShaderInfo;

struct ShaderPools {
    void ReleaseContents() {
        flow_block.ReleaseContents();
        block.ReleaseContents();
        inst.ReleaseContents();
    }

    Shader::ObjectPool<Shader::IR::Inst> inst{8192};
    Shader::ObjectPool<Shader::IR::Block> block{32};
    Shader::ObjectPool<Shader::Maxwell::Flow::Block> flow_block{32};
};

class PipelineCache : public VideoCommon::ShaderCache {
public:
    /// Whether guest pipelines take their vertex strides from vkCmdBindVertexBuffers2.
    [[nodiscard]] bool UsesBoundVertexStrides() const noexcept {
        return dynamic_features.has_extended_dynamic_state &&
               !dynamic_features.has_dynamic_vertex_input;
    }

    explicit PipelineCache(Tegra::MaxwellDeviceMemoryManager& device_memory_, const Device& device,
                           Scheduler& scheduler, DescriptorPool& descriptor_pool,
                           GuestDescriptorQueue& guest_descriptor_queue,
                           DescriptorBufferRing& descriptor_buffer_ring,
                           RenderPassCache& render_pass_cache, BufferCache& buffer_cache,
                           TextureCache& texture_cache, VideoCore::ShaderNotify& shader_notify_);
    ~PipelineCache();

    [[nodiscard]] GraphicsPipeline* CurrentGraphicsPipeline();

    [[nodiscard]] ComputePipeline* CurrentComputePipeline();

    void LoadDiskResources(u64 title_id, std::stop_token stop_loading,
                           const VideoCore::DiskResourceLoadCallback& callback);

private:
    [[nodiscard]] GraphicsPipeline* CurrentGraphicsPipelineSlowPath();

    [[nodiscard]] GraphicsPipeline* BuiltPipeline(GraphicsPipeline* pipeline) const noexcept;

    std::unique_ptr<GraphicsPipeline> CreateGraphicsPipeline();

    /// Asynchronous translation (with asynchronous shaders): a new graphics pipeline is translated,
    /// emitted and built on the pipeline workers from a snapshot of its environments taken at the
    /// draw (VideoCommon::GraphicsSnapshotEnvironment), instead of translating on the GPU thread.
    struct PendingGraphicsPipeline {
        std::vector<std::unique_ptr<VideoCommon::GraphicsSnapshotEnvironment>> snapshots;
        std::unique_ptr<GraphicsPipeline> pipeline; ///< Set by the job
        bool may_write_memory{};                    ///< CodeMayWriteMemory of a stage
        bool done{};                                ///< Under the cache's pending_mutex
        /// A worker's translation read shader code outside the snapshot (live memory, later
        /// than the draw): not installed, the key is built at a draw instead.
        bool retry_at_draw{};
        /// Taken by the thread that runs the job: a worker, or the GPU thread for a draw that
        /// must wait for the pipeline before a worker started it.
        std::atomic_bool claimed{};
    };
    /// Queues the current key's pipeline (GPU thread).
    void StartAsyncGraphicsPipeline();
    /// Moves finished pipelines into graphics_cache (GPU thread).
    void InstallFinishedPipelines();
    /// Translates, emits and builds a claimed pending pipeline from its snapshots.
    void RunPendingGraphicsPipeline(const GraphicsPipelineCacheKey& key,
                                    const std::shared_ptr<PendingGraphicsPipeline>& pending,
                                    ShaderPools& pools, bool build_in_parallel, bool at_draw);
    /// The draw's pipeline while it is pending: null to skip the draw, else the pipeline after
    /// waiting for it, as BuiltPipeline decides for pipelines being built.
    [[nodiscard]] GraphicsPipeline* PendingPipeline(
        const std::shared_ptr<PendingGraphicsPipeline>& pending);
    [[nodiscard]] bool MustWaitForPipeline(bool side_effects) const noexcept;

    /// Whether a graphics pipeline gets descriptor sets per part (pre-rasterization 0, fragment
    /// 2): the ones built from pipeline libraries (built while playing), or all with
    /// EDEN_PART_DESCRIPTOR_SETS=1. The others keep one set (pushed where supported).
    [[nodiscard]] bool UsesPartDescriptorSets(bool at_boot, u64 key_hash) const noexcept {
        return PartDescriptorSetsEnabled() ||
               (library_cache && (!at_boot || PipelineLibrariesAtBootTest(key_hash)));
    }

    std::unique_ptr<GraphicsPipeline> CreateGraphicsPipeline(
        ShaderPools& pools, const GraphicsPipelineCacheKey& key,
        std::span<Shader::Environment* const> envs, PipelineStatistics* statistics,
        bool build_in_parallel, bool at_boot = false);

    std::unique_ptr<ComputePipeline> CreateComputePipeline(const ComputePipelineCacheKey& key,
                                                           const ShaderInfo* shader);

    std::unique_ptr<ComputePipeline> CreateComputePipeline(ShaderPools& pools,
                                                           const ComputePipelineCacheKey& key,
                                                           Shader::Environment& env,
                                                           PipelineStatistics* statistics,
                                                           bool build_in_parallel);

    void SerializeVulkanPipelineCache(const std::filesystem::path& filename,
                                      const vk::PipelineCache& pipeline_cache, u32 cache_version);

    vk::PipelineCache LoadVulkanPipelineCache(const std::filesystem::path& filename,
                                              u32 expected_cache_version);

    void QueueVulkanPipelineCacheFlush();

    const Device& device;
    Scheduler& scheduler;
    DescriptorPool& descriptor_pool;
    GuestDescriptorQueue& guest_descriptor_queue;
    DescriptorBufferRing& descriptor_buffer_ring;
    RenderPassCache& render_pass_cache;
    BufferCache& buffer_cache;
    TextureCache& texture_cache;
    VideoCore::ShaderNotify& shader_notify;
    bool use_asynchronous_shaders{};
    bool use_vulkan_pipeline_cache{};
    /// Shaders report the texture array elements they read (VideoCommon::ReadFeedbackEnabled).
    bool read_feedback{};

    GraphicsPipelineCacheKey graphics_key{};
    GraphicsPipeline* current_pipeline{};

    ::Common::unordered_map<ComputePipelineCacheKey, std::unique_ptr<ComputePipeline>> compute_cache;
    /// EDEN_PIPELINE_LIBRARIES with device support: libraries of the pipelines built while
    /// playing (before graphics_cache: outlives the pipelines linked from them).
    std::unique_ptr<PipelineLibraryCache> library_cache;
    ::Common::unordered_map<GraphicsPipelineCacheKey, std::unique_ptr<GraphicsPipeline>> graphics_cache;

    ShaderPools main_pools;

    /// EDEN_SNAPSHOT_DIAG=1 (diagnostics): how much guest state translating this draw's shaders
    /// could read (bound constant buffers, the texture header table): what a snapshot taken at
    /// the draw would copy so translation could run on another thread. New pipelines also time
    /// that copy.
    void SnapshotSizeDiag(bool new_pipeline);

    /// EDEN_SHADOW_TRANSLATE=1 (prototype measurement): each new graphics pipeline is also
    /// translated and emitted on shadow_worker from a snapshot of its environments taken at the
    /// draw, timed and compared with the SPIR-V the GPU thread made.
    void ShadowTranslate(const GraphicsPipelineCacheKey& key,
                         std::span<VideoCommon::GraphicsSnapshotEnvironment* const> envs,
                         const std::vector<u64>& expected, double snapshot_us,
                         std::chrono::steady_clock::time_point queued);
    std::vector<u64>* shadow_expected{};

    bool async_translation{};
    ::Common::unordered_map<GraphicsPipelineCacheKey, std::shared_ptr<PendingGraphicsPipeline>>
        pending_graphics; ///< GPU thread only
    /// Keys whose asynchronous translation read code outside its snapshot: built at the draw.
    std::unordered_set<GraphicsPipelineCacheKey> keys_built_at_draw;
    std::mutex pending_mutex;
    std::condition_variable pending_condvar;
    std::vector<std::pair<GraphicsPipelineCacheKey, std::shared_ptr<PendingGraphicsPipeline>>>
        finished_graphics; ///< Under pending_mutex
    std::atomic_bool any_finished{};

    Shader::Profile profile;
    Shader::HostTranslateInfo host_info;

    std::filesystem::path pipeline_cache_filename;

    std::filesystem::path vulkan_pipeline_cache_filename;
    vk::PipelineCache vulkan_pipeline_cache;
    size_t pipelines_since_flush{};
    std::chrono::steady_clock::time_point last_flush{};
    std::atomic<size_t> last_cache_size{};
    std::atomic_bool flush_in_flight{};

    Common::ThreadWorker workers;
    Common::ThreadWorker serialization_thread;
    Common::ThreadWorker shadow_worker;
    DynamicFeatures dynamic_features;
};

} // namespace Vulkan
