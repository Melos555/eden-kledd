// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <span>
#include <type_traits>
#include <vector>

#include "common/thread_worker.h"
#include "shader_recompiler/shader_info.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/renderer_vulkan/fixed_pipeline_state.h"
#include "video_core/renderer_vulkan/pipeline_helper.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_descriptor_buffer.h"
#include "video_core/renderer_vulkan/vk_descriptor_pool.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace VideoCore {
class ShaderNotify;
}

namespace Vulkan {

struct GraphicsPipelineCacheKey {
    std::array<u64, 6> unique_hashes;
    FixedPipelineState state;

    size_t Hash() const noexcept;

    bool operator==(const GraphicsPipelineCacheKey& rhs) const noexcept;

    bool operator!=(const GraphicsPipelineCacheKey& rhs) const noexcept {
        return !operator==(rhs);
    }

    size_t Size() const noexcept {
        return sizeof(unique_hashes) + state.Size();
    }
};
static_assert(std::has_unique_object_representations_v<GraphicsPipelineCacheKey>);
static_assert(std::is_trivially_copyable_v<GraphicsPipelineCacheKey>);
static_assert(std::is_trivially_constructible_v<GraphicsPipelineCacheKey>);

} // namespace Vulkan

namespace std {
template <>
struct hash<Vulkan::GraphicsPipelineCacheKey> {
    size_t operator()(const Vulkan::GraphicsPipelineCacheKey& k) const noexcept {
        return k.Hash();
    }
};
} // namespace std

namespace Vulkan {

class Device;
class PipelineStatistics;
class RenderPassCache;
class RescalingPushConstant;
class RenderAreaPushConstant;
class Scheduler;

/// Keys of the four graphics pipeline library parts a pipeline is made of
/// (VK_EXT_graphics_pipeline_library): parts with equal keys are interchangeable. Each hashes the
/// Vulkan state the part is created with, its shaders' SPIR-V, its descriptor set layout and the
/// render pass compatibility (formats, samples) libraries linked together must share.
struct PipelineLibraryKeys {
    u64 vertex_input{};
    u64 pre_rasterization{};
    u64 fragment_shader{};
    u64 fragment_output{};
};

/// EDEN_LIBRARY_KEY_DIAG=1: logs how many distinct library parts the pipelines built so far have.
void LogPipelineLibraryKeys();

class GraphicsPipeline {
    static constexpr size_t NUM_STAGES = Tegra::Engines::Maxwell3D::Regs::MaxShaderStage;

public:
    explicit GraphicsPipeline(
        Scheduler& scheduler, BufferCache& buffer_cache, TextureCache& texture_cache,
        vk::PipelineCache& pipeline_cache, VideoCore::ShaderNotify* shader_notify,
        const Device& device, DescriptorPool& descriptor_pool,
        GuestDescriptorQueue& guest_descriptor_queue,
        DescriptorBufferRing& descriptor_buffer_ring, Common::ThreadWorker* worker_thread,
        PipelineStatistics* pipeline_statistics, RenderPassCache& render_pass_cache,
        const GraphicsPipelineCacheKey& key, std::array<vk::ShaderModule, NUM_STAGES> stages,
        std::array<vk::ShaderModule, NUM_STAGES> plain_stages,
        const std::array<const Shader::Info*, NUM_STAGES>& infos,
        const std::array<u64, NUM_STAGES>& spirv_hashes = {},
        const std::array<u64, NUM_STAGES>& plain_spirv_hashes = {},
        PipelineLibraryCache* library_cache = nullptr, bool part_sets = false);

    bool HasDynamicVertexInput() const noexcept { return key.state.dynamic_vertex_input; }
    bool SupportsAlphaToCoverage() const noexcept {
        return fragment_has_color0_output;
    }

    bool SupportsAlphaToOne() const noexcept {
        return fragment_has_color0_output;
    }

    bool UsesExtendedDynamicState() const noexcept {
        return key.state.extended_dynamic_state != 0;
    }
    GraphicsPipeline& operator=(GraphicsPipeline&&) noexcept = delete;
    GraphicsPipeline(GraphicsPipeline&&) noexcept = delete;

    GraphicsPipeline& operator=(const GraphicsPipeline&) = delete;
    GraphicsPipeline(const GraphicsPipeline&) = delete;

    void AddTransition(GraphicsPipeline* transition);

    bool Configure(bool is_indexed) {
        return configure_func(this, is_indexed);
    }

    /// True when a shader samples a texture whose handle arrives as a vertex attribute.
    [[nodiscard]] bool UsesAttributeHandle() const noexcept {
        return uses_attribute_handle;
    }

    /// Handle bound to those textures by the next Configure.
    void SetAttributeHandle(u32 handle) noexcept {
        attribute_handle = handle;
    }

    [[nodiscard]] GraphicsPipeline* Next(const GraphicsPipelineCacheKey& current_key) noexcept {
        if (key == current_key) {
            return this;
        }
        const auto it{std::find(transition_keys.begin(), transition_keys.end(), current_key)};
        return it != transition_keys.end() ? transitions[std::distance(transition_keys.begin(), it)]
                                           : nullptr;
    }

    [[nodiscard]] bool IsBuilt() const noexcept {
        return is_built.load(std::memory_order::relaxed);
    }

    /// A stage writes memory (storage buffers, images, global memory)
    [[nodiscard]] bool HasSideEffects() const noexcept {
        return has_side_effects;
    }

    template <typename Spec>
    static auto MakeConfigureSpecFunc() {
        return [](GraphicsPipeline* pl, bool is_indexed) { return pl->ConfigureImpl<Spec>(is_indexed); };
    }

    void SetEngine(Tegra::Engines::Maxwell3D* maxwell3d_, Tegra::MemoryManager* gpu_memory_) {
        maxwell3d = maxwell3d_;
        gpu_memory = gpu_memory_;
    }

private:
    template <typename Spec>
    bool ConfigureImpl(bool is_indexed);

    /// The set update template writing only the elements up to `limits` of the limited arrays,
    /// made on first use; nullptr when the pipeline has too many such templates already.
    VkDescriptorUpdateTemplate LimitedTemplate(
        const std::array<u32, MAX_TEXTURE_ARRAY_LIMITS>& limits);

    /// `limited_template`: set update draws write the limited arrays only up to `array_limits`.
    bool ConfigureDraw(const RescalingPushConstant& rescaling,
                       const RenderAreaPushConstant& render_area, bool reports_reads,
                       const std::array<u32, MAX_TEXTURE_ARRAY_LIMITS>& array_limits,
                       VkDescriptorUpdateTemplate limited_template, u32 table_map_version,
                       const FeedbackTargets& feedback_targets);
    /// Descriptors (set 0 and GPU texture table) of images rendered in the feedback loop layout
    /// in this draw's pass: written with that layout.
    void ApplyFeedbackLayouts(const FeedbackTargets& feedback, ColorSamples& color_samples);
    /// GPU texture table arrays reading the bound depth image (TextureCache::TableDepthReads).
    void TableDepthFeedback(bool writes_depth, bool writes_stencil);

    void MakePipeline(VkRenderPass render_pass);

    void Validate();

    const GraphicsPipelineCacheKey key;
    /// EDEN_FEEDBACK_CLASSIFY diagnostics: whether the draw can write what it samples while bound.
    void ClassifyFeedbackReads();

    Tegra::Engines::Maxwell3D* maxwell3d;
    Tegra::MemoryManager* gpu_memory;
    const Device& device;
    TextureCache& texture_cache;
    BufferCache& buffer_cache;
    vk::PipelineCache& pipeline_cache;
    Scheduler& scheduler;
    GuestDescriptorQueue& guest_descriptor_queue;
    DescriptorBufferRing& descriptor_buffer_ring;

    bool (*configure_func)(GraphicsPipeline*, bool){};

    std::vector<GraphicsPipelineCacheKey> transition_keys;
    std::vector<GraphicsPipeline*> transitions;

    std::array<vk::ShaderModule, NUM_STAGES> spv_modules;
    /// Read feedback: the stages' variants without its stores (empty for stages without it), and
    /// the pipeline built with them, bound for draws with nothing to report.
    std::array<vk::ShaderModule, NUM_STAGES> plain_spv_modules;
    vk::Pipeline plain_pipeline;
    bool has_plain_variant{};
    bool last_draw_plain{}; ///< for the read feedback counters

    std::array<Shader::Info, NUM_STAGES> stage_infos;
    std::array<u32, 5> enabled_uniform_buffer_masks{};
    VideoCommon::UniformBufferSizes uniform_buffer_sizes{};
    u32 num_descriptor_entries{};
    size_t num_image_elements{};
    u32 num_textures{};
    u32 attribute_handle{};
    bool uses_attribute_handle{};
    bool fragment_has_color0_output{};

    vk::DescriptorSetLayout descriptor_set_layout;
    DescriptorAllocator descriptor_allocator;
    /// PartDescriptorSetsEnabled: descriptor_set_layout/allocator/update template hold the
    /// pre-rasterization stages' set (0), these the fragment stage's (2), written from the
    /// payload's fragment part (fragment_payload_offset bytes in).
    bool part_descriptor_sets{};
    vk::DescriptorSetLayout fragment_set_layout;
    vk::DescriptorSetLayout empty_set_layout;
    DescriptorAllocator fragment_allocator;
    vk::DescriptorUpdateTemplate fragment_update_template;
    /// The fragment set is pushed (one push set per pipeline: the part with the textures).
    bool fragment_push{};
    /// Its push template, made again for the whole-pipeline layout if libraries fall back.
    void MakeFragmentPushTemplate();
    size_t fragment_payload_offset{};
    /// PartDescriptorSetsEnabled: the stages' SPIR-V hashes (0 without the stage; plain: of the
    /// read feedback plain variants, 0 for stages without one), the part set layouts' binding
    /// hashes, and the pipeline library keys MakePipeline computes from them and the state.
    std::array<u64, NUM_STAGES> spirv_hashes{};
    std::array<u64, NUM_STAGES> plain_spirv_hashes{};
    u64 pre_rasterization_layout_hash{};
    u64 fragment_layout_hash{};
    bool pre_rasterization_uses_table{};
    bool fragment_uses_table{};
    PipelineLibraryKeys library_keys{};
    PipelineLibraryKeys plain_library_keys{};

    /// Built while playing with pipeline libraries (EDEN_PIPELINE_LIBRARIES): pipeline_layout is
    /// then the union of the libraries' layouts (independent sets), pipeline the fast link of
    /// `libraries` (plain_pipeline of plain_libraries), replaced by the optimized link once the
    /// library cache's worker made it (optimize_state, swapped in by a draw's commands).
    bool MakeFromLibraries(VkRenderPass render_pass, const VkGraphicsPipelineCreateInfo& state,
                           std::span<const VkPipelineShaderStageCreateInfo> stages,
                           std::span<const VkPipelineShaderStageCreateInfo> plain_stages);
    void Optimize();
    PipelineLibraryCache* library_cache{};
    vk::PipelineLayout pre_rasterization_library_layout;
    vk::PipelineLayout fragment_library_layout;
    std::array<VkPipeline, 4> libraries{};
    std::array<VkPipeline, 4> plain_libraries{};
    vk::Pipeline optimized_pipeline;
    vk::Pipeline optimized_plain_pipeline;
    enum OptimizeState : u32 { NotOptimizing, Optimizing, OptimizedReady, Swapping, Optimized };
    std::atomic<u32> optimize_state{NotOptimizing};
    u64 retire_tick{};
    VkRenderPass library_render_pass{};

    vk::PipelineLayout pipeline_layout;
    vk::DescriptorUpdateTemplate descriptor_update_template;
    vk::Pipeline pipeline;

    DescriptorBufferLayout descriptor_buffer_layout;
    std::vector<DescriptorUpdateEntry> last_descriptor_payload;
    /// vk::DescriptorObjectDestructions when last_descriptor_payload was written.
    u64 last_descriptor_destructions{};
    bool has_side_effects{false};
    VkDeviceSize last_descriptor_buffer_offset{};
    u32 last_descriptor_buffer_chunk{};
    u64 last_descriptor_buffer_generation{};

    std::condition_variable build_condvar;
    std::mutex build_mutex;
    std::atomic_bool is_built{false};
    bool uses_push_descriptor{false};
    bool uses_descriptor_buffer{false};

    /// Texture array limits (TEXTURE_ARRAY_LIMITS_OFFSET): arrays limited, and for each its
    /// update template entry. Set update draws write only the elements up to the limits, with a
    /// template per set of limits (a few per pipeline: limits follow constant buffer sizes).
    u32 num_texture_array_limits{};
    std::array<u32, MAX_TEXTURE_ARRAY_LIMITS> texture_array_limit_entries{};
    /// texture_array_limit_entries value of a GPU texture table array (it has no entry).
    static constexpr u32 TABLE_LIMIT_ENTRY = ~0U;
    bool writes_limited_arrays{};

    /// Some stage reads texture arrays through the GPU texture table (set 1, its push word).
    bool uses_texture_table{};
    /// Surface model, stage 2: stages whose single 2D textures may be read as part of a larger
    /// image (their shaders take logical sizes in push constants).
    std::array<bool, Maxwell::MaxShaderStage> stage_surface_logical{};
    bool uses_surface_logical{};
    /// The table's image kinds the stages read, registered with it on the first draw.
    std::vector<u32> table_kinds;
    bool table_kinds_registered{};
    std::vector<VkDescriptorUpdateTemplateEntry> template_entries;
    struct LimitedUpdateTemplate {
        std::array<u32, MAX_TEXTURE_ARRAY_LIMITS> limits;
        vk::DescriptorUpdateTemplate update_template;
    };
    std::vector<LimitedUpdateTemplate> limited_templates;
    std::array<u32, MAX_TEXTURE_ARRAY_LIMITS> last_texture_array_limits{};

    // EDEN_FRAME_DIAG reuse report: this pipeline's previous draw.
    u64 reuse_diag_handles{};
    u64 reuse_diag_entry_changes{~0ULL};
};

} // namespace Vulkan
