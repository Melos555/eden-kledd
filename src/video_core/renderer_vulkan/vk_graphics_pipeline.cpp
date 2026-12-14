// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstring>
#include <iostream>
#include <optional>
#include <vector>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <span>

#include <boost/container/small_vector.hpp>
#include <boost/container/static_vector.hpp>
#include <format>

#include "video_core/renderer_vulkan/pipeline_helper.h"

#include "common/bit_field.h"
#include "common/cityhash.h"
#include "common/scope_exit.h"
#include "video_core/renderer_vulkan/maxwell_to_vk.h"
#include "video_core/renderer_vulkan/pipeline_statistics.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_graphics_pipeline.h"
#include "video_core/frame_diag.h"
#include "video_core/renderer_vulkan/vk_render_pass_cache.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/shader_notify.h"
#include "video_core/texture_cache/texture_cache.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/gpu_logging/gpu_logging.h"
#include "common/settings.h"

#if defined(_MSC_VER) && defined(NDEBUG)
#define LAMBDA_FORCEINLINE [[msvc::forceinline]]
#else
#define LAMBDA_FORCEINLINE
#endif

namespace Vulkan {
namespace {
/// EDEN_BINDLESS_COST: texture arrays of the pipelines built (kinds a GPU table would need image
/// arrays for, and arrays it couldn't take: secondary handles, texture buffers aren't arrays here).
struct ArrayKindDiag {
    std::mutex mutex;
    std::set<u32> kinds;
    u64 arrays = 0, secondary = 0, index_cbuf = 0, attribute = 0;
};
ArrayKindDiag& GetArrayKindDiag() {
    static ArrayKindDiag diag;
    return diag;
}
void NoteArrayKinds(const Shader::Info& info) {
    ArrayKindDiag& diag = GetArrayKindDiag();
    std::scoped_lock lock{diag.mutex};
    for (const auto& desc : info.texture_descriptors) {
        if (desc.count <= 1) {
            continue;
        }
        ++diag.arrays;
        diag.secondary += desc.has_secondary;
        diag.index_cbuf += desc.has_index_cbuf;
        diag.attribute += desc.cbuf_index == Shader::ATTRIBUTE_HANDLE_CBUF_INDEX;
        diag.kinds.insert(static_cast<u32>(desc.type) | u32{desc.is_depth} << 8 |
                          u32{desc.is_multisample} << 9 | u32{desc.is_integer} << 10);
    }
}

// EDEN_DESC_DIAG=1: for dynamically indexed texture arrays, logs the compiled array size against
// how many elements fit in the bound constant buffer and how many of those hold a handle. Each
// distinct case is logged at its 1st, 10th, 100th... draw.
bool DescDiagEnabled() {
    static const bool enabled = std::getenv("EDEN_DESC_DIAG") != nullptr;
    return enabled;
}

u64 DescDiagCount(const std::string& key) {
    static std::mutex mutex;
    static std::unordered_map<std::string, u64> counts;
    std::scoped_lock lock{mutex};
    if (counts.size() >= 512 && !counts.contains(key)) {
        return 0;
    }
    const u64 count = ++counts[key];
    u64 power = 1;
    while (power < count) {
        power *= 10;
    }
    return power == count ? count : 0;
}

using boost::container::small_vector;
using boost::container::static_vector;
using Shader::ImageBufferDescriptor;
using Shader::Backend::SPIRV::RENDERAREA_LAYOUT_OFFSET;
using Shader::Backend::SPIRV::RESCALING_LAYOUT_DOWN_FACTOR_OFFSET;
using Shader::Backend::SPIRV::RESCALING_LAYOUT_WORDS_OFFSET;
using Tegra::Texture::TexturePair;
using VideoCore::Surface::PixelFormat;
using VideoCore::Surface::PixelFormatFromDepthFormat;
using VideoCore::Surface::PixelFormatFromRenderTargetFormat;

constexpr size_t NUM_STAGES = Maxwell::MaxShaderStage;

DescriptorLayoutBuilder MakeBuilder(const Device& device, std::span<const Shader::Info> infos) {
    DescriptorLayoutBuilder builder{device};
    for (size_t index = 0; index < infos.size(); ++index) {
        static constexpr std::array stages{
            VK_SHADER_STAGE_VERTEX_BIT,
            VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
            VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
            VK_SHADER_STAGE_GEOMETRY_BIT,
            VK_SHADER_STAGE_FRAGMENT_BIT,
        };
        builder.Add(infos[index], stages.at(index));
    }
    return builder;
}

template <class StencilFace>
VkStencilOpState GetStencilFaceState(const StencilFace& face) {
    return {
        .failOp = MaxwellToVK::StencilOp(face.ActionStencilFail()),
        .passOp = MaxwellToVK::StencilOp(face.ActionDepthPass()),
        .depthFailOp = MaxwellToVK::StencilOp(face.ActionDepthFail()),
        .compareOp = MaxwellToVK::ComparisonOp(face.TestFunc()),
        .compareMask = 0,
        .writeMask = 0,
        .reference = 0,
    };
}

bool SupportsPrimitiveRestart(VkPrimitiveTopology topology) {
    static constexpr std::array unsupported_topologies{
        VK_PRIMITIVE_TOPOLOGY_POINT_LIST,
        VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY,
        VK_PRIMITIVE_TOPOLOGY_PATCH_LIST,
        // VK_PRIMITIVE_TOPOLOGY_QUAD_LIST_EXT,
    };
    return std::ranges::find(unsupported_topologies, topology) == unsupported_topologies.end();
}

bool IsLine(VkPrimitiveTopology topology) {
    static constexpr std::array line_topologies{
        VK_PRIMITIVE_TOPOLOGY_LINE_LIST, VK_PRIMITIVE_TOPOLOGY_LINE_STRIP,
        // VK_PRIMITIVE_TOPOLOGY_LINE_LOOP_EXT,
    };
    return std::ranges::find(line_topologies, topology) != line_topologies.end();
}

VkViewportSwizzleNV UnpackViewportSwizzle(u16 swizzle) {
    union Swizzle {
        u32 raw;
        BitField<0, 3, Maxwell::ViewportSwizzle> x;
        BitField<4, 3, Maxwell::ViewportSwizzle> y;
        BitField<8, 3, Maxwell::ViewportSwizzle> z;
        BitField<12, 3, Maxwell::ViewportSwizzle> w;
    };
    const Swizzle unpacked{swizzle};
    return VkViewportSwizzleNV{
        .x = MaxwellToVK::ViewportSwizzle(unpacked.x),
        .y = MaxwellToVK::ViewportSwizzle(unpacked.y),
        .z = MaxwellToVK::ViewportSwizzle(unpacked.z),
        .w = MaxwellToVK::ViewportSwizzle(unpacked.w),
    };
}

PixelFormat DecodeFormat(u8 encoded_format) {
    const auto format{static_cast<Tegra::RenderTargetFormat>(encoded_format)};
    if (format == Tegra::RenderTargetFormat::NONE) {
        return PixelFormat::Invalid;
    }
    return PixelFormatFromRenderTargetFormat(format);
}

RenderPassKey MakeRenderPassKey(const FixedPipelineState& state, const Device& device) {
    RenderPassKey key{};
    std::ranges::transform(state.color_formats, key.color_formats.begin(), DecodeFormat);
    if (state.depth_enabled != 0) {
        const auto depth_format{static_cast<Tegra::DepthFormat>(state.depth_format.Value())};
        key.depth_format = PixelFormatFromDepthFormat(depth_format);
    } else {
        key.depth_format = PixelFormat::Invalid;
    }
    key.samples = MaxwellToVK::MsaaMode(state.msaa_mode);
    const bool has_color = std::ranges::any_of(key.color_formats, [](PixelFormat format) {
        return format != PixelFormat::Invalid;
    });
    key.resolve_color =
        key.samples != VK_SAMPLE_COUNT_1_BIT && has_color && device.IsTiler();
    return key;
}

size_t NumAttachments(const FixedPipelineState& state) {
    size_t num{};
    for (size_t index = 0; index < Maxwell::NumRenderTargets; ++index) {
        const auto format{static_cast<Tegra::RenderTargetFormat>(state.color_formats[index])};
        if (format != Tegra::RenderTargetFormat::NONE) {
            num = index + 1;
        }
    }
    return num;
}

template <typename Spec>
bool Passes(const std::array<vk::ShaderModule, NUM_STAGES>& modules,
            const std::array<Shader::Info, NUM_STAGES>& stage_infos) {
    for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
        if (!Spec::enabled_stages[stage] && modules[stage]) {
            return false;
        }
        const auto& info{stage_infos[stage]};
        if constexpr (!Spec::has_storage_buffers) {
            if (!info.storage_buffers_descriptors.empty()) {
                return false;
            }
        }
        if constexpr (!Spec::has_texture_buffers) {
            if (!info.texture_buffer_descriptors.empty()) {
                return false;
            }
        }
        if constexpr (!Spec::has_image_buffers) {
            if (!info.image_buffer_descriptors.empty()) {
                return false;
            }
        }
        if constexpr (!Spec::has_images) {
            if (!info.image_descriptors.empty()) {
                return false;
            }
        }
    }
    return true;
}

using ConfigureFuncPtr = bool (*)(GraphicsPipeline*, bool);

template <typename Spec, typename... Specs>
ConfigureFuncPtr FindSpec(const std::array<vk::ShaderModule, NUM_STAGES>& modules,
                          const std::array<Shader::Info, NUM_STAGES>& stage_infos) {
    if constexpr (sizeof...(Specs) > 0) {
        if (!Passes<Spec>(modules, stage_infos)) {
            return FindSpec<Specs...>(modules, stage_infos);
        }
    }
    return GraphicsPipeline::MakeConfigureSpecFunc<Spec>();
}

struct SimpleVertexFragmentSpec {
    static constexpr std::array<bool, 5> enabled_stages{true, false, false, false, true};
    static constexpr bool has_storage_buffers = false;
    static constexpr bool has_texture_buffers = false;
    static constexpr bool has_image_buffers = false;
    static constexpr bool has_images = false;
};

struct SimpleVertexSpec {
    static constexpr std::array<bool, 5> enabled_stages{true, false, false, false, false};
    static constexpr bool has_storage_buffers = false;
    static constexpr bool has_texture_buffers = false;
    static constexpr bool has_image_buffers = false;
    static constexpr bool has_images = false;
};

struct SimpleStorageSpec {
    static constexpr std::array<bool, 5> enabled_stages{true, false, false, false, true};
    static constexpr bool has_storage_buffers = true;
    static constexpr bool has_texture_buffers = false;
    static constexpr bool has_image_buffers = false;
    static constexpr bool has_images = false;
};

struct SimpleImageSpec {
    static constexpr std::array<bool, 5> enabled_stages{true, false, false, false, true};
    static constexpr bool has_storage_buffers = false;
    static constexpr bool has_texture_buffers = false;
    static constexpr bool has_image_buffers = false;
    static constexpr bool has_images = true;
};

struct DefaultSpec {
    static constexpr std::array<bool, 5> enabled_stages{true, true, true, true, true};
    static constexpr bool has_storage_buffers = true;
    static constexpr bool has_texture_buffers = true;
    static constexpr bool has_image_buffers = true;
    static constexpr bool has_images = true;
};

ConfigureFuncPtr ConfigureFunc(const std::array<vk::ShaderModule, NUM_STAGES>& modules,
                               const std::array<Shader::Info, NUM_STAGES>& infos) {
    return FindSpec<SimpleVertexSpec, SimpleVertexFragmentSpec, SimpleStorageSpec, SimpleImageSpec,
                    DefaultSpec>(modules, infos);
}
} // Anonymous namespace

// TODO(crueter): This is the worst-formatted code I have EVER seen
GraphicsPipeline::GraphicsPipeline(
    Scheduler& scheduler_, BufferCache& buffer_cache_, TextureCache& texture_cache_,
    vk::PipelineCache& pipeline_cache_, VideoCore::ShaderNotify* shader_notify,
    const Device& device_, DescriptorPool& descriptor_pool,
    GuestDescriptorQueue& guest_descriptor_queue_, DescriptorBufferRing& descriptor_buffer_ring_,
    Common::ThreadWorker* worker_thread,
    PipelineStatistics* pipeline_statistics, RenderPassCache& render_pass_cache,
    const GraphicsPipelineCacheKey& key_, std::array<vk::ShaderModule, NUM_STAGES> stages,
    std::array<vk::ShaderModule, NUM_STAGES> plain_stages,
    const std::array<const Shader::Info*, NUM_STAGES>& infos,
    const std::array<u64, NUM_STAGES>& spirv_hashes_,
    const std::array<u64, NUM_STAGES>& plain_spirv_hashes_,
    PipelineLibraryCache* library_cache_, bool part_sets)
    : key{key_}, device{device_}, texture_cache{texture_cache_}, buffer_cache{buffer_cache_},
      pipeline_cache(pipeline_cache_), scheduler{scheduler_},
      guest_descriptor_queue{guest_descriptor_queue_},
      descriptor_buffer_ring{descriptor_buffer_ring_}, spv_modules{std::move(stages)},
      plain_spv_modules{std::move(plain_stages)}, spirv_hashes{spirv_hashes_},
      plain_spirv_hashes{plain_spirv_hashes_}, library_cache{library_cache_} {
    has_plain_variant = std::ranges::any_of(plain_spv_modules,
                                            [](const vk::ShaderModule& module) { return !!module; });
    if (shader_notify) {
        shader_notify->MarkShaderBuilding();
    }
    for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
        const Shader::Info* const info{infos[stage]};
        if (!info) {
            continue;
        }
        has_side_effects |= info->stores_global_memory ||
                            std::ranges::any_of(info->storage_buffers_descriptors,
                                                [](const auto& d) { return d.is_written; }) ||
                            std::ranges::any_of(info->image_buffer_descriptors,
                                                [](const auto& d) { return d.is_written; }) ||
                            std::ranges::any_of(info->image_descriptors,
                                                [](const auto& d) { return d.is_written; });
        stage_infos[stage] = *info;
        enabled_uniform_buffer_masks[stage] = info->constant_buffer_mask;
        std::ranges::copy(info->constant_buffer_used_sizes, uniform_buffer_sizes[stage].begin());
        num_image_elements += Shader::NumDescriptors(info->texture_buffer_descriptors);
        num_image_elements += Shader::NumDescriptors(info->image_buffer_descriptors);
        num_textures += NumSetTextureDescriptors(*info);
        num_image_elements += NumSetTextureDescriptors(*info);
        uses_texture_table |= UsesTextureTable(*info);
        stage_surface_logical[stage] =
            SurfaceLogicalEnabled(device) &&
            (std::ranges::any_of(info->texture_descriptors,
                                 Shader::Backend::SPIRV::IsSurfaceLogicalTexture) ||
             std::ranges::any_of(info->image_descriptors,
                                 Shader::Backend::SPIRV::IsSurfaceLogicalImage));
        uses_surface_logical |= stage_surface_logical[stage];
        num_image_elements += Shader::NumDescriptors(info->image_descriptors);
        if (std::getenv("EDEN_BINDLESS_COST") != nullptr) {
            NoteArrayKinds(*info);
        }
        for (const auto& desc : info->texture_descriptors) {
            uses_attribute_handle |= desc.cbuf_index == Shader::ATTRIBUTE_HANDLE_CBUF_INDEX;
        }
        num_descriptor_entries += NumDescriptorEntries(*info);
    }
    fragment_has_color0_output = stage_infos[NUM_STAGES - 1].stores_frag_color[0];

    DescriptorLayoutBuilder builder{MakeBuilder(device, stage_infos)};
    part_descriptor_sets = part_sets;
    // Per-part sets use plain descriptor sets for now: push descriptors allow one push set, and
    // the descriptor buffer path takes one set per pipeline.
    uses_push_descriptor = !part_descriptor_sets && builder.CanUsePushDescriptor();
    // Descriptor buffers and descriptor sets don't mix in a pipeline layout.
    uses_descriptor_buffer = !part_descriptor_sets && builder.CanUseDescriptorBuffer() &&
                             descriptor_buffer_ring.IsValid() && !uses_texture_table;
    descriptor_set_layout =
        builder.CreateDescriptorSetLayout(uses_push_descriptor, uses_descriptor_buffer);
    if (uses_descriptor_buffer) {
        descriptor_buffer_layout = builder.MakeDescriptorBufferLayout(*descriptor_set_layout);
        if (!descriptor_buffer_ring.CanAllocate(descriptor_buffer_layout.size)) {
            LOG_WARNING(Render_Vulkan,
                        "Graphics pipeline {:016X} needs {} descriptor bytes per draw, falling back "
                        "to sets",
                        key.Hash(), descriptor_buffer_layout.size);
            uses_descriptor_buffer = false;
            descriptor_buffer_layout = {};
            descriptor_set_layout = builder.CreateDescriptorSetLayout(uses_push_descriptor);
        }
    }

    // Texture array limits, assigned as the shaders were emitted (TextureArrayLimitsEnabled):
    // stages in order, each array of a stage without the render area constant while slots
    // remain. Builder entries are per descriptor, in the order DescriptorLayoutBuilder::Add
    // makes them.
    {
        const u32 max_limits{MaxTextureArrayLimits(device)};
        u32 entry{};
        for (const Shader::Info& info : stage_infos) {
            entry += static_cast<u32>(info.constant_buffer_descriptors.size() +
                                      info.storage_buffers_descriptors.size() +
                                      info.texture_buffer_descriptors.size() +
                                      info.image_buffer_descriptors.size());
            for (const auto& desc : info.texture_descriptors) {
                if (max_limits > 0 && !info.uses_render_area && desc.count > 1 &&
                    num_texture_array_limits < max_limits) {
                    texture_array_limit_entries[num_texture_array_limits++] =
                        desc.gpu_table ? TABLE_LIMIT_ENTRY : entry;
                }
                if (desc.gpu_table) {
                    const u32 kind{Shader::TextureTableKind(desc)};
                    if (std::ranges::find(table_kinds, kind) == table_kinds.end()) {
                        table_kinds.push_back(kind);
                    }
                    continue;
                }
                ++entry;
            }
            entry += static_cast<u32>(info.image_descriptors.size()) +
                     (info.uses_read_feedback ? 1U : 0U);
        }
        ASSERT(entry == builder.Entries().size());
    }
    writes_limited_arrays = !part_descriptor_sets && num_texture_array_limits > 0 &&
                            descriptor_set_layout &&
                            !uses_push_descriptor && !uses_descriptor_buffer &&
                            device.IsDescriptorBindingPartiallyBoundSupported();
    if (writes_limited_arrays) {
        template_entries.assign(builder.Entries().begin(), builder.Entries().end());
    }

    if (part_descriptor_sets) {
        // The pre-rasterization stages' descriptors in set 0, the fragment stage's in set 2, each
        // bound from 0 (as the shaders were emitted: StartFragmentDescriptorPart). The payload
        // keeps its order (stages in turn), so the fragment set reads its tail.
        static constexpr std::array stage_bits{
            VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
            VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, VK_SHADER_STAGE_GEOMETRY_BIT,
        };
        DescriptorLayoutBuilder pre{device};
        for (size_t stage = 0; stage < stage_bits.size(); ++stage) {
            pre.Add(stage_infos[stage], stage_bits[stage]);
        }
        DescriptorLayoutBuilder fragment{device};
        fragment.Add(stage_infos[NUM_STAGES - 1], VK_SHADER_STAGE_FRAGMENT_BIT);
        descriptor_set_layout = pre.CreateDescriptorSetLayout(false);
        // Push descriptors, as whole pipelines use them, for the fragment part's set: most of a
        // pipeline's descriptors (its textures) and the ones changing from draw to draw.
        // EDEN_FRAGMENT_PUSH_DESCRIPTORS=0: plain sets instead (the validation layers, 1.4.363,
        // crash on push descriptors with pipelines linked from libraries).
        static const bool push_off = [] {
            const char* const value = std::getenv("EDEN_FRAGMENT_PUSH_DESCRIPTORS");
            return value != nullptr && value[0] == '0';
        }();
        fragment_push =
            !push_off && fragment.CanUsePushDescriptor() && device.IsKhrPushDescriptorSupported();
        fragment_set_layout = fragment.CreateDescriptorSetLayout(fragment_push);
        empty_set_layout = device.GetLogical().CreateDescriptorSetLayout({
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .bindingCount = 0,
            .pBindings = nullptr,
        });
        const VkDescriptorSetLayout table_layout{
            uses_texture_table ? texture_cache.GetRuntime().gpu_table->SetLayout()
                               : VK_NULL_HANDLE};
        for (size_t stage = 0; stage + 1 < NUM_STAGES; ++stage) {
            pre_rasterization_uses_table |= UsesTextureTable(stage_infos[stage]);
        }
        fragment_uses_table = UsesTextureTable(stage_infos[NUM_STAGES - 1]);
        if (library_cache) {
            // Each library's layout holds its own part's set (empty without descriptors) and
            // null for the other part's; the pipeline's is their union, without null sets. The
            // texture table set's bindings are for all stages, so every layout has it (or the
            // empty one), whether its stages read it or not.
            const auto own = [this](const vk::DescriptorSetLayout& layout) {
                return layout ? *layout : *empty_set_layout;
            };
            const auto& table{texture_cache.GetRuntime().gpu_table};
            const VkDescriptorSetLayout any_table{table ? table->SetLayout() : *empty_set_layout};
            pipeline_layout = pre.CreatePartPipelineLayout(
                own(descriptor_set_layout), own(fragment_set_layout), VK_NULL_HANDLE, any_table,
                num_texture_array_limits, uses_surface_logical, true);
            pre_rasterization_library_layout = pre.CreatePartPipelineLayout(
                own(descriptor_set_layout), VK_NULL_HANDLE, VK_NULL_HANDLE, any_table,
                num_texture_array_limits, uses_surface_logical, true);
            fragment_library_layout = pre.CreatePartPipelineLayout(
                VK_NULL_HANDLE, own(fragment_set_layout), VK_NULL_HANDLE, any_table,
                num_texture_array_limits, uses_surface_logical, true);
        } else {
            pipeline_layout = pre.CreatePartPipelineLayout(
                *descriptor_set_layout, *fragment_set_layout, *empty_set_layout, table_layout,
                num_texture_array_limits, uses_surface_logical);
        }
        fragment_payload_offset = pre.PayloadBytes();
        pre_rasterization_layout_hash = pre.BindingsHash();
        fragment_layout_hash = fragment.BindingsHash();
        if (descriptor_set_layout) {
            descriptor_update_template =
                pre.CreateTemplate(*descriptor_set_layout, *pipeline_layout, false);
            descriptor_allocator = descriptor_pool.Allocator(
                device, scheduler, *descriptor_set_layout,
                std::span<const Shader::Info>(stage_infos.data(), NUM_STAGES - 1));
        }
        if (fragment_set_layout) {
            fragment_update_template = fragment.CreateTemplate(
                *fragment_set_layout, *pipeline_layout, fragment_push,
                Shader::Backend::FRAGMENT_PART_DESCRIPTOR_SET);
            if (!fragment_push) {
                fragment_allocator = descriptor_pool.Allocator(
                    device, scheduler, *fragment_set_layout, stage_infos[NUM_STAGES - 1]);
            }
        }
    }
    const VkDescriptorSetLayout set_layout{*descriptor_set_layout};
    if (part_descriptor_sets) {
        // Made above.
    } else if (uses_texture_table) {
        const GpuTextureTable& table{*texture_cache.GetRuntime().gpu_table};
        pipeline_layout = builder.CreatePipelineLayout(set_layout, num_texture_array_limits,
                                                       table.SetLayout(), table.EmptySetLayout(),
                                                       uses_surface_logical);
    } else {
        pipeline_layout = builder.CreatePipelineLayout(set_layout, num_texture_array_limits,
                                                       VK_NULL_HANDLE, VK_NULL_HANDLE,
                                                       uses_surface_logical);
    }
    if (!uses_descriptor_buffer && !part_descriptor_sets) {
        descriptor_update_template =
            builder.CreateTemplate(set_layout, *pipeline_layout, uses_push_descriptor);
        if (!uses_push_descriptor) {
            descriptor_allocator =
                descriptor_pool.Allocator(device, scheduler, set_layout, stage_infos);
        }
    }

    auto func{[this, shader_notify, &render_pass_cache, pipeline_statistics] {
        const VkRenderPass render_pass{render_pass_cache.Get(MakeRenderPassKey(key.state, device))};
        Validate();
        try {
            MakePipeline(render_pass);
        } catch (const vk::Exception& exception) {
            LOG_CRITICAL(Render_Vulkan, "Graphics pipeline build failed: {}", exception.what());
            std::scoped_lock lock{build_mutex};
            is_built = true;
            build_condvar.notify_one();
            if (shader_notify) {
                shader_notify->MarkShaderComplete();
            }
            return;
        }
        if (pipeline_statistics && libraries[0] == VK_NULL_HANDLE) {
            pipeline_statistics->Collect(device, *pipeline);
        }

        std::scoped_lock lock{build_mutex};
        is_built = true;
        build_condvar.notify_one();
        if (shader_notify) {
            shader_notify->MarkShaderComplete();
        }
    }};
    if (worker_thread) {
        worker_thread->QueueWork(std::move(func));
    } else {
        func();
    }
    configure_func = ConfigureFunc(spv_modules, stage_infos);
}

void GraphicsPipeline::AddTransition(GraphicsPipeline* transition) {
    transition_keys.push_back(transition->key);
    transitions.push_back(transition);
}

namespace {
/// EDEN_BINDLESS_COST: CPU time of the per-draw texture binding work a bindless design (one
/// persistent descriptor array mirroring the guest texture table) would remove, logged once a
/// second. Nanosecond sums: a draw takes tens of microseconds.
bool BindlessCostDiag() {
    static const bool enabled = std::getenv("EDEN_BINDLESS_COST") != nullptr;
    return enabled;
}
/// Worker thread: descriptor set updates and binds recorded for draws.
std::atomic<u64> bindless_cost_update_ns{0};

class CostTimer {
public:
    explicit CostTimer(u64* sum_) : sum{BindlessCostDiag() ? sum_ : nullptr} {
        if (sum) {
            start = std::chrono::steady_clock::now();
        }
    }
    ~CostTimer() {
        Stop();
    }
    void Stop() {
        if (sum) {
            *sum += static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         std::chrono::steady_clock::now() - start)
                                         .count());
            sum = nullptr;
        }
    }

private:
    u64* sum;
    std::chrono::steady_clock::time_point start;
};

struct BindlessCost {
    u64 draws;
    u64 total_ns;    ///< whole draw setup (ConfigureImpl)
    u64 resolve_ns;  ///< reading handles, texture/sampler table lookups, image views
    u64 push_ns;     ///< writing image and sampler descriptors into the update queue
    u64 feedback_ns; ///< render-target feedback loop check over the draw's views
    u64 elements;    ///< texture and image descriptors per draw
    u64 filler;      ///< ...of those, texture array elements past the bound constant buffer
    u64 descbuf_ns;  ///< descriptor buffer path: comparing with the last payload and writing
    u64 descbuf_draws, descbuf_reused, push_draws, set_draws;
    u64 limited_draws; ///< set updates writing texture arrays only up to the draw's limits
    u64 table_elements; ///< texture array elements read through the GPU texture table
    u64 table_feedback; ///< draws whose table arrays read the bound depth image
    u64 table_snapshots; ///< ...and got a snapshot of it in the slot map
};
thread_local BindlessCost bindless_cost{};
} // Anonymous namespace

namespace {
bool FeedbackClassifyDiag();
} // Anonymous namespace

template <typename Spec>
bool GraphicsPipeline::ConfigureImpl(bool is_indexed) {
    CostTimer total_timer{&bindless_cost.total_ns};
    ++bindless_cost.draws;
    auto& table_diag{texture_cache.table_diag};
    using DiagClock = std::chrono::steady_clock;
    const auto diag_ns{[](DiagClock::time_point since) {
        return static_cast<u64>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(DiagClock::now() - since).count());
    }};
    if (table_diag.enabled) {
        thread_local u32 diag_draw{};
        table_diag.timing = (++diag_draw & 31) == 0;
        table_diag.timed_draws += table_diag.timing;
        table_diag.draw_saw_change = false;
    }
    boost::container::small_vector<VideoCommon::ImageViewInOut, 64> views;
    // Surface model: the push constants hold the sizes of 16 bindings read as part of a larger
    // image per draw (all stages, textures and storage images); later ones get exact images.
    u32 logical_budget{Shader::Backend::SPIRV::MAX_SURFACE_LOGICAL_TEXTURES};
    const auto take_logical{[&logical_budget](bool eligible) {
        if (!eligible || logical_budget == 0) {
            return false;
        }
        --logical_budget;
        return true;
    }};
    boost::container::small_vector<VideoCommon::SamplerId, 64> samplers;
    views.reserve(num_image_elements);
    samplers.reserve(num_textures);

    // EDEN_FRAME_DIAG: how often a draw could reuse its pipeline's previous texture bindings.
    static const bool reuse_diag_enabled = std::getenv("EDEN_REUSE_DIAG") != nullptr;
    const bool reuse_diag{reuse_diag_enabled && VideoCore::FrameDiag::Enabled()};
    const u64 entry_changes_before{reuse_diag ? texture_cache.DescriptorEntryChanges() : 0};
    u64 handles_hash{0xcbf29ce484222325ULL};
    // Texture array elements: past the bound constant buffer (copies), repeats of the previous
    // element's handle, and the rest (resolved), with the handles of the rest.
    u64 elements_filler{};
    u64 elements_repeat{};
    small_vector<u64, 256> resolved_handles;
    // Texture arrays keyed like Ryujinx's array cache: the constant buffer range holding the
    // handles (address and size), with a hash of the handle bytes and the elements resolved.
    struct ArrayUse {
        GPUVAddr address;
        u64 size;
        u64 bytes_hash;
        u32 elements;
    };
    small_vector<ArrayUse, 8> array_uses;
    u64 unkeyed_arrays{};
    const auto hash_handle{[&](std::pair<u32, u32> handle) {
        handles_hash = (handles_hash ^ ((u64{handle.first} << 32) | handle.second)) *
                       0x100000001b3ULL;
    }};

    {
        CostTimer sync_timer{&bindless_cost.resolve_ns};
        texture_cache.SynchronizeDescriptors(false);
    }

    buffer_cache.SetUniformBuffersState(enabled_uniform_buffer_masks, &uniform_buffer_sizes);
    if (uses_texture_table) {
        auto& runtime{texture_cache.GetRuntime()};
        if (!table_kinds_registered) {
            // Kinds new to the table are written into every live slot before any draw reads
            // them.
            for (const u32 kind : table_kinds) {
                runtime.TableAddKind(kind, [this](VideoCommon::ImageViewId id) -> ImageView& {
                    return texture_cache.GetImageView(id);
                });
            }
            table_kinds_registered = true;
        }
        texture_cache.TableBeginDraw();
    }
    thread_local TableElementRuns table_runs;
    table_runs.Clear();

    const auto& regs{maxwell3d->regs};
    const bool via_header_index{regs.sampler_binding == Maxwell::SamplerBinding::ViaHeaderBinding};
    // Per limited texture array: its last element with a handle the draw can read.
    std::array<u32, MAX_TEXTURE_ARRAY_LIMITS> array_limits{};
    u32 array_limit_slot{};
    const auto config_stage{[&](size_t stage) LAMBDA_FORCEINLINE {
        const Shader::Info& info{stage_infos[stage]};
        buffer_cache.UnbindGraphicsStorageBuffers(stage);
        if constexpr (Spec::has_storage_buffers) {
            size_t ssbo_index{};
            for (const auto& desc : info.storage_buffers_descriptors) {
                ASSERT(desc.count == 1);
                buffer_cache.BindGraphicsStorageBuffer(stage, ssbo_index, desc.cbuf_index,
                                                       desc.cbuf_offset, desc.is_written);
                ++ssbo_index;
            }
        }
        const auto& cbufs{maxwell3d->state.shader_stages[stage].const_buffers};
        const auto read_handle{[&](const auto& desc, u32 index) {
            if (desc.cbuf_index == Shader::ATTRIBUTE_HANDLE_CBUF_INDEX) {
                return TexturePair(attribute_handle, via_header_index);
            }
            ASSERT(cbufs[desc.cbuf_index].enabled);
            const u32 index_offset{index * desc.stride};
            u32 offset{desc.cbuf_offset + index_offset};
            if constexpr (std::is_same_v<decltype(desc), const Shader::TextureDescriptor&>) {
                if (desc.has_index_cbuf) {
                    ASSERT(cbufs[desc.index_cbuf_index].enabled);
                    offset += gpu_memory->Read<u32>(cbufs[desc.index_cbuf_index].address +
                                                    desc.index_cbuf_offset)
                              << desc.index_shift;
                }
            }
            const GPUVAddr addr{cbufs[desc.cbuf_index].address + offset};
            if constexpr (std::is_same_v<decltype(desc), const Shader::TextureDescriptor&> ||
                          std::is_same_v<decltype(desc), const Shader::TextureBufferDescriptor&>) {
                if (desc.has_secondary) {
                    ASSERT(cbufs[desc.secondary_cbuf_index].enabled);
                    const u32 second_offset{desc.secondary_cbuf_offset};
                    const GPUVAddr separate_addr{cbufs[desc.secondary_cbuf_index].address +
                                                 second_offset};
                    const u32 lhs_raw{(gpu_memory->Read<u32>(addr) << desc.shift_left) & desc.mask};
                    const u32 rhs_raw{(gpu_memory->Read<u32>(separate_addr)
                                       << desc.secondary_shift_left) &
                                      desc.secondary_mask};
                    const u32 raw{lhs_raw | rhs_raw};
                    return TexturePair(raw, via_header_index);
                }
            }
            u32 raw{gpu_memory->Read<u32>(addr)};
            if constexpr (std::is_same_v<decltype(desc), const Shader::TextureDescriptor&> ||
                          std::is_same_v<decltype(desc), const Shader::TextureBufferDescriptor&>) {
                raw &= desc.mask;
            }
            return TexturePair(raw, via_header_index);
        }};
        const auto add_image{[&](const auto& desc, bool blacklist, bool storage = false,
                                 bool logical = false) LAMBDA_FORCEINLINE {
            for (u32 index = 0; index < desc.count; ++index) {
                const auto handle{read_handle(desc, index)};
                hash_handle(handle);
                views.push_back({
                    .index = handle.first,
                    .blacklist = blacklist,
                    .storage = storage,
                    .id = {},
                    .logical_ok = logical,
                    // Diagnostics: 0x80 image or buffer binding, 0x40 storage, 0x10 array,
                    // low bits the texture type.
                    .logical_reason = static_cast<u8>(
                        0x80 | (storage ? 0x40 : 0) | (desc.count != 1 ? 0x10 : 0) |
                        [&] {
                            if constexpr (requires { desc.type; }) {
                                return static_cast<u32>(desc.type) & 0xf;
                            }
                            return 0xfU;
                        }()),
                });
            }
        }};
        if constexpr (Spec::has_texture_buffers) {
            for (const auto& desc : info.texture_buffer_descriptors) {
                add_image(desc, false);
            }
        }
        if constexpr (Spec::has_image_buffers) {
            for (const auto& desc : info.image_buffer_descriptors) {
                add_image(desc, false);
            }
        }
        // Elements of a texture array whose handle lies past the end of the bound constant
        // buffer read handle 0 on hardware (out of range constant buffer reads return zero).
        // Only the first of them is resolved; the rest copy it, so a large array costs only
        // as much as the part of it that can hold handles.
        // Returns how many elements lie inside the constant buffer and where the first one is;
        // the base is only set when the handles can be read as one block.
        struct ResolvedRange {
            u32 count;
            std::optional<u32> base;
        };
        const auto resolved_count{[&](const auto& desc) -> ResolvedRange {
            if (desc.count <= 1 || desc.cbuf_index == Shader::ATTRIBUTE_HANDLE_CBUF_INDEX ||
                desc.has_secondary || !cbufs[desc.cbuf_index].enabled) {
                return {desc.count, std::nullopt};
            }
            u32 base{desc.cbuf_offset};
            if (desc.has_index_cbuf) {
                base += gpu_memory->Read<u32>(cbufs[desc.index_cbuf_index].address +
                                              desc.index_cbuf_offset)
                        << desc.index_shift;
            }
            const u32 size{cbufs[desc.cbuf_index].size};
            constexpr u32 handle_size{sizeof(u32)};
            if (size < base || size - base < handle_size) {
                return {0, base};
            }
            return {(std::min)(desc.count, ((size - base - handle_size) / desc.stride) + 1),
                    base};
        }};
        // Handles of one array, read from guest memory as a single block.
        thread_local std::vector<u8> handle_bytes;
        CostTimer texture_timer{&bindless_cost.resolve_ns};
        const auto config_start{table_diag.timing ? DiagClock::now() : DiagClock::time_point{}};
        for (const auto& desc : info.texture_descriptors) {
            if (desc.count > 1 && DescDiagEnabled() &&
                desc.cbuf_index != Shader::ATTRIBUTE_HANDLE_CBUF_INDEX) {
                const auto& cbuf = cbufs[desc.cbuf_index];
                const u32 fit = cbuf.size > desc.cbuf_offset
                                    ? ((cbuf.size - desc.cbuf_offset) / desc.stride)
                                    : 0;
                const std::string diag_key = std::format("{}|{}|{}|{}|{}|{}|{}", stage, desc.cbuf_index,
                                                    desc.cbuf_offset, desc.count, desc.stride,
                                                    cbuf.size, desc.has_index_cbuf);
                if (const u64 seen = DescDiagCount(diag_key)) {
                    u32 nonzero = 0;
                    u32 last_nonzero = 0;
                    const u32 scan = (std::min)(fit, desc.count);
                    for (u32 i = 0; i < scan; ++i) {
                        const u32 raw = gpu_memory->Read<u32>(
                            cbuf.address + desc.cbuf_offset + (i * desc.stride));
                        if ((raw & desc.mask) != 0) {
                            ++nonzero;
                            last_nonzero = i + 1;
                        }
                    }
                    LOG_INFO(Render_Vulkan,
                             "DescDiag (x{}): stage {} cbuf {} offset {:#x} array {} stride {} | "
                             "cbuf size {:#x} fits {} | nonzero handles {} (last at {}){}",
                             seen, stage, desc.cbuf_index, desc.cbuf_offset, desc.count,
                             desc.stride, cbuf.size, fit, nonzero, last_nonzero,
                             desc.has_index_cbuf ? " | index from cbuf" : "");
                }
            }
            if (desc.gpu_table) {
                // The shader reads the handles itself; the draw only gets the entries they
                // select ready (TextureCache::TableTouch) and pushes how many elements have a
                // handle in the constant buffer (MarkTextureTableArrays gave the array a slot).
                const bool enabled{cbufs[desc.cbuf_index].enabled};
                const auto [count, base]{resolved_count(desc)};
                const u32 resolved{enabled ? count : 0U};
                ASSERT(array_limit_slot < num_texture_array_limits);
                array_limits[array_limit_slot++] =
                    resolved |
                    (via_header_index ? Shader::Backend::SPIRV::TEXTURE_TABLE_VIA_HEADER_INDEX : 0U);
                const u32 stride{desc.stride};
                handle_bytes.resize(resolved > 0 ? size_t{resolved - 1} * stride + sizeof(u32)
                                                 : 0);
                if (resolved > 0) {
                    gpu_memory->ReadBlockUnsafe(cbufs[desc.cbuf_index].address + *base,
                                                handle_bytes.data(), handle_bytes.size());
                }
                // With read feedback, the texture header index of each run of elements, for
                // reporting the reads (PushImageDescriptors).
                const bool record_runs{info.uses_read_feedback};
                bindless_cost.table_elements += desc.count;
                u32 previous_raw{};
                for (u32 index = 0; index < resolved; ++index) {
                    u32 raw;
                    std::memcpy(&raw, handle_bytes.data() + size_t{index} * stride, sizeof(raw));
                    raw &= desc.mask;
                    if (index > 0 && raw == previous_raw) {
                        if (record_runs) {
                            ++table_runs.runs.back().end;
                        }
                        continue;
                    }
                    previous_raw = raw;
                    const auto handle{TexturePair(raw, via_header_index)};
                    texture_cache.TableTouch(handle.first, handle.second, !record_runs);
                    if (record_runs) {
                        table_runs.runs.push_back({index, index + 1, handle.first});
                    }
                }
                if (resolved < desc.count) {
                    // Elements past the end of the constant buffer read handle 0.
                    const auto handle{TexturePair(0, via_header_index)};
                    texture_cache.TableTouch(handle.first, handle.second, !record_runs);
                    if (record_runs) {
                        table_runs.runs.push_back({resolved, desc.count, handle.first});
                    }
                }
                if (record_runs) {
                    table_runs.ends.push_back(table_runs.runs.size());
                }
                continue;
            }
            const auto [resolved, base]{resolved_count(desc)};
            if (desc.count > 1 && !info.uses_render_area &&
                array_limit_slot < num_texture_array_limits) {
                // Elements after `resolved` read handle 0 as it does (see resolved_count).
                array_limits[array_limit_slot++] = (std::min)(resolved, desc.count - 1);
            }
            const u32 stride{desc.stride};
            const bool block_read{base.has_value() && resolved > 1};
            if (block_read) {
                handle_bytes.resize(size_t{resolved - 1} * stride + sizeof(u32));
                gpu_memory->ReadBlockUnsafe(cbufs[desc.cbuf_index].address + *base,
                                            handle_bytes.data(), handle_bytes.size());
                if (reuse_diag) {
                    array_uses.push_back({
                        .address = cbufs[desc.cbuf_index].address + *base,
                        .size = handle_bytes.size(),
                        .bytes_hash = Common::CityHash64(
                            reinterpret_cast<const char*>(handle_bytes.data()),
                            handle_bytes.size()),
                        .elements = resolved,
                    });
                }
            } else if (reuse_diag && desc.count > 1) {
                ++unkeyed_arrays;
            }
            std::pair<u32, u32> previous_handle{};
            for (u32 index = 0; index < desc.count; ++index) {
                if (index > resolved) {
                    elements_filler += reuse_diag;
                    ++bindless_cost.filler;
                    views.push_back({.index = 0, .blacklist = false, .copy_previous = true});
                    samplers.push_back(samplers.back());
                    continue;
                }
                std::pair<u32, u32> handle;
                if (index == resolved) {
                    handle = TexturePair(0, via_header_index);
                } else if (block_read) {
                    u32 raw;
                    std::memcpy(&raw, handle_bytes.data() + size_t{index} * stride, sizeof(raw));
                    handle = TexturePair(raw & desc.mask, via_header_index);
                } else {
                    handle = read_handle(desc, index);
                }
                hash_handle(handle);
                // The same handle resolves to the same view and sampler within a draw.
                if (index > 0 && handle == previous_handle) {
                    elements_repeat += reuse_diag;
                    views.push_back({.index = 0, .blacklist = false, .copy_previous = true});
                    samplers.push_back(samplers.back());
                    continue;
                }
                previous_handle = handle;
                if (reuse_diag) {
                    resolved_handles.push_back((u64{handle.first} << 32) | handle.second);
                }
                const auto sampler_start{table_diag.timing ? DiagClock::now()
                                                           : DiagClock::time_point{}};
                VideoCommon::SamplerId sampler{texture_cache.GetSamplerId(handle.second, false)};
                if (table_diag.timing) {
                    ++table_diag.timed_samplers;
                    table_diag.sampler_ns += diag_ns(sampler_start);
                }
                views.push_back({.index = handle.first,
                                 .sampler_index = handle.second,
                                 // Clamp-to-edge samplers only: the shader clamps at the
                                 // logical edges (other addressing gets an exact image).
                                 .logical_ok = take_logical(
                                     stage_surface_logical[stage] &&
                                     Shader::Backend::SPIRV::IsSurfaceLogicalTexture(desc) &&
                                     sampler != VideoCommon::NULL_SAMPLER_ID &&
                                     texture_cache.GetSampler(sampler).ClampsToEdge()),
                                 .logical_reason = static_cast<u8>(
                                     (desc.count != 1 ? 1 : 0) |
                                     (!Shader::Backend::SPIRV::IsSurfaceLogicalType(desc.type) ? 2 : 0) |
                                     (desc.is_multisample ? 4 : 0) |
                                     (!stage_surface_logical[stage] ? 8 : 0))});

                samplers.push_back(sampler);
            }
        }
        if constexpr (Spec::has_images) {
            for (const auto& desc : info.image_descriptors) {
                // A single 2D storage image can be part of a larger image (surface model): the
                // shader makes coordinates past its size out of bounds of the image.
                add_image(desc, desc.is_written, true,
                          take_logical(stage_surface_logical[stage] &&
                                       Shader::Backend::SPIRV::IsSurfaceLogicalImage(desc)));
            }
        }
        if (table_diag.timing) {
            table_diag.config_ns += diag_ns(config_start);
        }
        texture_timer.Stop();

        return true;
    }};
    if constexpr (Spec::enabled_stages[0]) {
        config_stage(0);
    }
    if constexpr (Spec::enabled_stages[1]) {
        config_stage(1);
    }
    if constexpr (Spec::enabled_stages[2]) {
        config_stage(2);
    }
    if constexpr (Spec::enabled_stages[3]) {
        config_stage(3);
    }
    if constexpr (Spec::enabled_stages[4]) {
        config_stage(4);
    }
    ASSERT(views.size() == num_image_elements);
    ASSERT(samplers.size() == num_textures);
    {
        CostTimer fill_timer{&bindless_cost.resolve_ns};
        const auto fill_start{table_diag.timing ? DiagClock::now() : DiagClock::time_point{}};
        texture_cache.FillImageViews(std::span(views.data(), views.size()), false,
                                     Spec::has_images);
        if (uses_texture_table) {
            (void)texture_cache.TableResolveTouched();
        }
        if (table_diag.timing) {
            table_diag.fill_ns += diag_ns(fill_start);
        }
        table_diag.draws_with_content_change += table_diag.draw_saw_change;
    }
    bindless_cost.elements += views.size();
    if (reuse_diag) {
        struct ReuseDiag {
            u64 draws;
            u64 same_pipeline;  ///< same pipeline as the previous draw
            u64 same_handles;   ///< same handles as this pipeline's previous draw
            u64 entries_kept;   ///< ...and no entry it read changed value
            u64 nothing_changed; ///< ...and no entry anywhere changed since that draw
            u64 elements;
            u64 filler;   ///< texture elements past the bound constant buffer
            u64 repeat;   ///< ...repeating the previous element's handle
            u64 resolved; ///< ...the rest
            u64 distinct; ///< ...of those, distinct handles within the draw
        };
        thread_local ReuseDiag diag{};
        thread_local const GraphicsPipeline* last_pipeline{};
        thread_local auto last_log{std::chrono::steady_clock::now()};
        const u64 entry_changes{texture_cache.DescriptorEntryChanges()};
        const bool same_handles{handles_hash == reuse_diag_handles};
        ++diag.draws;
        diag.same_pipeline += last_pipeline == this;
        diag.same_handles += same_handles;
        diag.entries_kept += same_handles && entry_changes == entry_changes_before;
        diag.nothing_changed += same_handles && entry_changes == reuse_diag_entry_changes;
        diag.elements += views.size();
        diag.filler += elements_filler;
        diag.repeat += elements_repeat;
        diag.resolved += resolved_handles.size();
        std::ranges::sort(resolved_handles);
        diag.distinct += static_cast<u64>(std::ranges::distance(
            resolved_handles.begin(), std::ranges::unique(resolved_handles).begin()));
        last_pipeline = this;

        // Arrays: was this constant buffer range used by an earlier draw (any pipeline), with
        // the same handle bytes, and with no texture or sampler table entry changed since?
        struct ArrayDiag {
            u64 arrays, elements;
            u64 range_seen, range_seen_elements;
            u64 same_bytes, same_bytes_elements;
            u64 unchanged, unchanged_elements;
            u64 draws_with_arrays, draws_all_unchanged;
            u64 unkeyed;
            // Keyed by the handle bytes instead (any earlier array with identical handles).
            u64 content_seen, content_seen_elements;
            u64 content_unchanged, content_unchanged_elements;
            u64 draws_all_content_seen, draws_all_content_unchanged;
        };
        struct LastUse {
            u64 bytes_hash;
            u64 entry_changes;
        };
        thread_local ArrayDiag arrays{};
        thread_local std::unordered_map<u64, LastUse> last_uses;
        thread_local std::unordered_map<u64, u64> content_last_entry_changes;
        bool all_unchanged{true};
        bool all_content_seen{true};
        bool all_content_unchanged{true};
        for (const ArrayUse& use : array_uses) {
            const u64 range_key{use.address ^ (use.size << 48)};
            ++arrays.arrays;
            arrays.elements += use.elements;
            const auto [it, inserted] = last_uses.try_emplace(range_key, LastUse{});
            bool unchanged{false};
            if (!inserted) {
                ++arrays.range_seen;
                arrays.range_seen_elements += use.elements;
                if (it->second.bytes_hash == use.bytes_hash) {
                    ++arrays.same_bytes;
                    arrays.same_bytes_elements += use.elements;
                    if (it->second.entry_changes == entry_changes) {
                        unchanged = true;
                        ++arrays.unchanged;
                        arrays.unchanged_elements += use.elements;
                    }
                }
            }
            all_unchanged &= unchanged;
            it->second = {use.bytes_hash, entry_changes};

            const u64 content_key{use.bytes_hash ^ (use.size * 0x9E3779B97F4A7C15ULL)};
            const auto [content, content_new] =
                content_last_entry_changes.try_emplace(content_key, entry_changes);
            if (!content_new) {
                ++arrays.content_seen;
                arrays.content_seen_elements += use.elements;
                if (content->second == entry_changes) {
                    ++arrays.content_unchanged;
                    arrays.content_unchanged_elements += use.elements;
                } else {
                    all_content_unchanged = false;
                }
                content->second = entry_changes;
            } else {
                all_content_seen = false;
                all_content_unchanged = false;
            }
        }
        arrays.draws_all_content_seen += !array_uses.empty() && all_content_seen;
        arrays.draws_all_content_unchanged += !array_uses.empty() && all_content_unchanged;
        if (content_last_entry_changes.size() > 65536) {
            content_last_entry_changes.clear();
        }
        arrays.draws_with_arrays += !array_uses.empty();
        arrays.draws_all_unchanged += !array_uses.empty() && all_unchanged;
        arrays.unkeyed += unkeyed_arrays;
        if (last_uses.size() > 65536) {
            last_uses.clear(); // Fresh addresses every draw would grow it without bound.
        }
        reuse_diag_handles = handles_hash;
        reuse_diag_entry_changes = entry_changes;
        const auto now{std::chrono::steady_clock::now()};
        if (now - last_log >= std::chrono::seconds{1}) {
            const auto pct{[&](u64 n) { return diag.draws ? 100.0 * n / diag.draws : 0.0; }};
            const auto per_draw{[&](u64 n) { return diag.draws ? double(n) / diag.draws : 0.0; }};
            LOG_INFO(Render_Vulkan,
                     "ReuseDiag (% of draws): {} draws, {:.1f} texture elements each | same "
                     "pipeline as the previous draw {:.1f}% | same handles as the pipeline's "
                     "previous draw {:.1f}% | ...and no entry it read changed {:.1f}% | ...and "
                     "no table entry changed anywhere since {:.1f}% | texture elements per draw: "
                     "{:.1f} past the constant buffer, {:.1f} repeating the previous, {:.1f} "
                     "resolved ({:.1f} distinct)",
                     diag.draws, diag.draws ? double(diag.elements) / diag.draws : 0.0,
                     pct(diag.same_pipeline), pct(diag.same_handles), pct(diag.entries_kept),
                     pct(diag.nothing_changed), per_draw(diag.filler), per_draw(diag.repeat),
                     per_draw(diag.resolved), per_draw(diag.distinct));
            const auto apct{[&](u64 n, u64 d) {
                return d ? 100.0 * static_cast<double>(n) / static_cast<double>(d) : 0.0;
            }};
            LOG_INFO(Render_Vulkan,
                     "ArrayReuseDiag (% of arrays / of their resolved elements): {} arrays, "
                     "{:.1f} elements each | range used before {:.1f}% / {:.1f}% | ...same "
                     "handle bytes {:.1f}% / {:.1f}% | ...and no table entry changed since "
                     "{:.1f}% / {:.1f}% | draws with arrays {}, all arrays unchanged {:.1f}% | "
                     "arrays not keyable {} | ranges tracked {}",
                     arrays.arrays, arrays.arrays ? static_cast<double>(arrays.elements) /
                                         static_cast<double>(arrays.arrays)
                                   : 0.0,
                     apct(arrays.range_seen, arrays.arrays),
                     apct(arrays.range_seen_elements, arrays.elements),
                     apct(arrays.same_bytes, arrays.arrays),
                     apct(arrays.same_bytes_elements, arrays.elements),
                     apct(arrays.unchanged, arrays.arrays),
                     apct(arrays.unchanged_elements, arrays.elements), arrays.draws_with_arrays,
                     apct(arrays.draws_all_unchanged, arrays.draws_with_arrays), arrays.unkeyed,
                     last_uses.size());
            LOG_INFO(Render_Vulkan,
                     "ArrayContentDiag (% of arrays / of their resolved elements): same handle "
                     "bytes as any earlier array {:.1f}% / {:.1f}% | ...and no table entry changed "
                     "since {:.1f}% / {:.1f}% | draws whose arrays were all seen before {:.1f}%, "
                     "...all with no table change {:.1f}% | distinct contents tracked {}",
                     apct(arrays.content_seen, arrays.arrays),
                     apct(arrays.content_seen_elements, arrays.elements),
                     apct(arrays.content_unchanged, arrays.arrays),
                     apct(arrays.content_unchanged_elements, arrays.elements),
                     apct(arrays.draws_all_content_seen, arrays.draws_with_arrays),
                     apct(arrays.draws_all_content_unchanged, arrays.draws_with_arrays),
                     content_last_entry_changes.size());
            arrays = {};
            diag = {};
            last_log = now;
        }
    }

    VideoCommon::ImageViewInOut* texture_buffer_it{views.data()};
    const auto bind_stage_info{[&](size_t stage) LAMBDA_FORCEINLINE {
        size_t index{};
        const auto add_buffer{[&](const auto& desc) {
            constexpr bool is_image = std::is_same_v<decltype(desc), const ImageBufferDescriptor&>;
            for (u32 i = 0; i < desc.count; ++i) {
                bool is_written{false};
                if constexpr (is_image) {
                    is_written = desc.is_written;
                }
                ImageView& image_view{texture_cache.GetImageView(texture_buffer_it->id)};
                PixelFormat format{image_view.format};
                if constexpr (is_image) {
                    if (const auto explicit_format{PixelFormatFromImageFormat(desc.format)}) {
                        format = *explicit_format;
                    }
                }
                buffer_cache.BindGraphicsTextureBuffer(stage, index, image_view.GpuAddr(),
                                                       image_view.BufferSize(), format,
                                                       is_written, is_image);
                ++index;
                ++texture_buffer_it;
            }
        }};
        buffer_cache.UnbindGraphicsTextureBuffers(stage);

        const Shader::Info& info{stage_infos[stage]};
        if constexpr (Spec::has_texture_buffers) {
            for (const auto& desc : info.texture_buffer_descriptors) {
                add_buffer(desc);
            }
        }
        if constexpr (Spec::has_image_buffers) {
            for (const auto& desc : info.image_buffer_descriptors) {
                add_buffer(desc);
            }
        }
        texture_buffer_it += NumSetTextureDescriptors(info);
        if constexpr (Spec::has_images) {
            texture_buffer_it += Shader::NumDescriptors(info.image_descriptors);
        }
    }};
    if constexpr (Spec::enabled_stages[0]) {
        bind_stage_info(0);
    }
    if constexpr (Spec::enabled_stages[1]) {
        bind_stage_info(1);
    }
    if constexpr (Spec::enabled_stages[2]) {
        bind_stage_info(2);
    }
    if constexpr (Spec::enabled_stages[3]) {
        bind_stage_info(3);
    }
    if constexpr (Spec::enabled_stages[4]) {
        bind_stage_info(4);
    }

    if (regs.transform_feedback_enabled != 0) {
        scheduler.RequestOutsideRenderPassOperationContext();
    }

    buffer_cache.UpdateGraphicsBuffers(is_indexed);
    buffer_cache.BindHostGeometryBuffers(is_indexed);

    guest_descriptor_queue.Acquire(scheduler, num_descriptor_entries, uses_descriptor_buffer);

    RescalingPushConstant rescaling;
    RenderAreaPushConstant render_area;
    const bool writes_depth = regs.depth_test_enable != 0 && regs.depth_write_enabled != 0;
    const bool writes_stencil = regs.stencil_enable != 0;
    AttachmentSamples attachment_samples;
    AttachmentSamples* const fragment_attachment_samples =
        (writes_depth || writes_stencil) && Settings::values.barrier_feedback_loops.GetValue()
            ? &attachment_samples
            : nullptr;
    // Descriptors of images rendered in the feedback loop layout name it (ApplyFeedbackLayouts).
    ColorSamples color_samples;
    ColorSamples* const color_samples_out =
        device.IsAttachmentFeedbackLoopSupported() ? &color_samples : nullptr;
    const VideoCommon::SamplerId* samplers_it{samplers.data()};
    const VideoCommon::ImageViewInOut* views_it{views.data()};
    bool reports_reads{}; ///< some stage has texture reads to report (read feedback)
    ASSERT(array_limit_slot == num_texture_array_limits);
    const VkDescriptorUpdateTemplate limited_template{
        writes_limited_arrays ? LimitedTemplate(array_limits) : VK_NULL_HANDLE};
    bindless_cost.limited_draws += limited_template != VK_NULL_HANDLE;
    TextureArrayLimits texture_array_limits{
        .last_written = limited_template ? array_limits.data() : nullptr,
        .count = num_texture_array_limits,
    };
    const auto prepare_stage{[&](size_t stage) LAMBDA_FORCEINLINE {
        buffer_cache.BindHostStageBuffers(stage);
        CostTimer push_timer{&bindless_cost.push_ns};
        PushImageDescriptors(texture_cache, guest_descriptor_queue, stage_infos[stage], rescaling,
                             samplers_it, views_it,
                             stage == 4 ? fragment_attachment_samples : nullptr, &reports_reads,
                             &texture_array_limits, &table_runs, color_samples_out);
        push_timer.Stop();
        const auto& info{stage_infos[stage]};
        if (info.uses_render_area) {
            render_area.uses_render_area = true;
            render_area.words = {static_cast<float>(regs.surface_clip.width),
                                 static_cast<float>(regs.surface_clip.height)};
        }
    }};
    if constexpr (Spec::enabled_stages[0]) {
        prepare_stage(0);
    }
    if constexpr (Spec::enabled_stages[1]) {
        prepare_stage(1);
    }
    if constexpr (Spec::enabled_stages[2]) {
        prepare_stage(2);
    }
    if constexpr (Spec::enabled_stages[3]) {
        prepare_stage(3);
    }
    if constexpr (Spec::enabled_stages[4]) {
        prepare_stage(4);
    }
    // No barrier for this draw's buffer uploads: each already has one (an upload reordered into
    // the upload command buffer is behind its final transfer barrier, one recorded in order
    // records its own after the copy, BufferCacheRuntime::CopyBuffer), and this one would end
    // the render pass, which drains the GPU.
    buffer_cache.any_buffer_uploaded = false;
    texture_cache.UpdateRenderTargets(false);
    {
        CostTimer feedback_timer{&bindless_cost.feedback_ns};
        texture_cache.CheckFeedbackLoop(
            std::span<const VideoCommon::ImageViewInOut>{views.data(), views.size()});
        if (uses_texture_table && Settings::values.barrier_feedback_loops.GetValue()) {
            TableDepthFeedback(writes_depth, writes_stencil);
        }
        texture_cache.NoteDrawDepthStencilWrite(writes_depth || writes_stencil);
    }
    if (FeedbackClassifyDiag()) {
        ClassifyFeedbackReads();
    }
    FeedbackTargets feedback{};
    if (color_samples_out) {
        feedback = MakeFeedbackTargets(texture_cache, *texture_cache.GetFramebuffer());
        if (feedback.count != 0) {
            ApplyFeedbackLayouts(feedback, color_samples);
        }
    }
    if (BindlessCostDiag()) {
        thread_local auto last_log{std::chrono::steady_clock::now()};
        const auto now{std::chrono::steady_clock::now()};
        if (now - last_log >= std::chrono::seconds{1}) {
            const double wall_ms{std::chrono::duration<double, std::milli>(now - last_log).count()};
            const auto ms{[](u64 ns) { return static_cast<double>(ns) / 1e6; }};
            const BindlessCost& c{bindless_cost};
            const u64 update_ns{bindless_cost_update_ns.exchange(0, std::memory_order_relaxed)};
            LOG_INFO(Render_Vulkan,
                     "BindlessCost over {:.0f} ms: {} draws, {:.1f} texture descriptors each | "
                     "GPU thread: draw setup {:.1f} ms, of which texture binding {:.1f} ms "
                     "(resolve {:.1f}, descriptor writes {:.1f}, feedback-loop check {:.1f}) | "
                     "worker: descriptor set update+bind {:.1f} ms | {} filler elements each | "
                     "draws by path: descriptor buffer {} ({} reused, {:.1f} ms writing), "
                     "push {}, sets {} ({} writing arrays up to their limits) | GPU texture "
                     "table: {} elements, {} draws reading the depth attachment ({} with a "
                     "snapshot)",
                     wall_ms, c.draws,
                     c.draws ? static_cast<double>(c.elements) / static_cast<double>(c.draws)
                             : 0.0,
                     ms(c.total_ns), ms(c.resolve_ns + c.push_ns + c.feedback_ns),
                     ms(c.resolve_ns), ms(c.push_ns), ms(c.feedback_ns), ms(update_ns),
                     c.draws ? static_cast<double>(c.filler) / static_cast<double>(c.draws) : 0.0,
                     c.descbuf_draws, c.descbuf_reused, ms(c.descbuf_ns), c.push_draws,
                     c.set_draws, c.limited_draws, c.table_elements, c.table_feedback,
                     c.table_snapshots);
            if (table_diag.enabled) {
                auto& t{table_diag};
                const auto count_bits{[](const std::vector<u64>& bits) {
                    u64 n{};
                    for (const u64 word : bits) {
                        n += static_cast<u64>(std::popcount(word));
                    }
                    return n;
                }};
                // Timed on one draw in 32: scaled to all draws, minus the timing's own clock
                // reads (`reads` per measured interval).
                static const double clock_ns{[] {
                    const auto start{DiagClock::now()};
                    for (int i = 0; i < 4096; ++i) {
                        static_cast<void>(DiagClock::now());
                    }
                    return std::chrono::duration<double, std::nano>(DiagClock::now() - start)
                               .count() /
                           4096.0;
                }()};
                const auto scaled{[&](u64 ns, double reads = 0.0) {
                    const double corrected{(std::max)(0.0, static_cast<double>(ns) - reads * clock_ns)};
                    return t.timed_draws ? corrected / 1e6 * static_cast<double>(c.draws) /
                                               static_cast<double>(t.timed_draws)
                                         : 0.0;
                }};
                const double timed_samplers{static_cast<double>(t.timed_samplers)};
                const double elements{static_cast<double>(t.timed_elements)};
                const auto [tic_size, tsc_size]{texture_cache.GraphicsTableSizes()};
                LOG_INFO(Render_Vulkan,
                         "TableDiag: texture loop {:.1f} ms (sampler lookups {:.1f}, rest = "
                         "handle reads) | FillImageViews {:.1f} ms: header reads {:.1f}, view "
                         "lookups {:.1f}, level marks {:.1f}, prepare {:.1f} | texture headers: "
                         "table {}, used {}, {} reads, {} content changes, {} re-reads after "
                         "invalidation, {} views changed | sampler headers: table {}, used {}, {} "
                         "reads, {} content changes | draws seeing a header change {} | table "
                         "invalidations {} ({} image deletions) | reads of images with CPU "
                         "writes {}, with aliases {}",
                         scaled(t.config_ns, 2.0 * timed_samplers), scaled(t.sampler_ns, timed_samplers),
                         scaled(t.fill_ns, 5.0 * elements), scaled(t.tic_read_ns, elements),
                         scaled(t.view_lookup_ns, elements), scaled(t.mark_ns, elements),
                         scaled(t.prepare_ns, elements), tic_size, count_bits(t.used_tic), t.tic_reads,
                         t.tic_content_changes, t.tic_generation_misses, t.view_changes,
                         tsc_size, count_bits(t.used_tsc), t.tsc_reads, t.tsc_content_changes,
                         t.draws_with_content_change, t.table_invalidations, t.images_deleted,
                         t.dirty_prepares, t.alias_syncs);
                const auto& w{t.aliased_writes};
                LOG_INFO(Render_Vulkan,
                         "TableDiag aliases: GPU writes to images with aliases {} (render target "
                         "{}, blit {}, buffer copy {}, DMA {}, shader store {}, other {}) to {} "
                         "images | alias syncs {} run, {} copying ({} copies) | clock read {:.1f} ns",
                         w[0] + w[1] + w[2] + w[3] + w[4] + w[5], w[1], w[2], w[3], w[4], w[5],
                         w[0], t.aliased_written.size(), t.alias_syncs_run,
                         t.alias_syncs_copying, t.alias_copies, clock_ns);
                {
                    const auto [variant_keys, variant_calls]{TakeSamplerVariantDiag()};
                    ArrayKindDiag& kinds{GetArrayKindDiag()};
                    std::scoped_lock kinds_lock{kinds.mutex};
                    LOG_INFO(Render_Vulkan,
                             "TableDiag gpu: frames {}, guest texture data cache invalidations "
                             "{} | images made CPU-dirty {} ({} distinct, {} KiB; read through "
                             "the tables before: {}, {} distinct, {} KiB), refreshed {} "
                             "({} KiB) | alias copies if synced at invalidations {}, at render "
                             "target changes {} | sampler variant keys {} ({} lookups) | texture "
                             "arrays built {}: {} kinds, {} with secondary handles, {} with an "
                             "index cbuf, {} attribute handles",
                             t.frames, t.data_cache_invalidations, t.cpu_dirty,
                             t.cpu_dirty_images.size(), t.cpu_dirty_bytes / 1024,
                             t.cpu_dirty_read, t.cpu_dirty_read_images.size(),
                             t.cpu_dirty_read_bytes / 1024, t.refreshes,
                             t.refresh_bytes / 1024, t.alias_flush_invalidation,
                             t.alias_flush_rt_change, variant_keys, variant_calls, kinds.arrays,
                             kinds.kinds.size(), kinds.secondary, kinds.index_cbuf,
                             kinds.attribute);
                }
                if (auto& runtime{texture_cache.GetRuntime()}; runtime.gpu_table) {
                    auto& table{*runtime.gpu_table};
                    LOG_INFO(Render_Vulkan,
                             "TableDiag gpu table: slots in use {}, descriptors written {}, "
                             "slot failures {} | verified elements {}, mismatches {} (unwritten "
                             "{}), new kind/class writes {}, no slot {} | sampler classes {}, "
                             "image kinds {}",
                             table.slots_in_use, std::exchange(table.slot_writes, 0),
                             std::exchange(table.slot_failures, 0),
                             std::exchange(runtime.table_checks, 0),
                             std::exchange(runtime.table_mismatches, 0),
                             std::exchange(runtime.table_unwritten, 0),
                             std::exchange(runtime.table_backfill_writes, 0),
                             std::exchange(runtime.table_no_slot, 0),
                             runtime.table_sampler_classes.size(), table.UsedKinds().size());
                }
                const auto headers{texture_cache.TakeDescriptorTableStats()};
                LOG_INFO(Render_Vulkan,
                         "TableDiag headers: texture headers read from memory {}, trusted {} | "
                         "sampler headers read from memory {}, trusted {} | table pages written "
                         "{}, remapped {}, tracked {} | guest invalidations: texture header "
                         "cache {}, sampler cache {} | texture reads with nothing to prepare {}, "
                         "prepared {} | GPU table model: texture reads needing attention {} "
                         "({} cleared), model checks {}, mismatches {}, mapping changes {} | "
                         "trusted headers that had changed {}",
                         headers.tic_memory_reads, headers.tic_trusted_reads,
                         headers.tsc_memory_reads, headers.tsc_trusted_reads, headers.page_writes,
                         headers.remaps, headers.tracked_pages, headers.header_invalidations,
                         headers.sampler_invalidations, headers.prepared_reads,
                         headers.unprepared_reads, headers.model_flagged, headers.model_cleared,
                         headers.model_checks, headers.model_mismatches,
                         headers.model_mapping_changes, headers.trusted_mismatches);
                std::vector<std::pair<u64, const std::string*>> kinds;
                for (const auto& [kind, copies] : t.alias_copy_kinds) {
                    kinds.emplace_back(copies, &kind);
                }
                std::ranges::sort(kinds, std::greater{});
                for (size_t i = 0; i < kinds.size() && i < 8; ++i) {
                    LOG_INFO(Render_Vulkan, "TableDiag alias copies x{}: {}", kinds[i].first,
                             *kinds[i].second);
                }
                t = {.enabled = true};
            }
            bindless_cost = {};
            last_log = now;
        }
    }
    if (const ImageId depth_image = texture_cache.ActiveDepthImage();
        depth_image && !attachment_samples.empty()) {
        // Sampling the attachment while writing it reads this draw's own writes on the host, so
        // such descriptors are pointed at a copy taken before the draw.
        for (size_t i = 0; i < attachment_samples.size(); ++i) {
            AttachmentSample& sample = attachment_samples[i];
            const bool written = (sample.aspect & VK_IMAGE_ASPECT_DEPTH_BIT) != 0 ? writes_depth
                                                                                  : writes_stencil;
            if (sample.image_id != depth_image || !written) {
                continue;
            }
            const auto same = [&](const AttachmentSample& other) {
                return other.image_id == sample.image_id && other.range == sample.range &&
                       other.aspect == sample.aspect && other.type == sample.type &&
                       other.swizzle.r == sample.swizzle.r && other.swizzle.g == sample.swizzle.g &&
                       other.swizzle.b == sample.swizzle.b && other.swizzle.a == sample.swizzle.a;
            };
            const auto previous = std::find_if(attachment_samples.begin(),
                                               attachment_samples.begin() + i, same);
            if (previous != attachment_samples.begin() + i) {
                sample.descriptor->imageView = previous->descriptor->imageView;
                continue;
            }
            if (const VkImageView view = texture_cache.GetRuntime().SnapshotAttachment(
                    texture_cache.GetImage(depth_image), sample,
                    texture_cache.RenderTargetsSerial())) {
                sample.descriptor->imageView = view;
            }
        }
    }
    if (IsBuilt() && !pipeline) {
        return false;
    }
    u32 table_map_version{};
    if (uses_texture_table) {
        const std::optional<u32> version{texture_cache.TablePublish()};
        if (!version) {
            LOG_ERROR(Render_Vulkan, "GPU texture table: no room for a slot map version");
            return false;
        }
        table_map_version = *version;
    }
    return ConfigureDraw(rescaling, render_area, reports_reads, array_limits, limited_template,
                         table_map_version, feedback);
}

namespace {
/// EDEN_FEEDBACK_CLASSIFY=1 (diagnostics): for each color target a draw samples while it is bound,
/// whether the draw can write it, logged once a second.
bool FeedbackClassifyDiag() {
    static const bool enabled = [] {
        const char* const value = std::getenv("EDEN_FEEDBACK_CLASSIFY");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    return enabled;
}

struct FeedbackClassStats {
    u64 draws = 0;
    u64 slots = 0;
    u64 mask_zero = 0;     ///< All components of the slot's color write mask disabled
    u64 no_export = 0;     ///< The fragment shader doesn't write that output
    u64 dual_source = 0;   ///< Slot 1 with dual-source blending: left conservative
    u64 no_fragment = 0;   ///< No fragment shader (rasterizer discard etc.): left conservative
    u64 writable = 0;      ///< The draw can write the target it samples
    double px_removable = 0;
    double px_writable = 0;
    std::chrono::steady_clock::time_point last{std::chrono::steady_clock::now()};
};
} // Anonymous namespace

void GraphicsPipeline::ClassifyFeedbackReads() {
    const u32 slots = texture_cache.FeedbackReadSlotsThisDraw();
    thread_local FeedbackClassStats stats;
    if (slots != 0) {
        const auto& regs{maxwell3d->regs};
        const Shader::Info& fragment{stage_infos[NUM_STAGES - 1]};
        const bool has_fragment = key.unique_hashes[NUM_STAGES] != 0;
        const double pixels =
            static_cast<double>(regs.surface_clip.width) * static_cast<double>(regs.surface_clip.height);
        ++stats.draws;
        for (u32 slot = 0; slot < 8; ++slot) {
            if ((slots & (1u << slot)) == 0) {
                continue;
            }
            ++stats.slots;
            const auto& mask = regs.color_mask[regs.color_mask_common ? 0 : slot];
            if (!mask.R && !mask.G && !mask.B && !mask.A) {
                ++stats.mask_zero;
                stats.px_removable += pixels;
            } else if (!has_fragment) {
                ++stats.no_fragment;
                stats.px_writable += pixels;
            } else if (slot == 1 && key.state.attachment0_dual_source_blend != 0) {
                ++stats.dual_source;
                stats.px_writable += pixels;
            } else if (!fragment.stores_frag_color[slot]) {
                ++stats.no_export;
                stats.px_removable += pixels;
            } else {
                ++stats.writable;
                stats.px_writable += pixels;
            }
        }
    }
    const auto now = std::chrono::steady_clock::now();
    if (now - stats.last >= std::chrono::seconds{1}) {
        if (stats.slots != 0) {
            LOG_INFO(Render_Vulkan,
                     "Feedback classify last second: {} draws sample {} bound targets; removable: "
                     "write mask off {}, no shader output {} ({:.1f} MP); kept: writable {}, "
                     "dual-source {}, no fragment shader {} ({:.1f} MP)",
                     stats.draws, stats.slots, stats.mask_zero, stats.no_export,
                     stats.px_removable / 1e6, stats.writable, stats.dual_source,
                     stats.no_fragment, stats.px_writable / 1e6);
        }
        stats = FeedbackClassStats{};
        stats.last = now;
    }
}

void GraphicsPipeline::ApplyFeedbackLayouts(const FeedbackTargets& feedback,
                                            ColorSamples& color_samples) {
    const auto images_end = feedback.images.begin() + feedback.count;
    const auto is_feedback_image = [&](VkImage image) {
        return std::find(feedback.images.begin(), images_end, image) != images_end;
    };
    for (const ColorSample& sample : color_samples) {
        if (is_feedback_image(sample.image)) {
            sample.descriptor->imageLayout = VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT;
        }
    }
    if (!uses_texture_table) {
        return;
    }
    // GPU texture table elements read of the images: slots for this draw in that layout.
    thread_local std::vector<std::pair<u32, VideoCommon::ImageViewId>> reads;
    std::array<VideoCommon::ImageId, VideoCommon::NUM_RT> done{};
    size_t num_done = 0;
    auto& runtime{texture_cache.GetRuntime()};
    for (u32 slot = 0; slot < VideoCommon::NUM_RT; ++slot) {
        if ((feedback.mask & (1u << slot)) == 0) {
            continue;
        }
        const VideoCommon::ImageId image_id = texture_cache.RenderTargetImage(slot);
        if (!image_id || std::find(done.begin(), done.begin() + num_done, image_id) !=
                             done.begin() + num_done) {
            continue;
        }
        done[num_done++] = image_id;
        texture_cache.TableImageReads(image_id, reads);
        for (const auto& [index, view_id] : reads) {
            if (runtime.TableFeedbackLayout(texture_cache.CurrentChannelId(), index,
                                            texture_cache.GetImageView(view_id), table_kinds)) {
                // The next draw reading the entry restores it.
                texture_cache.TableMarkAttention(index);
            }
        }
    }
}

void GraphicsPipeline::TableDepthFeedback(bool writes_depth, bool writes_stencil) {
    thread_local std::vector<std::pair<u32, VideoCommon::ImageViewId>> depth_reads;
    texture_cache.TableDepthReads(depth_reads);
    if (depth_reads.empty()) {
        return;
    }
    // As CheckFeedbackLoop does for the draw's other views of the depth image: only when depth
    // was written in this render pass (ending it is the barrier).
    ++bindless_cost.table_feedback;
    auto& runtime{texture_cache.GetRuntime()};
    if (texture_cache.DepthFeedbackBarrierNeeded()) {
        runtime.BarrierFeedbackLoop();
        texture_cache.NoteFeedbackBarrier();
    }
    const ImageId depth_image{texture_cache.ActiveDepthImage()};
    for (const auto& [index, view_id] : depth_reads) {
        ImageView& view{texture_cache.GetImageView(view_id)};
        const VkImageAspectFlags aspect{view.SampledAspectMask()};
        if ((aspect & VK_IMAGE_ASPECT_COLOR_BIT) != 0 || aspect == 0) {
            continue;
        }
        const bool written{(aspect & VK_IMAGE_ASPECT_DEPTH_BIT) != 0 ? writes_depth
                                                                      : writes_stencil};
        if (!written) {
            continue;
        }
        // The draw writes the attachment it samples: like the other descriptors of such views
        // (see SnapshotAttachment), the element reads a copy, through a slot for this draw.
        if (runtime.TableSnapshot(texture_cache.CurrentChannelId(), index, view,
                                  texture_cache.GetImage(depth_image), table_kinds,
                                  texture_cache.RenderTargetsSerial())) {
            ++bindless_cost.table_snapshots;
            // The next draw reading the entry restores it.
            texture_cache.TableMarkAttention(index);
        }
    }
}

VkDescriptorUpdateTemplate GraphicsPipeline::LimitedTemplate(
    const std::array<u32, MAX_TEXTURE_ARRAY_LIMITS>& limits) {
    // Table arrays' words are no element counts and take no template entry.
    std::array<u32, MAX_TEXTURE_ARRAY_LIMITS> limits_key{limits};
    for (u32 slot = 0; slot < num_texture_array_limits; ++slot) {
        if (texture_array_limit_entries[slot] == TABLE_LIMIT_ENTRY) {
            limits_key[slot] = 0;
        }
    }
    const auto same = [&](const LimitedUpdateTemplate& cached) {
        return std::equal(limits_key.begin(), limits_key.begin() + num_texture_array_limits,
                          cached.limits.begin());
    };
    if (const auto it = std::ranges::find_if(limited_templates, same);
        it != limited_templates.end()) {
        return *it->update_template;
    }
    // Limits follow the bound constant buffers' sizes, so a pipeline sees few of them.
    static constexpr size_t MAX_LIMITED_TEMPLATES = 16;
    if (limited_templates.size() >= MAX_LIMITED_TEMPLATES) {
        return VK_NULL_HANDLE;
    }
    std::vector<VkDescriptorUpdateTemplateEntry> entries{template_entries};
    for (u32 slot = 0; slot < num_texture_array_limits; ++slot) {
        if (texture_array_limit_entries[slot] != TABLE_LIMIT_ENTRY) {
            entries[texture_array_limit_entries[slot]].descriptorCount = limits[slot] + 1;
        }
    }
    vk::DescriptorUpdateTemplate update_template{
        device.GetLogical().CreateDescriptorUpdateTemplate({
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .descriptorUpdateEntryCount = static_cast<u32>(entries.size()),
            .pDescriptorUpdateEntries = entries.data(),
            .templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET,
            .descriptorSetLayout = *descriptor_set_layout,
            .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
            .pipelineLayout = *pipeline_layout,
            .set = 0,
        })};
    const VkDescriptorUpdateTemplate handle{*update_template};
    limited_templates.push_back({.limits = limits_key, .update_template = std::move(update_template)});
    return handle;
}

bool GraphicsPipeline::ConfigureDraw(
    const RescalingPushConstant& rescaling, const RenderAreaPushConstant& render_area,
    bool reports_reads, const std::array<u32, MAX_TEXTURE_ARRAY_LIMITS>& array_limits,
    VkDescriptorUpdateTemplate limited_template, u32 table_map_version,
    const FeedbackTargets& feedback_targets) {
    // Draws with nothing to report run the shaders without the read feedback stores.
    const bool use_plain{has_plain_variant && !reports_reads};
    if (has_plain_variant) {
        if (ReadFeedback* const feedback = texture_cache.GetRuntime().GetReadFeedback()) {
            feedback->CountDraw(use_plain, use_plain != last_draw_plain);
        }
        last_draw_plain = use_plain;
    }
    const void* const descriptor_data{guest_descriptor_queue.UpdateData()};

    VkDeviceSize descriptor_buffer_offset{};
    u32 descriptor_buffer_chunk{};
    if (descriptor_set_layout) {
        if (uses_descriptor_buffer) {
            ++bindless_cost.descbuf_draws;
        } else if (uses_push_descriptor) {
            ++bindless_cost.push_draws;
        } else {
            ++bindless_cost.set_draws;
        }
    }
    if (descriptor_set_layout && uses_descriptor_buffer) {
        CostTimer descbuf_timer{&bindless_cost.descbuf_ns};
        const auto* const entries = static_cast<const DescriptorUpdateEntry*>(descriptor_data);
        // Equal handles describe the same objects only if none was destroyed since (a new
        // object can get a destroyed one's handle).
        const u64 destructions{vk::DescriptorObjectDestructions()};
        const bool reuse_allocation =
            last_descriptor_buffer_generation == descriptor_buffer_ring.CurrentGeneration() &&
            last_descriptor_destructions == destructions &&
            last_descriptor_payload.size() == num_descriptor_entries &&
            std::memcmp(last_descriptor_payload.data(), entries,
                        num_descriptor_entries * sizeof(DescriptorUpdateEntry)) == 0;
        if (reuse_allocation) {
            ++bindless_cost.descbuf_reused;
            descriptor_buffer_offset = last_descriptor_buffer_offset;
            descriptor_buffer_chunk = last_descriptor_buffer_chunk;
            descriptor_buffer_ring.TouchFrame(scheduler);
        } else {
            const DescriptorBufferRing::Allocation alloc{
                descriptor_buffer_ring.Allocate(scheduler, descriptor_buffer_layout.size)};
            if (!alloc.host) {
                LOG_DEBUG(Render_Vulkan, "Failed to reserve descriptor memory, skipping draw");
                return false;
            }
            WriteDescriptorBuffer(device, descriptor_buffer_layout, entries, alloc.host);
            last_descriptor_destructions = destructions;
            descriptor_buffer_offset = alloc.offset;
            descriptor_buffer_chunk = alloc.chunk;
            last_descriptor_buffer_offset = alloc.offset;
            last_descriptor_buffer_chunk = alloc.chunk;
            last_descriptor_buffer_generation = alloc.generation;
            last_descriptor_payload.assign(entries, entries + num_descriptor_entries);
        }
    }

    scheduler.RequestRenderpass(texture_cache.GetFramebuffer(), feedback_targets);
    if (device.IsAttachmentFeedbackLoopSupported()) {
        scheduler.SetColorFeedbackLoop(feedback_targets.count != 0);
        if (feedback_targets.count != 0 && VideoCore::FrameDiag::Enabled()) {
            scheduler.NoteFeedbackDraw(texture_cache.FeedbackReadThisDraw());
        }
    }
    if (!is_built.load(std::memory_order::relaxed)) {
        // Wait for the pipeline to be built
        VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::PipelineBuildWaits);
        scheduler.Record([this](vk::CommandBuffer) {
            VideoCore::FrameDiag::ScopedTimer timer{
                VideoCore::FrameDiag::Counter::PipelineBuildWaitUs};
            std::unique_lock lock{build_mutex};
            build_condvar.wait(lock, [this] { return is_built.load(std::memory_order::relaxed); });
        });
    }
    const bool is_rescaling{texture_cache.IsRescaling()};
    // An optimized pipeline (pipeline libraries) replaces the fast-linked one from this draw's
    // commands on; the old one goes once the GPU is past them.
    bool swap_optimized{false};
    if (library_cache) {
        const u32 state{optimize_state.load(std::memory_order_acquire)};
        if (state == OptimizedReady) {
            swap_optimized = true;
            retire_tick = scheduler.CurrentTick();
            optimize_state.store(Swapping, std::memory_order_relaxed);
            ++library_cache->stats.swapped;
        } else if (state == Swapping && scheduler.IsFree(retire_tick)) {
            optimized_pipeline.reset();
            optimized_plain_pipeline.reset();
            optimize_state.store(Optimized, std::memory_order_relaxed);
        }
    }
    const bool bind_pipeline{scheduler.UpdateGraphicsPipeline(this, use_plain) || swap_optimized};
    const bool bind_descriptor_buffer{
        descriptor_set_layout && uses_descriptor_buffer &&
        scheduler.UpdateDescriptorBufferChunk(descriptor_buffer_chunk)};

    // Log graphics pipeline binding
    if (bind_pipeline && GPU::Logging::IsActive() &&
        Settings::values.gpu_log_vulkan_calls.GetValue()) {
        const std::string pipeline_info = std::format("hash={:#016x}", key.Hash());
        GPU::Logging::GPULogger::GetInstance().LogPipelineBind(false, pipeline_info);
    }

    bool update_descriptors = true;
    bool update_fragment_set = true; ///< part sets: the fragment set (plain sets only)
    if ((descriptor_set_layout || fragment_set_layout) && !uses_push_descriptor &&
        !uses_descriptor_buffer) {
        const auto* const entries = static_cast<const DescriptorUpdateEntry*>(descriptor_data);
        // The previous set holds the limited arrays up to its own limits only.
        const bool same_limits{std::equal(array_limits.begin(),
                                          array_limits.begin() + num_texture_array_limits,
                                          last_texture_array_limits.begin())};
        // Equal handles describe the same objects only if none was destroyed since (a new
        // object can get a destroyed one's handle).
        const u64 destructions{vk::DescriptorObjectDestructions()};
        const bool rewrite{bind_pipeline || !same_limits ||
                           last_descriptor_destructions != destructions ||
                           last_descriptor_payload.size() != num_descriptor_entries};
        const auto differs = [&](size_t first, size_t count) {
            return std::memcmp(last_descriptor_payload.data() + first, entries + first,
                               count * sizeof(DescriptorUpdateEntry)) != 0;
        };
        if (part_descriptor_sets) {
            // Written with every draw, as pushed descriptors are: equal handles don't mean equal
            // descriptors (a destroyed image view's handle is reused for the next view, e.g. as the
            // surface model replaces images), and the pre-rasterization part's change with nearly
            // every draw anyway (its uniform buffers).
            update_descriptors = true;
            update_fragment_set = !fragment_push;
        } else {
            update_descriptors = rewrite || differs(0, num_descriptor_entries);
            update_fragment_set = false;
        }
        if (update_descriptors || update_fragment_set) {
            last_descriptor_payload.assign(entries, entries + num_descriptor_entries);
            last_texture_array_limits = array_limits;
            last_descriptor_destructions = destructions;
        }
    }
    scheduler.Record([this, descriptor_data, bind_pipeline, swap_optimized, use_plain,
                      update_descriptors, update_fragment_set,
                      descriptor_buffer_offset, descriptor_buffer_chunk, bind_descriptor_buffer,
                      rescaling_data = rescaling.Data(), is_rescaling,
                      logical_data = rescaling.LogicalData(),
                      uses_logical = uses_surface_logical,
                      uses_render_area = render_area.uses_render_area,
                      render_area_data = render_area.words, array_limits, limited_template,
                      num_limits = num_texture_array_limits, table_map_version,
                      table_set = uses_texture_table
                                      ? texture_cache.GetRuntime().gpu_table->Set()
                                      : VkDescriptorSet{}](vk::CommandBuffer cmdbuf) {
        // The GPU texture table's set, after set 0 (binding it with this layout keeps set 0).
        const auto bind_table = [&] {
            if (table_set) {
                cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, *pipeline_layout,
                                          Shader::Backend::SPIRV::TEXTURE_TABLE_SET, table_set,
                                          nullptr);
            }
        };
        if (bind_descriptor_buffer) {
            const VkDescriptorBufferBindingInfoEXT binding_info{
                descriptor_buffer_ring.BindingInfo(descriptor_buffer_chunk)};
            cmdbuf.BindDescriptorBuffersEXT(binding_info);
        }
        if (swap_optimized) {
            std::swap(pipeline, optimized_pipeline);
            if (optimized_plain_pipeline) {
                std::swap(plain_pipeline, optimized_plain_pipeline);
            }
        }
        if (bind_pipeline) {
            const vk::Pipeline& bound{use_plain && plain_pipeline ? plain_pipeline : pipeline};
            if (!bound) {
                return;
            }
            cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, *bound);
        }
        cmdbuf.PushConstants(*pipeline_layout, VK_SHADER_STAGE_ALL_GRAPHICS,
                             RESCALING_LAYOUT_WORDS_OFFSET, sizeof(rescaling_data),
                             rescaling_data.data());
        // Pushed with every draw: a push with another layout (compute passes push their own
        // constants) leaves the graphics push constants undefined.
        const f32 config_down_factor{Settings::values.resolution_info.down_factor};
        const f32 scale_down_factor{is_rescaling ? config_down_factor : 1.0f};
        cmdbuf.PushConstants(*pipeline_layout, VK_SHADER_STAGE_ALL_GRAPHICS,
                             RESCALING_LAYOUT_DOWN_FACTOR_OFFSET, sizeof(scale_down_factor),
                             &scale_down_factor);
        if (uses_render_area) {
            cmdbuf.PushConstants(*pipeline_layout, VK_SHADER_STAGE_ALL_GRAPHICS,
                                 RENDERAREA_LAYOUT_OFFSET, sizeof(render_area_data),
                                 &render_area_data);
        }
        if (num_limits > 0) {
            cmdbuf.PushConstants(*pipeline_layout, VK_SHADER_STAGE_ALL_GRAPHICS,
                                 TEXTURE_ARRAY_LIMITS_OFFSET,
                                 num_limits * static_cast<u32>(sizeof(u32)), array_limits.data());
        }
        if (table_set) {
            cmdbuf.PushConstants(*pipeline_layout, VK_SHADER_STAGE_ALL_GRAPHICS,
                                 TEXTURE_TABLE_MAP_OFFSET, sizeof(table_map_version),
                                 &table_map_version);
        }
        if (uses_logical) {
            cmdbuf.PushConstants(*pipeline_layout, VK_SHADER_STAGE_ALL_GRAPHICS,
                                 Shader::Backend::SPIRV::SURFACE_LOGICAL_OFFSET,
                                 sizeof(logical_data), logical_data.data());
        }
        if (!descriptor_set_layout && !fragment_set_layout) {
            bind_table();
            return;
        }
        const auto update_start{BindlessCostDiag() ? std::chrono::steady_clock::now()
                                                   : std::chrono::steady_clock::time_point{}};
        SCOPE_EXIT {
            if (update_start != std::chrono::steady_clock::time_point{}) {
                bindless_cost_update_ns.fetch_add(
                    static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         std::chrono::steady_clock::now() - update_start)
                                         .count()),
                    std::memory_order_relaxed);
            }
        };
        if (uses_descriptor_buffer) {
            const u32 buffer_index{};
            cmdbuf.SetDescriptorBufferOffsetsEXT(VK_PIPELINE_BIND_POINT_GRAPHICS, *pipeline_layout,
                                                 0, buffer_index, descriptor_buffer_offset);
        } else if (uses_push_descriptor) {
            cmdbuf.PushDescriptorSetWithTemplateKHR(*descriptor_update_template, *pipeline_layout,
                                                    0, descriptor_data);
        } else if (part_descriptor_sets) {
            const vk::Device& dev{device.GetLogical()};
            const void* const fragment_data{static_cast<const u8*>(descriptor_data) +
                                            fragment_payload_offset};
            if (update_descriptors && descriptor_update_template) {
                const VkDescriptorSet pre_set{descriptor_allocator.Commit()};
                dev.UpdateDescriptorSet(pre_set, *descriptor_update_template, descriptor_data);
                cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, *pipeline_layout, 0,
                                          pre_set, nullptr);
            }
            if (fragment_update_template && fragment_push) {
                cmdbuf.PushDescriptorSetWithTemplateKHR(
                    *fragment_update_template, *pipeline_layout,
                    Shader::Backend::FRAGMENT_PART_DESCRIPTOR_SET, fragment_data);
            } else if (fragment_update_template && update_fragment_set) {
                const VkDescriptorSet fragment_set{fragment_allocator.Commit()};
                dev.UpdateDescriptorSet(fragment_set, *fragment_update_template, fragment_data);
                cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, *pipeline_layout,
                                          Shader::Backend::FRAGMENT_PART_DESCRIPTOR_SET,
                                          fragment_set, nullptr);
            }
        } else if (update_descriptors) {
            const VkDescriptorSet descriptor_set{descriptor_allocator.Commit()};
            const vk::Device& dev{device.GetLogical()};
            dev.UpdateDescriptorSet(descriptor_set,
                                    limited_template ? limited_template
                                                     : *descriptor_update_template,
                                    descriptor_data);
            cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, *pipeline_layout, 0,
                                      descriptor_set, nullptr);
        }
        bind_table();
    });
    return true;
}

namespace {
/// Hashes Vulkan pipeline state field by field (never struct bytes: padding and pointers),
/// following pNext chains.
class StateHasher {
public:
    void Add(u64 value) {
        words.push_back(value);
    }
    void AddFloat(f32 value) {
        Add(std::bit_cast<u32>(value));
    }
    void Add(const VkStencilOpState& state) {
        for (const u64 value : {u64{state.failOp}, u64{state.passOp}, u64{state.depthFailOp},
                                u64{state.compareOp}, u64{state.compareMask}, u64{state.writeMask},
                                u64{state.reference}}) {
            Add(value);
        }
    }
    void Chain(const void* next) {
        for (auto* base = static_cast<const VkBaseInStructure*>(next); base; base = base->pNext) {
            Add(base->sType);
            switch (base->sType) {
            case VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT: {
                const auto& ci{*reinterpret_cast<const VkPipelineVertexInputDivisorStateCreateInfoEXT*>(base)};
                Add(ci.vertexBindingDivisorCount);
                for (u32 i = 0; i < ci.vertexBindingDivisorCount; ++i) {
                    Add(ci.pVertexBindingDivisors[i].binding);
                    Add(ci.pVertexBindingDivisors[i].divisor);
                }
                break;
            }
            case VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_SWIZZLE_STATE_CREATE_INFO_NV: {
                const auto& ci{*reinterpret_cast<const VkPipelineViewportSwizzleStateCreateInfoNV*>(base)};
                Add(ci.viewportCount);
                for (u32 i = 0; i < ci.viewportCount; ++i) {
                    const VkViewportSwizzleNV& swizzle{ci.pViewportSwizzles[i]};
                    Add(swizzle.x | (u64{swizzle.y} << 16) | (u64{swizzle.z} << 32) |
                        (u64{swizzle.w} << 48));
                }
                break;
            }
            case VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT:
                Add(reinterpret_cast<const VkPipelineViewportDepthClipControlCreateInfoEXT*>(base)
                        ->negativeOneToOne);
                break;
            case VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_EXT: {
                const auto& ci{*reinterpret_cast<const VkPipelineRasterizationLineStateCreateInfoEXT*>(base)};
                Add(ci.lineRasterizationMode);
                Add(ci.stippledLineEnable);
                Add(ci.lineStippleFactor);
                Add(ci.lineStipplePattern);
                break;
            }
            case VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT: {
                const auto& ci{*reinterpret_cast<const VkPipelineRasterizationConservativeStateCreateInfoEXT*>(base)};
                Add(ci.flags);
                Add(ci.conservativeRasterizationMode);
                AddFloat(ci.extraPrimitiveOverestimationSize);
                break;
            }
            case VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT:
                Add(reinterpret_cast<const VkPipelineRasterizationProvokingVertexStateCreateInfoEXT*>(base)
                        ->provokingVertexMode);
                break;
            case VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT: {
                const auto& ci{*reinterpret_cast<const VkPipelineRasterizationDepthClipStateCreateInfoEXT*>(base)};
                Add(ci.flags);
                Add(ci.depthClipEnable);
                break;
            }
            default:
                ASSERT_MSG(false, "Unhashed pipeline state structure {}", static_cast<u32>(base->sType));
                break;
            }
        }
    }
    [[nodiscard]] u64 Finish() const {
        return Common::CityHash64(reinterpret_cast<const char*>(words.data()),
                                  words.size() * sizeof(u64));
    }

private:
    boost::container::small_vector<u64, 256> words;
};

/// EDEN_LIBRARY_KEY_DIAG=1: counts the distinct pipeline library parts of the pipelines built
/// (PartDescriptorSetsEnabled only), as libraries would reuse them.
struct LibraryKeyDiag {
    static LibraryKeyDiag* Get() {
        static LibraryKeyDiag* const diag = [] {
            const char* const value = std::getenv("EDEN_LIBRARY_KEY_DIAG");
            return value != nullptr && value[0] == '1' ? new LibraryKeyDiag : nullptr;
        }();
        return diag;
    }

    void Record(const PipelineLibraryKeys& keys, bool plain, const GraphicsPipelineCacheKey& key) {
        std::scoped_lock lock{mutex};
        ++pipelines;
        vertex_input.insert(keys.vertex_input);
        pre_rasterization.insert(keys.pre_rasterization);
        fragment_shader.insert(keys.fragment_shader);
        fragment_output.insert(keys.fragment_output);
        const u64 whole_key{keys.vertex_input ^ std::rotl(keys.pre_rasterization, 16) ^
                            std::rotl(keys.fragment_shader, 32) ^
                            std::rotl(keys.fragment_output, 48)};
        const auto [it, inserted] = whole.emplace(whole_key, key);
        if (!inserted && !plain && examples < 8) {
            // Pipelines Eden keys apart that libraries would build identically: which key bytes
            // differ (offsets into GraphicsPipelineCacheKey).
            ++examples;
            const auto* const a = reinterpret_cast<const u8*>(&it->second);
            const auto* const b = reinterpret_cast<const u8*>(&key);
            std::string diff;
            for (size_t i = 0; i < key.Size(); ++i) {
                if (a[i] != b[i]) {
                    diff += std::format(" {}:{:02x}/{:02x}", i, a[i], b[i]);
                }
            }
            LOG_INFO(Render_Vulkan, "Library keys: same parts, key bytes differ:{}", diff);
        }
        plain_variants += plain ? 1 : 0;
        if (pipelines % 2000 == 0) {
            LogLocked("");
        }
    }

    void Log() {
        std::scoped_lock lock{mutex};
        LogLocked(" after loading");
    }

private:
    void LogLocked(std::string_view when) const {
        const auto reuse = [this](const std::unordered_set<u64>& set) {
            return pipelines == 0 ? 0.0 : 100.0 * f64(pipelines - set.size()) / f64(pipelines);
        };
        LOG_INFO(Render_Vulkan,
                 "Library keys{}: {} pipelines ({} plain variants); distinct vertex input {}, "
                 "pre-rasterization {} (reuse {:.1f}%), fragment shader {} ({:.1f}%), fragment "
                 "output {} ({:.1f}%), whole pipelines {}",
                 when, pipelines, plain_variants, vertex_input.size(), pre_rasterization.size(),
                 reuse(pre_rasterization), fragment_shader.size(), reuse(fragment_shader),
                 fragment_output.size(), reuse(fragment_output), whole.size());
    }

    std::mutex mutex;
    size_t pipelines{};
    size_t plain_variants{};
    size_t examples{};
    std::unordered_set<u64> vertex_input, pre_rasterization, fragment_shader, fragment_output;
    std::unordered_map<u64, GraphicsPipelineCacheKey> whole;
};
} // Anonymous namespace

void LogPipelineLibraryKeys() {
    if (LibraryKeyDiag* const diag = LibraryKeyDiag::Get()) {
        diag->Log();
    }
}

void GraphicsPipeline::MakePipeline(VkRenderPass render_pass) {
    FixedPipelineState::DynamicState dynamic{};
    if (!key.state.extended_dynamic_state) {
        dynamic = key.state.dynamic_state;
    } else {
        dynamic.raw1 = key.state.dynamic_state.raw1;
    }
    static_vector<VkVertexInputBindingDescription, 32> vertex_bindings;
    static_vector<VkVertexInputBindingDivisorDescriptionEXT, 32> vertex_binding_divisors;
    static_vector<VkVertexInputAttributeDescription, 32> vertex_attributes;
    if (!key.state.dynamic_vertex_input) {
        const size_t num_vertex_arrays = (std::min)(
            Maxwell::NumVertexArrays, static_cast<size_t>(device.GetMaxVertexInputBindings()));
        for (size_t index = 0; index < num_vertex_arrays; ++index) {
            const bool instanced = key.state.binding_divisors[index] != 0;
            const auto rate =
                instanced ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX;
            vertex_bindings.push_back({
                .binding = static_cast<u32>(index),
                .stride = key.state.vertex_strides[index],
                .inputRate = rate,
            });
            if (instanced) {
                vertex_binding_divisors.push_back({
                    .binding = static_cast<u32>(index),
                    .divisor = key.state.binding_divisors[index],
                });
            }
        }
        for (size_t index = 0; index < key.state.attributes.size(); ++index) {
            const auto& attribute = key.state.attributes[index];
            if (!attribute.enabled || !stage_infos[0].loads.Generic(index)) {
                continue;
            }
            vertex_attributes.push_back({
                .location = static_cast<u32>(index),
                .binding = attribute.buffer,
                .format = MaxwellToVK::VertexFormat(device, attribute.Type(), attribute.Size()),
                .offset = attribute.offset,
            });
        }
    }
    ASSERT(vertex_attributes.size() <= device.GetMaxVertexInputAttributes());

    VkPipelineVertexInputStateCreateInfo vertex_input_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .vertexBindingDescriptionCount = static_cast<u32>(vertex_bindings.size()),
        .pVertexBindingDescriptions = vertex_bindings.data(),
        .vertexAttributeDescriptionCount = static_cast<u32>(vertex_attributes.size()),
        .pVertexAttributeDescriptions = vertex_attributes.data(),
    };
    const VkPipelineVertexInputDivisorStateCreateInfoEXT input_divisor_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT,
        .pNext = nullptr,
        .vertexBindingDivisorCount = static_cast<u32>(vertex_binding_divisors.size()),
        .pVertexBindingDivisors = vertex_binding_divisors.data(),
    };
    if (!vertex_binding_divisors.empty()) {
        vertex_input_ci.pNext = &input_divisor_ci;
    }
    const bool has_tess_stages = spv_modules[1] || spv_modules[2];
    auto input_assembly_topology = MaxwellToVK::PrimitiveTopology(device, key.state.topology);
    if (input_assembly_topology == VK_PRIMITIVE_TOPOLOGY_PATCH_LIST) {
        if (!has_tess_stages) {
            LOG_WARNING(Render_Vulkan, "Patch topology used without tessellation, using points");
            input_assembly_topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
        }
    } else {
        if (has_tess_stages) {
            // The Vulkan spec requires patch list IA topology be used with tessellation
            // shader stages. Forcing it fixes a crash on some drivers
            LOG_WARNING(Render_Vulkan,
                        "Patch topology not used with tessellation, using patch list");
            input_assembly_topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
        }
    }
    const VkPipelineInputAssemblyStateCreateInfo input_assembly_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .topology = input_assembly_topology,
        .primitiveRestartEnable =
        // MoltenVK/Metal always has primitive restart enabled and cannot disable it
        device.IsMoltenVK() ? VK_TRUE :
        (dynamic.primitive_restart_enable != 0 &&
                ((input_assembly_topology != VK_PRIMITIVE_TOPOLOGY_PATCH_LIST &&
                  device.IsTopologyListPrimitiveRestartSupported()) ||
                 SupportsPrimitiveRestart(input_assembly_topology) ||
                 (input_assembly_topology == VK_PRIMITIVE_TOPOLOGY_PATCH_LIST &&
                  device.IsPatchListPrimitiveRestartSupported()))
            ? VK_TRUE
            : VK_FALSE),
    };
    const VkPipelineTessellationStateCreateInfo tessellation_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .patchControlPoints = key.state.patch_control_points_minus_one.Value() + 1,
    };
    std::array<VkViewportSwizzleNV, Maxwell::NumViewports> swizzles;
    std::ranges::transform(key.state.viewport_swizzles, swizzles.begin(), UnpackViewportSwizzle);
    VkPipelineViewportSwizzleStateCreateInfoNV swizzle_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_SWIZZLE_STATE_CREATE_INFO_NV,
        .pNext = nullptr,
        .flags = 0,
        .viewportCount = Maxwell::NumViewports,
        .pViewportSwizzles = swizzles.data(),
    };
    VkPipelineViewportDepthClipControlCreateInfoEXT ndc_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT,
        .pNext = nullptr,
        .negativeOneToOne = key.state.ndc_minus_one_to_one.Value() != 0 ? VK_TRUE : VK_FALSE,
    };
    const u32 num_viewports = std::min<u32>(device.GetMaxViewports(), Maxwell::NumViewports);
    VkPipelineViewportStateCreateInfo viewport_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .viewportCount = num_viewports,
        .pViewports = nullptr,
        .scissorCount = num_viewports,
        .pScissors = nullptr,
    };
    if (device.IsNvViewportSwizzleSupported()) {
        swizzle_ci.pNext = std::exchange(viewport_ci.pNext, &swizzle_ci);
    }
    if (device.IsExtDepthClipControlSupported()) {
        ndc_info.pNext = std::exchange(viewport_ci.pNext, &ndc_info);
    }
    VkPipelineRasterizationStateCreateInfo rasterization_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .depthClampEnable =
        static_cast<VkBool32>(dynamic.depth_clamp_disabled == 0 ? VK_TRUE : VK_FALSE),
        .rasterizerDiscardEnable =
        static_cast<VkBool32>(dynamic.rasterize_enable == 0 ? VK_TRUE : VK_FALSE),
        .polygonMode =
        MaxwellToVK::PolygonMode(FixedPipelineState::UnpackPolygonMode(key.state.polygon_mode)),
        .cullMode = static_cast<VkCullModeFlags>(
            dynamic.cull_enable ? MaxwellToVK::CullFace(dynamic.CullFace()) : VK_CULL_MODE_NONE),
        .frontFace = MaxwellToVK::FrontFace(dynamic.FrontFace()),
        .depthBiasEnable = (dynamic.depth_bias_enable != 0 ? VK_TRUE : VK_FALSE),
        .depthBiasConstantFactor = 0.0f,
        .depthBiasClamp = 0.0f,
        .depthBiasSlopeFactor = 0.0f,
        .lineWidth = 1.0f,
        // TODO(alekpop): Transfer from regs
    };
    const bool smooth_lines_supported =
        device.IsExtLineRasterizationSupported() && device.SupportsSmoothLines();
    const bool stippled_lines_supported =
        device.IsExtLineRasterizationSupported() && device.SupportsStippledRectangularLines();
    VkPipelineRasterizationLineStateCreateInfoEXT line_state{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_EXT,
        .pNext = nullptr,
        .lineRasterizationMode = key.state.smooth_lines != 0 && smooth_lines_supported
                                     ? VK_LINE_RASTERIZATION_MODE_RECTANGULAR_SMOOTH_EXT
                                     : VK_LINE_RASTERIZATION_MODE_RECTANGULAR_EXT,
        .stippledLineEnable =
            (dynamic.line_stipple_enable && stippled_lines_supported) ? VK_TRUE : VK_FALSE,
        .lineStippleFactor = key.state.line_stipple_factor,
        .lineStipplePattern = static_cast<uint16_t>(key.state.line_stipple_pattern),
    };
    VkPipelineRasterizationConservativeStateCreateInfoEXT conservative_raster{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT,
        .pNext = nullptr,
        .flags = 0,
        .conservativeRasterizationMode = key.state.conservative_raster_enable != 0
                                             ? VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT
                                             : VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT,
        .extraPrimitiveOverestimationSize = 0.0f,
    };
    const bool supports_provoking_first_mode = device.SupportsProvokingVertexFirstMode();
    const bool supports_provoking_last_mode = device.SupportsProvokingVertexLastMode();
    const bool requested_provoking_last_mode = key.state.provoking_vertex_last != 0;
    const VkProvokingVertexModeEXT provoking_vertex_mode =
        requested_provoking_last_mode
            ? (supports_provoking_last_mode ? VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT
                                            : VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT)
            : (supports_provoking_first_mode ? VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT
                                             : VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT);
    VkPipelineRasterizationProvokingVertexStateCreateInfoEXT provoking_vertex{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT,
        .pNext = nullptr,
        .provokingVertexMode = provoking_vertex_mode,
    };

    if (IsLine(input_assembly_topology) && device.IsExtLineRasterizationSupported()) {
        line_state.pNext = std::exchange(rasterization_ci.pNext, &line_state);
    }
    if (device.IsExtConservativeRasterizationSupported()) {
        conservative_raster.pNext = std::exchange(rasterization_ci.pNext, &conservative_raster);
    }
    if (device.IsExtProvokingVertexSupported()) {
        provoking_vertex.pNext = std::exchange(rasterization_ci.pNext, &provoking_vertex);
    }
    VkPipelineRasterizationDepthClipStateCreateInfoEXT depth_clip{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT,
        .pNext = nullptr,
        .flags = 0,
        .depthClipEnable =
            static_cast<VkBool32>(dynamic.depth_clip_disabled == 0 ? VK_TRUE : VK_FALSE),
    };
    if (device.IsExtDepthClipEnableSupported()) {
        depth_clip.pNext = std::exchange(rasterization_ci.pNext, &depth_clip);
    }

    const bool supports_alpha_output = fragment_has_color0_output;
    const bool alpha_to_one_supported = device.SupportsAlphaToOne();
    const VkPipelineMultisampleStateCreateInfo multisample_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .rasterizationSamples = MaxwellToVK::MsaaMode(key.state.msaa_mode),
        .sampleShadingEnable = Settings::values.sample_shading.GetValue() > 0 ? VK_TRUE : VK_FALSE,
        .minSampleShading = f32(Settings::values.sample_shading.GetValue()) / 100.0f,
        .pSampleMask = nullptr,
        .alphaToCoverageEnable =
            supports_alpha_output && key.state.alpha_to_coverage_enabled != 0 ? VK_TRUE : VK_FALSE,
        .alphaToOneEnable = supports_alpha_output && alpha_to_one_supported &&
                           key.state.alpha_to_one_enabled != 0 ? VK_TRUE : VK_FALSE,
    };
    const VkPipelineDepthStencilStateCreateInfo depth_stencil_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .depthTestEnable = dynamic.depth_test_enable,
        .depthWriteEnable = dynamic.depth_write_enable,
        .depthCompareOp = dynamic.depth_test_enable
                              ? MaxwellToVK::ComparisonOp(dynamic.DepthTestFunc())
                              : VK_COMPARE_OP_ALWAYS,
        .depthBoundsTestEnable = dynamic.depth_bounds_enable && device.IsDepthBoundsSupported(),
        .stencilTestEnable = dynamic.stencil_enable,
        .front = GetStencilFaceState(dynamic.front),
        .back = GetStencilFaceState(dynamic.back),
        .minDepthBounds = f32(key.state.depth_bounds_min),
        .maxDepthBounds = f32(key.state.depth_bounds_max),
    };
    if (dynamic.depth_bounds_enable && !device.IsDepthBoundsSupported()) {
        LOG_WARNING(Render_Vulkan, "Depth bounds is enabled but not supported");
    }
    static_vector<VkPipelineColorBlendAttachmentState, Maxwell::NumRenderTargets> cb_attachments;
    const size_t num_attachments{NumAttachments(key.state)};
    for (size_t index = 0; index < num_attachments; ++index) {
        static constexpr std::array mask_table{
            VK_COLOR_COMPONENT_R_BIT,
            VK_COLOR_COMPONENT_G_BIT,
            VK_COLOR_COMPONENT_B_BIT,
            VK_COLOR_COMPONENT_A_BIT,
        };
        const auto& blend{key.state.attachments[index]};
        const std::array mask{blend.Mask()};
        VkColorComponentFlags write_mask{};
        for (size_t i = 0; i < mask_table.size(); ++i) {
            write_mask |= mask[i] ? mask_table[i] : 0;
        }
        cb_attachments.push_back({
            .blendEnable = blend.enable != 0,
            .srcColorBlendFactor = MaxwellToVK::BlendFactor(blend.SourceRGBFactor()),
            .dstColorBlendFactor = MaxwellToVK::BlendFactor(blend.DestRGBFactor()),
            .colorBlendOp = MaxwellToVK::BlendEquation(blend.EquationRGB()),
            .srcAlphaBlendFactor = MaxwellToVK::BlendFactor(blend.SourceAlphaFactor()),
            .dstAlphaBlendFactor = MaxwellToVK::BlendFactor(blend.DestAlphaFactor()),
            .alphaBlendOp = MaxwellToVK::BlendEquation(blend.EquationAlpha()),
            .colorWriteMask = write_mask,
        });
    }
    const VkPipelineColorBlendStateCreateInfo color_blend_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .logicOpEnable = dynamic.logic_op_enable != 0,
        .logicOp = static_cast<VkLogicOp>(dynamic.logic_op.Value()),
        .attachmentCount = static_cast<u32>(cb_attachments.size()),
        .pAttachments = cb_attachments.data(),
        .blendConstants = {}
    };
    static_vector<VkDynamicState, 40> dynamic_states{
        VK_DYNAMIC_STATE_VIEWPORT,           VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_DEPTH_BIAS,         VK_DYNAMIC_STATE_BLEND_CONSTANTS,
        VK_DYNAMIC_STATE_DEPTH_BOUNDS,       VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
        VK_DYNAMIC_STATE_STENCIL_WRITE_MASK, VK_DYNAMIC_STATE_STENCIL_REFERENCE,
        VK_DYNAMIC_STATE_LINE_WIDTH,
    };
    if (key.state.extended_dynamic_state) {
        static constexpr std::array extended{
            VK_DYNAMIC_STATE_CULL_MODE_EXT,
            VK_DYNAMIC_STATE_FRONT_FACE_EXT,
            VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE_EXT,
            VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE_EXT,
            VK_DYNAMIC_STATE_DEPTH_COMPARE_OP_EXT,
            VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE_EXT,
            VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE_EXT,
            VK_DYNAMIC_STATE_STENCIL_OP_EXT,
            VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY_EXT,
        };
        dynamic_states.insert(dynamic_states.end(), extended.begin(), extended.end());

        // VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE_EXT
        if (!key.state.dynamic_vertex_input) {
            dynamic_states.push_back(VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE_EXT);
        }
    }

    // VK_DYNAMIC_STATE_VERTEX_INPUT_EXT
    if (key.state.dynamic_vertex_input) {
        dynamic_states.push_back(VK_DYNAMIC_STATE_VERTEX_INPUT_EXT);
    }

    // EDS2 - Core (3 states)
    if (key.state.extended_dynamic_state_2) {
        static constexpr std::array extended2{
            VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE_EXT,
            VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE_EXT,
            VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE_EXT,
        };
        dynamic_states.insert(dynamic_states.end(), extended2.begin(), extended2.end());
    }

    // EDS2 - LogicOp (granular)
    if (key.state.extended_dynamic_state_2_logic_op) {
        dynamic_states.push_back(VK_DYNAMIC_STATE_LOGIC_OP_EXT);
    }

    // EDS3 - Blending (composite: 3 states)
    if (key.state.extended_dynamic_state_3_blend) {
        static constexpr std::array extended3{
            VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT,
            VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT,
            VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT,
        };
        dynamic_states.insert(dynamic_states.end(), extended3.begin(), extended3.end());
    }

    // VK_EXT_color_write_enable fallback for fully on/off render targets when EDS3 blending is not available.
    if (!key.state.extended_dynamic_state_3_blend && key.state.color_write_enable_dynamic) {
        dynamic_states.push_back(VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_EXT);
    }

    // EDS3 - Enables (composite: per-feature)
    if (key.state.extended_dynamic_state_3_enables) {
        if (device.SupportsDynamicState3DepthClampEnable()) {
            dynamic_states.push_back(VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT);
        }
        if (device.SupportsDynamicState3LogicOpEnable()) {
            dynamic_states.push_back(VK_DYNAMIC_STATE_LOGIC_OP_ENABLE_EXT);
        }
        if (device.SupportsDynamicState3LineRasterizationMode()) {
            dynamic_states.push_back(VK_DYNAMIC_STATE_LINE_RASTERIZATION_MODE_EXT);
        }
        if (device.SupportsDynamicState3ConservativeRasterizationMode()) {
            dynamic_states.push_back(VK_DYNAMIC_STATE_CONSERVATIVE_RASTERIZATION_MODE_EXT);
        }
        if (device.SupportsDynamicState3LineStippleEnable()) {
            dynamic_states.push_back(VK_DYNAMIC_STATE_LINE_STIPPLE_ENABLE_EXT);
        }
        if (device.SupportsDynamicState3AlphaToCoverageEnable()) {
            dynamic_states.push_back(VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT);
        }
        if (device.SupportsDynamicState3AlphaToOneEnable()) {
            dynamic_states.push_back(VK_DYNAMIC_STATE_ALPHA_TO_ONE_ENABLE_EXT);
        }
    }

    if (device.IsAttachmentFeedbackLoopDynamicStateSupported()) {
        // Draws sampling a color target they render enable it (Scheduler::SetColorFeedbackLoop).
        dynamic_states.push_back(VK_DYNAMIC_STATE_ATTACHMENT_FEEDBACK_LOOP_ENABLE_EXT);
    }
    const VkPipelineDynamicStateCreateInfo dynamic_state_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .dynamicStateCount = static_cast<u32>(dynamic_states.size()),
        .pDynamicStates = dynamic_states.data(),
    };
    [[maybe_unused]] const VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT subgroup_size_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT,
        .pNext = nullptr,
        .requiredSubgroupSize = GuestWarpSize,
    };
    if (part_descriptor_sets) {
        // What each library part is created with (VkGraphicsPipelineLibraryFlagBitsEXT); every
        // part takes the dynamic states, the parts but vertex input also the layout and a
        // compatible render pass.
        StateHasher dynamic_hasher;
        for (const VkDynamicState state : dynamic_states) {
            dynamic_hasher.Add(state);
        }
        const u64 dynamic_hash{dynamic_hasher.Finish()};
        StateHasher common;
        common.Add(dynamic_hash);
        const RenderPassKey pass{MakeRenderPassKey(key.state, device)};
        for (const PixelFormat format : pass.color_formats) {
            common.Add(static_cast<u64>(format));
        }
        common.Add(static_cast<u64>(pass.depth_format));
        common.Add(pass.samples);
        common.Add(pass.resolve_color);
        common.Add(pass.resolve_depth_stencil);
        const u64 common_hash{common.Finish()};

        const auto keys = [&](const std::array<u64, NUM_STAGES>& stage_hashes) {
            PipelineLibraryKeys result;
            StateHasher vi;
            vi.Add(dynamic_hash);
            vi.Add(vertex_input_ci.flags);
            for (const auto& binding : vertex_bindings) {
                vi.Add(binding.binding | (u64{binding.stride} << 32));
                vi.Add(binding.inputRate);
            }
            vi.Add(~0ULL);
            for (const auto& attribute : vertex_attributes) {
                vi.Add(attribute.location | (u64{attribute.binding} << 32));
                vi.Add(attribute.format | (u64{attribute.offset} << 32));
            }
            vi.Chain(vertex_input_ci.pNext);
            vi.Add(input_assembly_ci.topology);
            vi.Add(input_assembly_ci.primitiveRestartEnable);
            result.vertex_input = vi.Finish();

            StateHasher pre;
            pre.Add(common_hash);
            pre.Add(pre_rasterization_layout_hash);
            pre.Add(pre_rasterization_uses_table);
            for (size_t stage = 0; stage + 1 < NUM_STAGES; ++stage) {
                pre.Add(spv_modules[stage] ? stage_hashes[stage] : 0);
            }
            pre.Add(tessellation_ci.patchControlPoints);
            pre.Add(viewport_ci.viewportCount);
            pre.Add(viewport_ci.scissorCount);
            pre.Chain(viewport_ci.pNext);
            pre.Add(rasterization_ci.depthClampEnable);
            pre.Add(rasterization_ci.rasterizerDiscardEnable);
            pre.Add(rasterization_ci.polygonMode);
            pre.Add(rasterization_ci.cullMode);
            pre.Add(rasterization_ci.frontFace);
            pre.Add(rasterization_ci.depthBiasEnable);
            pre.AddFloat(rasterization_ci.depthBiasConstantFactor);
            pre.AddFloat(rasterization_ci.depthBiasClamp);
            pre.AddFloat(rasterization_ci.depthBiasSlopeFactor);
            pre.AddFloat(rasterization_ci.lineWidth);
            pre.Chain(rasterization_ci.pNext);
            result.pre_rasterization = pre.Finish();

            // Multisample state goes to both fragment parts (sample shading, render passes).
            StateHasher multisample;
            multisample.Add(multisample_ci.rasterizationSamples);
            multisample.Add(multisample_ci.sampleShadingEnable);
            multisample.AddFloat(multisample_ci.minSampleShading);
            multisample.Add(multisample_ci.alphaToCoverageEnable);
            multisample.Add(multisample_ci.alphaToOneEnable);
            const u64 multisample_hash{multisample.Finish()};

            StateHasher fragment;
            fragment.Add(common_hash);
            fragment.Add(fragment_layout_hash);
            fragment.Add(fragment_uses_table);
            fragment.Add(fragment_push);
            fragment.Add(spv_modules[NUM_STAGES - 1] ? stage_hashes[NUM_STAGES - 1] : 0);
            fragment.Add(multisample_hash);
            fragment.Add(depth_stencil_ci.depthTestEnable);
            fragment.Add(depth_stencil_ci.depthWriteEnable);
            fragment.Add(depth_stencil_ci.depthCompareOp);
            fragment.Add(depth_stencil_ci.depthBoundsTestEnable);
            fragment.Add(depth_stencil_ci.stencilTestEnable);
            fragment.Add(depth_stencil_ci.front);
            fragment.Add(depth_stencil_ci.back);
            fragment.AddFloat(depth_stencil_ci.minDepthBounds);
            fragment.AddFloat(depth_stencil_ci.maxDepthBounds);
            result.fragment_shader = fragment.Finish();

            StateHasher output;
            output.Add(common_hash);
            output.Add(multisample_hash);
            output.Add(color_blend_ci.logicOpEnable);
            output.Add(color_blend_ci.logicOp);
            for (const VkPipelineColorBlendAttachmentState& blend : cb_attachments) {
                for (const u64 value :
                     {u64{blend.blendEnable}, u64{blend.srcColorBlendFactor},
                      u64{blend.dstColorBlendFactor}, u64{blend.colorBlendOp},
                      u64{blend.srcAlphaBlendFactor}, u64{blend.dstAlphaBlendFactor},
                      u64{blend.alphaBlendOp}, u64{blend.colorWriteMask}}) {
                    output.Add(value);
                }
            }
            output.Add(~0ULL);
            for (const f32 constant : color_blend_ci.blendConstants) {
                output.AddFloat(constant);
            }
            result.fragment_output = output.Finish();
            return result;
        };
        library_keys = keys(spirv_hashes);
        if (has_plain_variant) {
            std::array<u64, NUM_STAGES> plain_hashes{spirv_hashes};
            for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
                if (plain_spv_modules[stage]) {
                    plain_hashes[stage] = plain_spirv_hashes[stage];
                }
            }
            plain_library_keys = keys(plain_hashes);
        }
        if (LibraryKeyDiag* const diag = LibraryKeyDiag::Get()) {
            diag->Record(library_keys, false, key);
            if (has_plain_variant) {
                diag->Record(plain_library_keys, true, key);
            }
        }
    }
    // Built a second time from the plain variants when stages have read feedback ones.
    const auto make_stages{[&](bool plain) {
        static_vector<VkPipelineShaderStageCreateInfo, 5> shader_stages;
        for (size_t stage = 0; stage < Maxwell::MaxShaderStage; ++stage) {
            if (!spv_modules[stage]) {
                continue;
            }
            const vk::ShaderModule& module{
                plain && plain_spv_modules[stage] ? plain_spv_modules[stage] : spv_modules[stage]};
            [[maybe_unused]] auto& stage_ci =
                shader_stages.emplace_back(VkPipelineShaderStageCreateInfo{
                    .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    .pNext = nullptr,
                    .flags = 0,
                    .stage = MaxwellToVK::ShaderStage(Shader::StageFromIndex(stage)),
                    .module = *module,
                    .pName = "main",
                    .pSpecializationInfo = nullptr,
                });
        }
        return shader_stages;
    }};
    VkPipelineCreateFlags flags{device.AttachmentFeedbackLoopPipelineFlags()};
    if (device.IsKhrPipelineExecutablePropertiesEnabled() && Settings::values.renderer_debug.GetValue()) {
        flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
    }
    if (uses_descriptor_buffer) {
        flags |= VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    }
    const auto make_info{[&](std::span<const VkPipelineShaderStageCreateInfo> shader_stages) {
        return VkGraphicsPipelineCreateInfo{
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .pNext = nullptr,
            .flags = flags,
            .stageCount = static_cast<u32>(shader_stages.size()),
            .pStages = shader_stages.data(),
            .pVertexInputState = &vertex_input_ci,
            .pInputAssemblyState = &input_assembly_ci,
            .pTessellationState = &tessellation_ci,
            .pViewportState = &viewport_ci,
            .pRasterizationState = &rasterization_ci,
            .pMultisampleState = &multisample_ci,
            .pDepthStencilState = &depth_stencil_ci,
            .pColorBlendState = &color_blend_ci,
            .pDynamicState = &dynamic_state_ci,
            .layout = *pipeline_layout,
            .renderPass = render_pass,
            .subpass = 0,
            .basePipelineHandle = nullptr,
            .basePipelineIndex = 0,
        };
    }};
    const auto stages{make_stages(false)};
    const auto plain_stages{has_plain_variant ? make_stages(true) : decltype(make_stages(true)){}};
    // A static rasterizer discard needs every set in a library's layout: built whole.
    const bool static_discard{rasterization_ci.rasterizerDiscardEnable == VK_TRUE &&
                              !key.state.extended_dynamic_state_2};
    bool linked{false};
    if (library_cache) {
        linked = !static_discard &&
                 MakeFromLibraries(render_pass, make_info(stages), stages, plain_stages);
        if (!linked) {
            // Built whole after all, with a layout without null sets.
            ++library_cache->stats.fallbacks;
            const VkDescriptorSetLayout table_layout{
                uses_texture_table ? texture_cache.GetRuntime().gpu_table->SetLayout()
                                   : VK_NULL_HANDLE};
            pipeline_layout = DescriptorLayoutBuilder{device}.CreatePartPipelineLayout(
                *descriptor_set_layout, *fragment_set_layout, *empty_set_layout, table_layout,
                num_texture_array_limits, uses_surface_logical);
            if (fragment_push) {
                MakeFragmentPushTemplate();
            }
        }
    }
    if (!linked) {
        pipeline = device.GetLogical().CreateGraphicsPipeline(make_info(stages), *pipeline_cache);
        if (has_plain_variant) {
            plain_pipeline =
                device.GetLogical().CreateGraphicsPipeline(make_info(plain_stages), *pipeline_cache);
        }
    }

    // Log graphics pipeline creation
    if (GPU::Logging::IsActive()) {
        const std::string pipeline_info = std::format(
            "GraphicsPipeline created: stages={}, attachments={}",
            std::ranges::count_if(spv_modules,
                                  [](const vk::ShaderModule& module) { return !!module; }),
            color_blend_ci.attachmentCount
        );
        GPU::Logging::GPULogger::GetInstance().LogPipelineStateChange(pipeline_info);
    }
}

namespace {
/// A pipeline linked from complete graphics pipeline libraries.
vk::Pipeline LinkLibraries(const Device& device, const vk::PipelineCache& cache,
                           std::span<const VkPipeline> libraries, VkPipelineLayout layout,
                           VkRenderPass render_pass, VkPipelineCreateFlags flags) {
    const VkPipelineLibraryCreateInfoKHR library_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR,
        .pNext = nullptr,
        .libraryCount = static_cast<u32>(libraries.size()),
        .pLibraries = libraries.data(),
    };
    return device.GetLogical().CreateGraphicsPipeline(
        {
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .pNext = &library_ci,
            .flags = flags | device.AttachmentFeedbackLoopPipelineFlags(),
            .stageCount = 0,
            .pStages = nullptr,
            .pVertexInputState = nullptr,
            .pInputAssemblyState = nullptr,
            .pTessellationState = nullptr,
            .pViewportState = nullptr,
            .pRasterizationState = nullptr,
            .pMultisampleState = nullptr,
            .pDepthStencilState = nullptr,
            .pColorBlendState = nullptr,
            .pDynamicState = nullptr,
            .layout = layout,
            .renderPass = render_pass,
            .subpass = 0,
            .basePipelineHandle = nullptr,
            .basePipelineIndex = 0,
        },
        *cache);
}

[[nodiscard]] u64 MicrosecondsSince(std::chrono::steady_clock::time_point start) {
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - start)
                                .count());
}
} // Anonymous namespace

bool GraphicsPipeline::MakeFromLibraries(
    VkRenderPass render_pass, const VkGraphicsPipelineCreateInfo& state,
    std::span<const VkPipelineShaderStageCreateInfo> stages,
    std::span<const VkPipelineShaderStageCreateInfo> plain_stages) {
    PipelineLibraryCache::Stats& stats{library_cache->stats};
    const bool retain{library_cache->OptimizesInSession()};
    // A discard made dynamic leaves the static value unused; libraries take it off.
    VkPipelineRasterizationStateCreateInfo rasterization{*state.pRasterizationState};
    rasterization.rasterizerDiscardEnable = VK_FALSE;

    const auto create_library = [&](VkGraphicsPipelineLibraryFlagsEXT part,
                                    VkGraphicsPipelineCreateInfo ci) {
        const auto start{std::chrono::steady_clock::now()};
        const VkGraphicsPipelineLibraryCreateInfoEXT part_ci{
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
            .pNext = nullptr,
            .flags = part,
        };
        ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        ci.pNext = &part_ci;
        ci.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR |
                   (retain ? VK_PIPELINE_CREATE_RETAIN_LINK_TIME_OPTIMIZATION_INFO_BIT_EXT : 0);
        if (part == VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT) {
            // Fragment output state (static feedback loop, as the pipeline it links into).
            ci.flags |= device.AttachmentFeedbackLoopPipelineFlags();
        }
        ci.pDynamicState = state.pDynamicState;
        vk::Pipeline library{device.GetLogical().CreateGraphicsPipeline(ci, *pipeline_cache)};
        stats.create_us += MicrosecondsSince(start);
        return library;
    };
    const auto split = [](std::span<const VkPipelineShaderStageCreateInfo> all, bool fragment) {
        static_vector<VkPipelineShaderStageCreateInfo, 5> part;
        for (const VkPipelineShaderStageCreateInfo& stage : all) {
            if ((stage.stage == VK_SHADER_STAGE_FRAGMENT_BIT) == fragment) {
                part.push_back(stage);
            }
        }
        return part;
    };
    const auto vertex_input = [&] {
        return create_library(VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT,
                              {
                                  .pVertexInputState = state.pVertexInputState,
                                  .pInputAssemblyState = state.pInputAssemblyState,
                              });
    };
    const auto pre_rasterization = [&](std::span<const VkPipelineShaderStageCreateInfo> all) {
        const auto part{split(all, false)};
        return create_library(VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT,
                              {
                                  .stageCount = static_cast<u32>(part.size()),
                                  .pStages = part.data(),
                                  .pTessellationState = state.pTessellationState,
                                  .pViewportState = state.pViewportState,
                                  .pRasterizationState = &rasterization,
                                  .layout = *pre_rasterization_library_layout,
                                  .renderPass = render_pass,
                                  .subpass = 0,
                              });
    };
    const auto fragment_shader = [&](std::span<const VkPipelineShaderStageCreateInfo> all) {
        const auto part{split(all, true)};
        return create_library(VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT,
                              {
                                  .stageCount = static_cast<u32>(part.size()),
                                  .pStages = part.data(),
                                  .pMultisampleState = state.pMultisampleState,
                                  .pDepthStencilState = state.pDepthStencilState,
                                  .layout = *fragment_library_layout,
                                  .renderPass = render_pass,
                                  .subpass = 0,
                              });
    };
    const auto fragment_output = [&] {
        return create_library(VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT,
                              {
                                  .pMultisampleState = state.pMultisampleState,
                                  .pColorBlendState = state.pColorBlendState,
                                  .renderPass = render_pass,
                                  .subpass = 0,
                              });
    };

    using Part = PipelineLibraryPart;
    libraries = {
        library_cache->Get(Part::VertexInput, library_keys.vertex_input, vertex_input),
        library_cache->Get(Part::PreRasterization, library_keys.pre_rasterization,
                           [&] { return pre_rasterization(stages); }),
        library_cache->Get(Part::FragmentShader, library_keys.fragment_shader,
                           [&] { return fragment_shader(stages); }),
        library_cache->Get(Part::FragmentOutput, library_keys.fragment_output, fragment_output),
    };
    if (has_plain_variant) {
        plain_libraries = {
            libraries[0],
            library_cache->Get(Part::PreRasterization, plain_library_keys.pre_rasterization,
                               [&] { return pre_rasterization(plain_stages); }),
            library_cache->Get(Part::FragmentShader, plain_library_keys.fragment_shader,
                               [&] { return fragment_shader(plain_stages); }),
            libraries[3],
        };
    }
    const auto complete = [](const std::array<VkPipeline, 4>& parts) {
        return std::ranges::none_of(parts, [](VkPipeline part) { return part == VK_NULL_HANDLE; });
    };
    if (!complete(libraries) || (has_plain_variant && !complete(plain_libraries))) {
        return false;
    }
    // No statistics capture: pipeline statistics are collected for whole pipelines built at boot.
    const VkPipelineCreateFlags link_flags{};
    try {
        const auto start{std::chrono::steady_clock::now()};
        pipeline = LinkLibraries(device, pipeline_cache, libraries, *pipeline_layout, render_pass,
                                 link_flags);
        if (has_plain_variant) {
            plain_pipeline = LinkLibraries(device, pipeline_cache, plain_libraries,
                                           *pipeline_layout, render_pass, link_flags);
        }
        stats.link_us += MicrosecondsSince(start);
    } catch (const vk::Exception& exception) {
        LOG_ERROR(Render_Vulkan, "Pipeline library link failed: {}", exception.what());
        pipeline.reset();
        plain_pipeline.reset();
        return false;
    }
    library_render_pass = render_pass;
    if (const u64 linked = ++stats.linked;
        linked <= 1024 ? std::has_single_bit(linked) : linked % 1024 == 0) {
        library_cache->LogStats();
    }
    if (retain) {
        optimize_state.store(Optimizing, std::memory_order_relaxed);
        library_cache->QueueOptimization([this] { Optimize(); });
    }
    return true;
}

void GraphicsPipeline::MakeFragmentPushTemplate() {
    DescriptorLayoutBuilder fragment{device};
    fragment.Add(stage_infos[NUM_STAGES - 1], VK_SHADER_STAGE_FRAGMENT_BIT);
    fragment_update_template =
        fragment.CreateTemplate(*fragment_set_layout, *pipeline_layout, true,
                                Shader::Backend::FRAGMENT_PART_DESCRIPTOR_SET);
}

void GraphicsPipeline::Optimize() {
    PipelineLibraryCache::Stats& stats{library_cache->stats};
    try {
        const auto start{std::chrono::steady_clock::now()};
        const VkPipelineCreateFlags flags{VK_PIPELINE_CREATE_LINK_TIME_OPTIMIZATION_BIT_EXT};
        optimized_pipeline = LinkLibraries(device, pipeline_cache, libraries, *pipeline_layout,
                                           library_render_pass, flags);
        if (has_plain_variant) {
            optimized_plain_pipeline = LinkLibraries(device, pipeline_cache, plain_libraries,
                                                     *pipeline_layout, library_render_pass, flags);
        }
        stats.optimize_us += MicrosecondsSince(start);
        ++stats.optimized;
        optimize_state.store(OptimizedReady, std::memory_order_release);
    } catch (const vk::Exception& exception) {
        LOG_ERROR(Render_Vulkan, "Optimized pipeline link failed: {}", exception.what());
        optimized_pipeline.reset();
        optimized_plain_pipeline.reset();
        optimize_state.store(Optimized, std::memory_order_release);
    }
}

void GraphicsPipeline::Validate() {
    size_t num_images{};
    for (const auto& info : stage_infos) {
        num_images += Shader::NumDescriptors(info.texture_buffer_descriptors);
        num_images += Shader::NumDescriptors(info.image_buffer_descriptors);
        num_images += NumSetTextureDescriptors(info);
        num_images += Shader::NumDescriptors(info.image_descriptors);
    }
    ASSERT(num_images == num_image_elements);
}

} // namespace Vulkan
