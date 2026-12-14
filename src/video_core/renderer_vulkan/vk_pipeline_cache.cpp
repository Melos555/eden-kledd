// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <future>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <memory>
#include <span>
#include <optional>
#include <thread>
#include <vector>
#include <bit>
#include <numeric>
#include "common/cityhash.h"
#include "common/fs/fs.h"
#include "common/fs/path_util.h"
#include "common/thread_worker.h"
#include "core/core.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/maxwell/control_flow.h"
#include "shader_recompiler/frontend/maxwell/translate_program.h"
#include "shader_recompiler/ir_opt/passes.h"
#include "shader_recompiler/program_header.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/memory_manager.h"
#include "video_core/renderer_vulkan/fixed_pipeline_state.h"
#include "video_core/renderer_vulkan/maxwell_to_vk.h"
#include "video_core/renderer_vulkan/pipeline_helper.h"
#include "video_core/renderer_vulkan/vk_gpu_texture_table.h"
#include "video_core/renderer_vulkan/pipeline_statistics.h"
#include "video_core/renderer_vulkan/vk_compute_pipeline.h"
#include "video_core/renderer_vulkan/vk_descriptor_pool.h"
#include "video_core/renderer_vulkan/shader_capture.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"
#include "video_core/lookahead_diag.h"
#include "video_core/texture_cache/util.h"
#include "video_core/frame_diag.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/shader_cache.h"
#include "video_core/shader_environment.h"
#include "video_core/shader_notify.h"
#include "video_core/surface.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#include "video_core/gpu_logging/gpu_logging.h"

#ifdef __ANDROID__
#include "../../android/app/src/main/jni/android_settings.h"
#endif

namespace Vulkan {

namespace {
using Shader::Backend::SPIRV::EmitSPIRV;
using Shader::Maxwell::ConvertLegacyToGeneric;
using Shader::Maxwell::GenerateGeometryPassthrough;
using Shader::Maxwell::MergeDualVertexPrograms;
using Shader::Maxwell::TranslateProgram;
using VideoCommon::ComputeEnvironment;
using VideoCommon::FileEnvironment;
using VideoCommon::GenericEnvironment;
using VideoCommon::GraphicsEnvironment;

constexpr u32 CACHE_VERSION = 19;
constexpr size_t VULKAN_CACHE_FLUSH_PIPELINES = 128;
constexpr size_t VULKAN_CACHE_FLUSH_MIN_SECONDS = 30;
constexpr std::array<char, 8> VULKAN_CACHE_MAGIC_NUMBER{'y', 'u', 'z', 'u', 'v', 'k', 'c', 'h'};

template <typename Container>
auto MakeSpan(Container& container) {
    return std::span(container.data(), container.size());
}

Shader::OutputTopology MaxwellToOutputTopology(Maxwell::PrimitiveTopology topology) {
    switch (topology) {
    case Maxwell::PrimitiveTopology::Points:
        return Shader::OutputTopology::PointList;
    case Maxwell::PrimitiveTopology::LineStrip:
        return Shader::OutputTopology::LineStrip;
    default:
        return Shader::OutputTopology::TriangleStrip;
    }
}

Shader::CompareFunction MaxwellToCompareFunction(Maxwell::ComparisonOp comparison) {
    switch (comparison) {
    case Maxwell::ComparisonOp::Never_D3D:
    case Maxwell::ComparisonOp::Never_GL:
        return Shader::CompareFunction::Never;
    case Maxwell::ComparisonOp::Less_D3D:
    case Maxwell::ComparisonOp::Less_GL:
        return Shader::CompareFunction::Less;
    case Maxwell::ComparisonOp::Equal_D3D:
    case Maxwell::ComparisonOp::Equal_GL:
        return Shader::CompareFunction::Equal;
    case Maxwell::ComparisonOp::LessEqual_D3D:
    case Maxwell::ComparisonOp::LessEqual_GL:
        return Shader::CompareFunction::LessThanEqual;
    case Maxwell::ComparisonOp::Greater_D3D:
    case Maxwell::ComparisonOp::Greater_GL:
        return Shader::CompareFunction::Greater;
    case Maxwell::ComparisonOp::NotEqual_D3D:
    case Maxwell::ComparisonOp::NotEqual_GL:
        return Shader::CompareFunction::NotEqual;
    case Maxwell::ComparisonOp::GreaterEqual_D3D:
    case Maxwell::ComparisonOp::GreaterEqual_GL:
        return Shader::CompareFunction::GreaterThanEqual;
    case Maxwell::ComparisonOp::Always_D3D:
    case Maxwell::ComparisonOp::Always_GL:
        return Shader::CompareFunction::Always;
    }
    UNIMPLEMENTED_MSG("Unimplemented comparison op={}", comparison);
    return {};
}

Shader::AttributeType CastAttributeType(const FixedPipelineState::VertexAttribute& attr) {
    if (attr.enabled == 0) {
        return Shader::AttributeType::Disabled;
    }
    switch (attr.Type()) {
    case Maxwell::VertexAttribute::Type::UnusedEnumDoNotUseBecauseItWillGoAway:
        ASSERT_MSG(false, "Invalid vertex attribute type!");
        return Shader::AttributeType::Disabled;
    case Maxwell::VertexAttribute::Type::SNorm:
    case Maxwell::VertexAttribute::Type::UNorm:
    case Maxwell::VertexAttribute::Type::Float:
        return Shader::AttributeType::Float;
    case Maxwell::VertexAttribute::Type::SInt:
        return Shader::AttributeType::SignedInt;
    case Maxwell::VertexAttribute::Type::UInt:
        return Shader::AttributeType::UnsignedInt;
    case Maxwell::VertexAttribute::Type::UScaled:
        return Shader::AttributeType::UnsignedScaled;
    case Maxwell::VertexAttribute::Type::SScaled:
        return Shader::AttributeType::SignedScaled;
    }
    return Shader::AttributeType::Float;
}

Shader::AttributeType AttributeType(const FixedPipelineState& state, size_t index) {
    switch (state.DynamicAttributeType(index)) {
    case 0:
        return Shader::AttributeType::Disabled;
    case 1:
        return Shader::AttributeType::Float;
    case 2:
        return Shader::AttributeType::SignedInt;
    case 3:
        return Shader::AttributeType::UnsignedInt;
    }
    return Shader::AttributeType::Disabled;
}

Shader::RuntimeInfo MakeRuntimeInfo(std::span<const Shader::IR::Program> programs,
                                    const GraphicsPipelineCacheKey& key,
                                    const Shader::IR::Program& program,
                                    const Shader::IR::Program* previous_program,
                                    const Vulkan::Device& device) {
    Shader::RuntimeInfo info;
    if (previous_program) {
        info.previous_stage_stores = previous_program->info.stores;
        info.previous_stage_legacy_stores_mapping = previous_program->info.legacy_stores_mapping;
        if (previous_program->is_geometry_passthrough) {
            info.previous_stage_stores.mask |= previous_program->info.passthrough.mask;
        }
    } else {
        info.previous_stage_stores.mask.set();
    }
    const Shader::Stage stage{program.stage};
    const bool has_geometry{key.unique_hashes[4] != 0 && !programs[4].is_geometry_passthrough};
    const bool gl_ndc{key.state.ndc_minus_one_to_one != 0};
    const float point_size{std::bit_cast<float>(key.state.point_size)};
    switch (stage) {
    case Shader::Stage::VertexB:
        if (!has_geometry) {
            if (key.state.topology == Maxwell::PrimitiveTopology::Points) {
                info.fixed_state_point_size = point_size;
            }
            if (key.state.xfb_enabled) {
                if (device.IsExtTransformFeedbackSupported()) {
                    auto [varyings, count] =
                        VideoCommon::MakeTransformFeedbackVaryings(key.state.xfb_state);
                    info.xfb_varyings = varyings;
                    info.xfb_count = count;
                } else {
                    LOG_WARNING(Render_Vulkan, "XFB requested in pipeline key but device lacks VK_EXT_transform_feedback; ignoring XFB decorations");
                }
            }
            info.convert_depth_mode = gl_ndc;
        }
        if (key.state.dynamic_vertex_input) {
            for (size_t index = 0; index < Maxwell::NumVertexAttributes; ++index) {
                info.generic_input_types[index] = AttributeType(key.state, index);
            }
        } else {
            std::ranges::transform(key.state.attributes, info.generic_input_types.begin(),
                                   &CastAttributeType);
        }
        break;
    case Shader::Stage::TessellationEval:
        info.tess_clockwise = key.state.tessellation_clockwise != 0;
        info.tess_primitive = [&key] {
            const u32 raw{key.state.tessellation_primitive.Value()};
            switch (static_cast<Maxwell::Tessellation::DomainType>(raw)) {
            case Maxwell::Tessellation::DomainType::Isolines:
                return Shader::TessPrimitive::Isolines;
            case Maxwell::Tessellation::DomainType::Triangles:
                return Shader::TessPrimitive::Triangles;
            case Maxwell::Tessellation::DomainType::Quads:
                return Shader::TessPrimitive::Quads;
            }
            ASSERT(false);
            return Shader::TessPrimitive::Triangles;
        }();
        info.tess_spacing = [&] {
            const u32 raw{key.state.tessellation_spacing};
            switch (static_cast<Maxwell::Tessellation::Spacing>(raw)) {
            case Maxwell::Tessellation::Spacing::Integer:
                return Shader::TessSpacing::Equal;
            case Maxwell::Tessellation::Spacing::FractionalOdd:
                return Shader::TessSpacing::FractionalOdd;
            case Maxwell::Tessellation::Spacing::FractionalEven:
                return Shader::TessSpacing::FractionalEven;
            }
            ASSERT(false);
            return Shader::TessSpacing::Equal;
        }();
        break;
    case Shader::Stage::Geometry:
        if (program.output_topology == Shader::OutputTopology::PointList) {
            info.fixed_state_point_size = point_size;
        }
        if (key.state.xfb_enabled != 0) {
            if (device.IsExtTransformFeedbackSupported()) {
                auto [varyings, count] =
                    VideoCommon::MakeTransformFeedbackVaryings(key.state.xfb_state);
                info.xfb_varyings = varyings;
                info.xfb_count = count;
            } else {
                LOG_WARNING(Render_Vulkan, "XFB requested in pipeline key but device lacks VK_EXT_transform_feedback; ignoring XFB decorations");
            }
        }
        info.convert_depth_mode = gl_ndc;
        break;
    case Shader::Stage::Fragment: {
        info.alpha_test_func = MaxwellToCompareFunction(
            key.state.UnpackComparisonOp(key.state.alpha_test_func.Value()));
        info.alpha_test_reference = std::bit_cast<float>(key.state.alpha_test_ref);

        info.dual_source_blend = key.state.attachment0_dual_source_blend != 0;

        if (device.IsMoltenVK()) {
            for (size_t i = 0; i < 8; ++i) {
                const auto format = static_cast<Tegra::RenderTargetFormat>(key.state.color_formats[i]);
                const auto pixel_format = VideoCore::Surface::PixelFormatFromRenderTargetFormat(format);
                if (VideoCore::Surface::IsPixelFormatInteger(pixel_format)) {
                    if (VideoCore::Surface::IsPixelFormatSignedInteger(pixel_format)) {
                        info.color_output_types[i] = Shader::AttributeType::SignedInt;
                    } else {
                        info.color_output_types[i] = Shader::AttributeType::UnsignedInt;
                    }
                } else {
                    info.color_output_types[i] = Shader::AttributeType::Float;
                }
            }
        }
        break;
    }
    default:
        break;
    }
    switch (key.state.topology) {
    case Maxwell::PrimitiveTopology::Points:
        info.input_topology = Shader::InputTopology::Points;
        break;
    case Maxwell::PrimitiveTopology::Lines:
    case Maxwell::PrimitiveTopology::LineLoop:
    case Maxwell::PrimitiveTopology::LineStrip:
        info.input_topology = Shader::InputTopology::Lines;
        break;
    case Maxwell::PrimitiveTopology::Triangles:
    case Maxwell::PrimitiveTopology::TriangleStrip:
    case Maxwell::PrimitiveTopology::TriangleFan:
    case Maxwell::PrimitiveTopology::Quads:
    case Maxwell::PrimitiveTopology::QuadStrip:
    case Maxwell::PrimitiveTopology::Polygon:
    case Maxwell::PrimitiveTopology::Patches:
        info.input_topology = Shader::InputTopology::Triangles;
        break;
    case Maxwell::PrimitiveTopology::LinesAdjacency:
    case Maxwell::PrimitiveTopology::LineStripAdjacency:
        info.input_topology = Shader::InputTopology::LinesAdjacency;
        break;
    case Maxwell::PrimitiveTopology::TrianglesAdjacency:
    case Maxwell::PrimitiveTopology::TriangleStripAdjacency:
        info.input_topology = Shader::InputTopology::TrianglesAdjacency;
        break;
    }
    info.force_early_z = key.state.early_z != 0;
    info.alpha_to_coverage = key.state.alpha_to_coverage_enabled != 0;
    info.y_negate = key.state.y_negate != 0;
    return info;
}

size_t GetTotalPipelineWorkers() {
    const size_t max_core_threads =
        std::max<size_t>(static_cast<size_t>(std::thread::hardware_concurrency()), 2ULL) - 1ULL;
#ifdef __ANDROID__
    const int configured = AndroidSettings::values.pipeline_worker_count.GetValue();
    const int clamped = std::clamp(configured, 2, 8);
    const size_t desired = static_cast<size_t>(clamped);
    if (desired == 0) {
        return 1ULL;
    }
    return (std::min)(max_core_threads, desired);
#else
    return max_core_threads;
#endif
}

} // Anonymous namespace

size_t ComputePipelineCacheKey::Hash() const noexcept {
    const u64 hash = Common::CityHash64(reinterpret_cast<const char*>(this), sizeof *this);
    return static_cast<size_t>(hash);
}

bool ComputePipelineCacheKey::operator==(const ComputePipelineCacheKey& rhs) const noexcept {
    return std::memcmp(&rhs, this, sizeof *this) == 0;
}

size_t GraphicsPipelineCacheKey::Hash() const noexcept {
    const u64 hash = Common::CityHash64(reinterpret_cast<const char*>(this), Size());
    return static_cast<size_t>(hash);
}

bool GraphicsPipelineCacheKey::operator==(const GraphicsPipelineCacheKey& rhs) const noexcept {
    return std::memcmp(&rhs, this, Size()) == 0;
}

PipelineCache::PipelineCache(Tegra::MaxwellDeviceMemoryManager& device_memory_,
                             const Device& device_, Scheduler& scheduler_,
                             DescriptorPool& descriptor_pool_,
                             GuestDescriptorQueue& guest_descriptor_queue_,
                             DescriptorBufferRing& descriptor_buffer_ring_,
                             RenderPassCache& render_pass_cache_, BufferCache& buffer_cache_,
                             TextureCache& texture_cache_, VideoCore::ShaderNotify& shader_notify_)
    : VideoCommon::ShaderCache{device_memory_}, device{device_}, scheduler{scheduler_},
      descriptor_pool{descriptor_pool_}, guest_descriptor_queue{guest_descriptor_queue_},
      descriptor_buffer_ring{descriptor_buffer_ring_},
      render_pass_cache{render_pass_cache_}, buffer_cache{buffer_cache_},
      texture_cache{texture_cache_}, shader_notify{shader_notify_},
      use_asynchronous_shaders{Settings::values.use_asynchronous_shaders.GetValue()},
      use_vulkan_pipeline_cache{Settings::values.use_vulkan_driver_pipeline_cache.GetValue()},
      workers(device.HasBrokenParallelShaderCompiling() ? 1ULL : GetTotalPipelineWorkers(),
              "VkPipelineBuilder", {}, Common::ThreadPlacement::Background),
      serialization_thread(1, "VkPipelineSerialization", {},
                           Common::ThreadPlacement::Background),
      shadow_worker(1, "VkShadowTranslate") {
    {
        const char* const value = std::getenv("EDEN_ASYNC_TRANSLATE");
        async_translation = use_asynchronous_shaders && !(value != nullptr && value[0] == '0');
        LOG_INFO(Render_Vulkan, "Asynchronous shader translation: {}",
                 async_translation ? "on" : "off");
    }
    const auto& float_control{device.FloatControlProperties()};
    const VkDriverId driver_id{device.GetDriverID()};
    const VkShaderStageFlags subgroup_stages{device.GetSubgroupSupportedStages()};
    const auto subgroup_stage_bit{[subgroup_stages](VkShaderStageFlags flag, Shader::Stage stage) {
        return (subgroup_stages & flag) != 0 ? (1u << static_cast<u32>(stage)) : 0u;
    }};
    u32 supported_subgroup_stages{
        subgroup_stage_bit(VK_SHADER_STAGE_VERTEX_BIT, Shader::Stage::VertexA) |
        subgroup_stage_bit(VK_SHADER_STAGE_VERTEX_BIT, Shader::Stage::VertexB) |
        subgroup_stage_bit(VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
                           Shader::Stage::TessellationControl) |
        subgroup_stage_bit(VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
                           Shader::Stage::TessellationEval) |
        subgroup_stage_bit(VK_SHADER_STAGE_GEOMETRY_BIT, Shader::Stage::Geometry) |
        subgroup_stage_bit(VK_SHADER_STAGE_FRAGMENT_BIT, Shader::Stage::Fragment) |
        subgroup_stage_bit(VK_SHADER_STAGE_COMPUTE_BIT, Shader::Stage::Compute)};
    if (driver_id == VK_DRIVER_ID_MESA_TURNIP) {
        supported_subgroup_stages &= ~(1u << static_cast<u32>(Shader::Stage::Geometry));
    }
    profile = Shader::Profile{
        .supported_spirv = device.SupportedSpirvVersion(),
        .unified_descriptor_binding = true,
        .max_texture_array_limits = MaxTextureArrayLimits(device),
        .gpu_texture_table = GpuTextureTable::ShadersUseTable(device),
        .surface_logical = SurfaceLogicalEnabled(device),
        .support_descriptor_aliasing = device.IsDescriptorAliasingSupported(),
        .support_int8 = device.IsInt8Supported(),
        .support_uniform_and_storage_buffer_8bit =
            device.IsUniformAndStorageBuffer8BitAccessSupported(),
        .support_storage_buffer_8bit = device.IsStorageBuffer8BitAccessSupported(),
        .support_int16 = device.IsShaderInt16Supported(),
        .support_uniform_and_storage_buffer_16bit =
            device.IsUniformAndStorageBuffer16BitAccessSupported(),
        .support_storage_buffer_16bit = device.IsStorageBuffer16BitAccessSupported(),
        .support_int64 = device.IsShaderInt64Supported(),
        .support_vertex_instance_id = false,
        .support_float_controls = device.IsKhrShaderFloatControlsSupported(),
        .support_separate_denorm_behavior =
            float_control.denormBehaviorIndependence == VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL,
        .support_separate_rounding_mode =
            float_control.roundingModeIndependence == VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL,
        .support_fp16_denorm_preserve = float_control.shaderDenormPreserveFloat16 != VK_FALSE,
        .support_fp32_denorm_preserve = float_control.shaderDenormPreserveFloat32 != VK_FALSE,
        .support_fp16_denorm_flush = float_control.shaderDenormFlushToZeroFloat16 != VK_FALSE,
        .support_fp32_denorm_flush = float_control.shaderDenormFlushToZeroFloat32 != VK_FALSE,
        .support_fp16_signed_zero_nan_preserve =
            float_control.shaderSignedZeroInfNanPreserveFloat16 != VK_FALSE,
        .support_fp32_signed_zero_nan_preserve =
            float_control.shaderSignedZeroInfNanPreserveFloat32 != VK_FALSE,
        .support_fp64_signed_zero_nan_preserve =
            float_control.shaderSignedZeroInfNanPreserveFloat64 != VK_FALSE,
        .support_explicit_workgroup_layout = device.IsKhrWorkgroupMemoryExplicitLayoutSupported(),
        .support_workgroup_layout_8bit_access =
            device.IsWorkgroupMemoryExplicitLayout8BitAccessSupported(),
        .support_workgroup_layout_16bit_access =
            device.IsWorkgroupMemoryExplicitLayout16BitAccessSupported(),
        .support_shader_quad_control = device.IsKhrShaderQuadControlSupported(),
        .support_early_and_late_fragment_tests =
            device.IsAmdShaderEarlyAndLateFragmentTestsSupported() &&
            !VideoCommon::ReadFeedbackWithoutEarlyAndLateTests(),
        .support_quad_shuffles = device.IsSubgroupFeatureSupported(VK_SUBGROUP_FEATURE_QUAD_BIT),
        .support_vote = device.IsSubgroupFeatureSupported(VK_SUBGROUP_FEATURE_VOTE_BIT),
        .support_shuffle_relative =
            device.IsSubgroupFeatureSupported(VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT),
        .supported_subgroup_stages = supported_subgroup_stages,
        .support_viewport_index_layer_non_geometry =
            device.IsExtShaderViewportIndexLayerSupported(),
        .support_viewport_mask = device.IsNvViewportArray2Supported(),
        .support_typeless_image_loads = device.IsFormatlessImageLoadSupported(),
        .support_demote_to_helper_invocation =
            device.IsExtShaderDemoteToHelperInvocationSupported(),
        .support_int64_atomics = device.IsExtShaderAtomicInt64Supported(),
        .support_shared_int64_atomics = device.IsSharedInt64AtomicsSupported(),
        .support_derivative_control = true,
        .support_geometry_shader_passthrough = device.IsNvGeometryShaderPassthroughSupported(),
        .support_native_ndc = device.IsExtDepthClipControlSupported(),
        .support_scaled_attributes = !device.MustEmulateScaledFormats(),
        .support_multi_viewport = device.SupportsMultiViewport(),
        .support_geometry_streams = device.AreTransformFeedbackGeometryStreamsSupported(),
        .support_sampled_image_array_nonuniform_indexing =
            device.IsSampledImageArrayNonUniformIndexingSupported(),
        .support_storage_image_array_nonuniform_indexing =
            device.IsStorageImageArrayNonUniformIndexingSupported(),
        .support_uniform_texel_buffer_array_nonuniform_indexing =
            device.IsUniformTexelBufferArrayNonUniformIndexingSupported(),
        .support_storage_texel_buffer_array_nonuniform_indexing =
            device.IsStorageTexelBufferArrayNonUniformIndexingSupported(),

        .warp_size_potentially_larger_than_guest = device.IsWarpSizePotentiallyBiggerThanGuest(),

        .lower_left_origin_mode = false,
        .need_declared_frag_colors = false,
        .need_gather_subpixel_offset = driver_id == VK_DRIVER_ID_AMD_PROPRIETARY ||
                                       driver_id == VK_DRIVER_ID_AMD_OPEN_SOURCE ||
                                       driver_id == VK_DRIVER_ID_MESA_RADV ||
                                       driver_id == VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS ||
                                       driver_id == VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA ||
                                       driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY ||
                                       driver_id == VK_DRIVER_ID_MESA_TURNIP,

        .has_broken_spirv_clamp = driver_id == VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS,
        .has_broken_spirv_position_input = driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY,
        .has_broken_unsigned_image_offsets = false,
        .has_broken_signed_operations = false,
        .has_broken_fp16_float_controls = driver_id == VK_DRIVER_ID_NVIDIA_PROPRIETARY,
        .has_broken_fp32_denorm_flush = driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY,
        .ignore_nan_fp_comparisons = false,
        .has_broken_spirv_subgroup_mask_vector_extract_dynamic =
            driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY &&
            device.GetDriverVersion() < VK_MAKE_VERSION(512, 672, 0),
        .has_broken_spirv_subgroup_shuffle = driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY,
        .max_subgroup_size = device.GetMaxSubgroupSize(),
        .has_broken_robust =
            device.IsNvidia() && device.GetNvidiaArch() <= NvidiaArchitecture::Arch_Pascal,
        .min_ssbo_alignment = device.GetStorageBufferAlignment(),
        .max_user_clip_distances = device.GetMaxUserClipDistances()
    };
    if (const u32 mode = GpuTextureTable::RequestedMode(); mode != 0) {
        LOG_INFO(Render_Vulkan,
                 "GPU texture table: EDEN_GPU_TABLE={}, shaders read texture arrays through it: {}"
                 " (supported {}, push constants {} bytes)",
                 mode, profile.gpu_texture_table, GpuTextureTable::Supported(device),
                 device.GetMaxPushConstantsSize());
    }

    host_info = Shader::HostTranslateInfo{
        .min_ssbo_alignment = device.GetStorageBufferAlignment(),
        .max_per_stage_descriptor_sampled_images = device.GetMaxPerStageDescriptorSampledImages(),
        .max_per_stage_resources = device.GetMaxPerStageResources(),
        .max_descriptor_set_samplers = device.GetMaxDescriptorSetSamplers(),
        .max_descriptor_set_uniform_buffers = device.GetMaxDescriptorSetUniformBuffers(),
        .max_descriptor_set_uniform_buffers_dynamic = device.GetMaxDescriptorSetUniformBuffersDynamic(),
        .max_descriptor_set_storage_buffers = device.GetMaxDescriptorSetStorageBuffers(),
        .max_descriptor_set_storage_buffers_dynamic = device.GetMaxDescriptorSetStorageBuffersDynamic(),
        .max_descriptor_set_sampled_images = device.GetMaxDescriptorSetSampledImages(),
        .max_descriptor_set_storage_images = device.GetMaxDescriptorSetStorageImages(),
        .max_descriptor_set_input_attachements = device.GetMaxDescriptorSetInputAttachments(),
        .support_float64 = device.IsFloat64Supported(),
        .support_float16 = device.IsFloat16Supported(),
        .support_int64 = device.IsShaderInt64Supported(),
        .needs_demote_reorder = driver_id == VK_DRIVER_ID_AMD_PROPRIETARY ||
                                driver_id == VK_DRIVER_ID_AMD_OPEN_SOURCE ||
                                driver_id == VK_DRIVER_ID_SAMSUNG_PROPRIETARY,
        .support_snorm_render_buffer = true,
        .support_viewport_index_layer = device.IsExtShaderViewportIndexLayerSupported(),
        .support_viewport_mask = device.IsNvViewportArray2Supported(),
        .support_geometry_shader_passthrough = device.IsNvGeometryShaderPassthroughSupported(),
        .support_conditional_barrier = device.SupportsConditionalBarriers(),
        .single_lane_geometry_subgroups = !profile.SupportsSubgroupStage(Shader::Stage::Geometry),
        .support_attribute_texture_handle = true,
        .max_per_stage_descriptor_samplers = device.GetMaxPerStageDescriptorSamplers(),
    };
    // EDEN_FAKE_DESCRIPTOR_LIMITS=intel (testing): shaders are translated for Intel Iris Xe's
    // descriptor limits (Windows driver 101.7092, vulkan.gpuinfo.org report 52184), to reproduce
    // how texture arrays are sized there. Pipelines stay within this device's own limits.
    if (const char* const fake = std::getenv("EDEN_FAKE_DESCRIPTOR_LIMITS");
        fake != nullptr && std::string_view{fake} == "intel") {
        host_info.max_per_stage_descriptor_sampled_images = 200;
        host_info.max_per_stage_resources = 200;
        host_info.max_descriptor_set_sampled_images = 1800;
        host_info.max_descriptor_set_samplers = 576;
        host_info.max_per_stage_descriptor_samplers = 64;
        LOG_WARNING(Render_Vulkan, "EDEN_FAKE_DESCRIPTOR_LIMITS=intel: shaders translated for "
                                   "Intel Iris Xe's descriptor limits");
    }
    host_info.ApplyDescriptorLimitPolicy();
    if (ShaderCapture::Writer* const capture = ShaderCapture::Writer::Get()) {
        capture->Begin(profile, host_info);
    }

    if (device.GetMaxVertexInputAttributes() < Maxwell::NumVertexAttributes) {
        LOG_WARNING(Render_Vulkan, "maxVertexInputAttributes is too low: {} < {}",
                    device.GetMaxVertexInputAttributes(), Maxwell::NumVertexAttributes);
    }
    if (device.GetMaxVertexInputBindings() < Maxwell::NumVertexArrays) {
        LOG_WARNING(Render_Vulkan, "maxVertexInputBindings is too low: {} < {}",
                    device.GetMaxVertexInputBindings(), Maxwell::NumVertexArrays);
    }

    LOG_INFO(Render_Vulkan, "DynamicState setting value: {}", u32(Settings::values.dyna_state.GetValue()));

    dynamic_features = {};
    dynamic_features.driver_id = device.GetDriverID();
    dynamic_features.driver_version = device.GetDriverVersion();

    // User granularity enforced in vulkan_device.cpp switch statement:
    //   Level 0: Core Dynamic States only
    //   Level 1: Core + EDS1
    //   Level 2: Core + EDS1 + EDS2 (accumulative)
    //   Level 3: Core + EDS1 + EDS2 + EDS3 (accumulative)
    // Here we only verify if extensions were successfully loaded by the device

    dynamic_features.has_extended_dynamic_state =
        device.IsExtExtendedDynamicStateSupported();

    dynamic_features.has_extended_dynamic_state_2 =
        device.IsExtExtendedDynamicState2Supported();
    dynamic_features.has_extended_dynamic_state_2_logic_op =
        device.IsExtExtendedDynamicState2ExtrasSupported();
    dynamic_features.has_extended_dynamic_state_2_patch_control_points = false;

    dynamic_features.has_extended_dynamic_state_3_blend =
        device.IsExtExtendedDynamicState3BlendingSupported();
    dynamic_features.has_extended_dynamic_state_3_enables =
        device.IsExtExtendedDynamicState3EnablesSupported();
    dynamic_features.has_color_write_enable =
        device.IsExtColorWriteEnableSupported();
    dynamic_features.has_dynamic_state3_depth_clamp_enable =
        dynamic_features.has_extended_dynamic_state_3_enables &&
        device.SupportsDynamicState3DepthClampEnable();
    dynamic_features.has_depth_clip_enable = device.IsExtDepthClipEnableSupported();
    dynamic_features.has_dynamic_state3_logic_op_enable =
        dynamic_features.has_extended_dynamic_state_3_enables &&
        device.SupportsDynamicState3LogicOpEnable();
    dynamic_features.has_dynamic_state3_line_stipple_enable =
        dynamic_features.has_extended_dynamic_state_3_enables &&
        device.SupportsDynamicState3LineStippleEnable();

    // VIDS: Independent toggle (not affected by dyna_state levels)
    dynamic_features.has_dynamic_vertex_input =
        device.IsExtVertexInputDynamicStateSupported() &&
        Settings::values.vertex_input_dynamic_state.GetValue();

    dynamic_features.has_provoking_vertex = device.IsExtProvokingVertexSupported();
    dynamic_features.has_provoking_vertex_first_mode =
        device.SupportsProvokingVertexFirstMode();
    dynamic_features.has_provoking_vertex_last_mode =
        device.SupportsProvokingVertexLastMode();
    dynamic_features.has_provoking_vertex_tf_preserve =
        device.SupportsTransformFeedbackProvokingVertexPreservation();
}

PipelineCache::~PipelineCache() {
    if (library_cache) {
        // Its jobs use the pipelines: stop it before they go.
        library_cache->StopOptimizing();
        library_cache->LogStats();
    }
    // Asynchronous pipeline jobs hand their serialization to serialization_thread, which is
    // destroyed before workers: let both finish first.
    workers.WaitForRequests();
    serialization_thread.WaitForRequests();
    if (use_vulkan_pipeline_cache && !vulkan_pipeline_cache_filename.empty()) {
        SerializeVulkanPipelineCache(vulkan_pipeline_cache_filename, vulkan_pipeline_cache,
                                     CACHE_VERSION);
    }
}

GraphicsPipeline* PipelineCache::CurrentGraphicsPipeline() {
    if (any_finished.load(std::memory_order_acquire)) {
        InstallFinishedPipelines();
    }

    if (!RefreshStages(graphics_key.unique_hashes)) {
        current_pipeline = nullptr;
        return nullptr;
    }
    graphics_key.state.Refresh(*maxwell3d, dynamic_features);
    SnapshotSizeDiag(false);

    if (current_pipeline) {
        GraphicsPipeline* const next{current_pipeline->Next(graphics_key)};
        if (next) {
            current_pipeline = next;
            return BuiltPipeline(current_pipeline);
        }
    }
    return CurrentGraphicsPipelineSlowPath();
}

ComputePipeline* PipelineCache::CurrentComputePipeline() {

    const ShaderInfo* const shader{ComputeShader()};
    if (!shader) {
        return nullptr;
    }
    const auto& qmd{kepler_compute->launch_description};
    const ComputePipelineCacheKey key{
        .unique_hash = shader->unique_hash,
        .shared_memory_size = qmd.shared_alloc,
        .workgroup_size{qmd.block_dim_x, qmd.block_dim_y, qmd.block_dim_z},
    };
    const auto [pair, is_new]{compute_cache.try_emplace(key)};
    auto& pipeline{pair->second};
    if (!is_new) {
        return pipeline.get();
    }
    pipeline = CreateComputePipeline(key, shader);
    return pipeline.get();
}

void PipelineCache::LoadDiskResources(u64 title_id, std::stop_token stop_loading,
                                      const VideoCore::DiskResourceLoadCallback& callback) {
    // The running game is known from here on (the rasterizer set it), and no pipeline is built
    // before this.
    read_feedback = VideoCommon::ReadFeedbackEnabled();
    if (PipelineLibraryMode mode = RequestedPipelineLibraryMode();
        mode != PipelineLibraryMode::Off) {
        if (device.IsGraphicsPipelineLibrarySupported()) {
            if (mode == PipelineLibraryMode::InSession && device.HasBrokenParallelShaderCompiling()) {
                // Pipelines are built one at a time there: no optimizing alongside.
                LOG_INFO(Render_Vulkan, "Pipeline libraries: optimizing at the next boot only "
                                        "(driver with broken parallel shader compiling)");
                mode = PipelineLibraryMode::NextBoot;
            }
            library_cache = std::make_unique<PipelineLibraryCache>(mode);
            LOG_INFO(Render_Vulkan, "Pipelines built while playing link pipeline libraries ({})",
                     mode == PipelineLibraryMode::InSession ? "optimized in the background"
                                                            : "optimized at the next boot");
        } else {
            LOG_WARNING(Render_Vulkan, "EDEN_PIPELINE_LIBRARIES: the device does not support "
                                       "graphics pipeline libraries with fast linking");
        }
    }
    if (title_id == 0) {
        return;
    }
    if (!pipeline_cache_filename.empty()) {
        serialization_thread.WaitForRequests();
        if (use_vulkan_pipeline_cache && !vulkan_pipeline_cache_filename.empty()) {
            SerializeVulkanPipelineCache(vulkan_pipeline_cache_filename, vulkan_pipeline_cache,
                                         CACHE_VERSION);
        }
    }

    const auto shader_dir{Common::FS::GetEdenPath(Common::FS::EdenPath::ShaderDir)};
    const auto base_dir{shader_dir / std::format("{:016x}", title_id)};
    if (!Common::FS::CreateDir(shader_dir) || !Common::FS::CreateDir(base_dir)) {
        LOG_ERROR(Common_Filesystem, "Failed to create pipeline cache directories");
        return;
    }
    pipeline_cache_filename = base_dir / "vulkan.bin";

    if (use_vulkan_pipeline_cache) {
        vulkan_pipeline_cache_filename = base_dir / "vulkan_pipelines.bin";
        vulkan_pipeline_cache =
            LoadVulkanPipelineCache(vulkan_pipeline_cache_filename, CACHE_VERSION);
    }

    struct {
        std::mutex mutex;
        size_t total{};
        size_t built{};
        bool has_loaded{};
        std::unique_ptr<PipelineStatistics> statistics;
    } state;

    if (device.IsKhrPipelineExecutablePropertiesEnabled()) {
        state.statistics = std::make_unique<PipelineStatistics>(device);
    }
    const auto load_compute{[&](std::ifstream& file, FileEnvironment env) {
        ComputePipelineCacheKey key;
        file.read(reinterpret_cast<char*>(&key), sizeof(key));

        workers.QueueWork([this, key, env_ = std::move(env), &state, &callback]() mutable {
            ShaderPools pools;
            auto pipeline{CreateComputePipeline(pools, key, env_, state.statistics.get(), false)};
            std::scoped_lock lock{state.mutex};
            if (pipeline) {
                compute_cache.emplace(key, std::move(pipeline));
            }
            ++state.built;
            if (state.has_loaded) {
                callback(VideoCore::LoadCallbackStage::Build, state.built, state.total);
            }
        });
        ++state.total;
    }};
    const auto load_graphics{[&](std::ifstream& file, std::vector<FileEnvironment> envs) {
        GraphicsPipelineCacheKey key;
        file.read(reinterpret_cast<char*>(&key), sizeof(key));

        if ((key.state.extended_dynamic_state != 0) !=
                dynamic_features.has_extended_dynamic_state ||
            (key.state.extended_dynamic_state_2 != 0) !=
                dynamic_features.has_extended_dynamic_state_2 ||
            (key.state.extended_dynamic_state_2_logic_op != 0) !=
                dynamic_features.has_extended_dynamic_state_2_logic_op ||
            (key.state.extended_dynamic_state_3_blend != 0) !=
                dynamic_features.has_extended_dynamic_state_3_blend ||
            (key.state.extended_dynamic_state_3_enables != 0) !=
                dynamic_features.has_extended_dynamic_state_3_enables ||
            (key.state.color_write_enable_dynamic != 0) !=
                dynamic_features.has_color_write_enable ||
            (key.state.dynamic_vertex_input != 0) !=
                dynamic_features.has_dynamic_vertex_input) {
            return;
        }

        const bool key_requests_provoking_last = key.state.provoking_vertex_last != 0;
        if (key_requests_provoking_last && !dynamic_features.has_provoking_vertex_last_mode) {
            return;
        }

        const bool key_uses_transform_feedback = key.state.xfb_enabled != 0;
        if (key_uses_transform_feedback && key_requests_provoking_last &&
            !dynamic_features.has_provoking_vertex_tf_preserve) {
            return;
        }

        workers.QueueWork([this, key, envs_ = std::move(envs), &state, &callback]() mutable {
            ShaderPools pools;
            boost::container::static_vector<Shader::Environment*, 5> env_ptrs;
            for (auto& env : envs_) {
                env_ptrs.push_back(&env);
            }
            auto pipeline{CreateGraphicsPipeline(pools, key, MakeSpan(env_ptrs),
                                                 state.statistics.get(), false, true)};

            std::scoped_lock lock{state.mutex};
            if (pipeline) {
                graphics_cache.emplace(key, std::move(pipeline));
            }
            ++state.built;
            if (state.has_loaded) {
                callback(VideoCore::LoadCallbackStage::Build, state.built, state.total);
            }
        });
        ++state.total;
    }};
    VideoCommon::LoadPipelines(stop_loading, pipeline_cache_filename, CACHE_VERSION, load_compute,
                               load_graphics);

    LOG_INFO(Render_Vulkan, "Total Pipeline Count: {}", state.total);

    std::unique_lock lock{state.mutex};
    callback(VideoCore::LoadCallbackStage::Build, 0, state.total);
    state.has_loaded = true;
    lock.unlock();

    workers.WaitForRequests(stop_loading);
    LogPipelineLibraryKeys();
    if (library_cache && std::getenv("EDEN_PIPELINE_LIBRARIES_AT_BOOT") != nullptr) {
        library_cache->LogStats();
    }

    if (use_vulkan_pipeline_cache) {
        SerializeVulkanPipelineCache(vulkan_pipeline_cache_filename, vulkan_pipeline_cache,
                                     CACHE_VERSION);
        size_t size = 0;
        vulkan_pipeline_cache.Read(&size, nullptr);
        last_cache_size.store(size, std::memory_order_relaxed);
        last_flush = std::chrono::steady_clock::now();
    }

    if (state.statistics) {
        state.statistics->Report();
    }
}

void PipelineCache::QueueVulkanPipelineCacheFlush() {
    if (!use_vulkan_pipeline_cache || vulkan_pipeline_cache_filename.empty()) {
        return;
    }
    if (++pipelines_since_flush < VULKAN_CACHE_FLUSH_PIPELINES) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    const auto megabytes = last_cache_size.load(std::memory_order_relaxed) / (1024 * 1024);
    const std::chrono::seconds interval{
        std::max<size_t>(VULKAN_CACHE_FLUSH_MIN_SECONDS, megabytes)};
    if (last_flush.time_since_epoch().count() != 0 && now - last_flush < interval) {
        return;
    }
    if (flush_in_flight.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    pipelines_since_flush = 0;
    last_flush = now;
    serialization_thread.QueueWork([this] {
        SerializeVulkanPipelineCache(vulkan_pipeline_cache_filename, vulkan_pipeline_cache,
                                     CACHE_VERSION);
        size_t size = 0;
        vulkan_pipeline_cache.Read(&size, nullptr);
        last_cache_size.store(size, std::memory_order_relaxed);
        flush_in_flight.store(false, std::memory_order_release);
    });
}

void PipelineCache::ShadowTranslate(const GraphicsPipelineCacheKey& key,
                                    std::span<VideoCommon::GraphicsSnapshotEnvironment* const> envs,
                                    const std::vector<u64>& expected, double snapshot_us,
                                    std::chrono::steady_clock::time_point queued) {
    using Clock = std::chrono::steady_clock;
    const auto ms = [](Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); };
    const auto start = Clock::now();
    std::vector<u64> hashes;
    bool unbound = false;
    bool unsupported = false;
    double translate_ms = 0;
    double emit_ms = 0;
    // The same steps as CreateGraphicsPipeline, from the snapshots (without the pipeline object).
    try {
        ShaderPools pools;
        std::array<Shader::IR::Program, Maxwell::MaxShaderProgram> programs;
        const bool uses_vertex_a{key.unique_hashes[0] != 0};
        const bool uses_vertex_b{key.unique_hashes[1] != 0};
        size_t env_index{0};
        for (size_t index = 0; index < Maxwell::MaxShaderProgram && !unsupported; ++index) {
            if (key.unique_hashes[index] == 0) {
                continue;
            }
            Shader::Environment& env{*envs[env_index++]};
            const u32 cfg_offset{static_cast<u32>(env.StartAddress() + sizeof(Shader::ProgramHeader))};
            Shader::Maxwell::Flow::CFG cfg(env, pools.flow_block, cfg_offset, index == 0);
            if (!uses_vertex_a || index != 1) {
                programs[index] = TranslateProgram(pools.inst, pools.block, env, cfg, host_info);
            } else {
                auto program_vb{TranslateProgram(pools.inst, pools.block, env, cfg, host_info)};
                programs[index] = MergeDualVertexPrograms(programs[0], program_vb, env);
            }
            if (device.GetDriverID() != VK_DRIVER_ID_NVIDIA_PROPRIETARY &&
                Shader::Optimization::HasBrokenPattern(programs[index])) {
                unsupported = true;
            }
            if (programs[index].info.requires_layer_emulation) {
                unsupported = true; // Layer emulation: not on devices with viewport index/layer
            }
        }
        const auto translated = Clock::now();
        translate_ms = ms(translated - start);
        const Shader::IR::Program* previous_stage{};
        Shader::Backend::Bindings binding;
        for (size_t index = uses_vertex_a && uses_vertex_b ? 1 : 0;
             index < Maxwell::MaxShaderProgram && !unsupported; ++index) {
            if (key.unique_hashes[index] == 0) {
                continue;
            }
            Shader::IR::Program& program{programs[index]};
            const size_t stage_index{index - 1};
            const auto runtime_info{MakeRuntimeInfo(programs, key, program, previous_stage, device)};
            ConvertLegacyToGeneric(program, runtime_info);
            program.info.uses_read_feedback =
                read_feedback && Shader::ReadFeedbackSlots(program.info) > 0 &&
                (stage_index == 4 ||
                 device.GetEnabledFeatures().features.vertexPipelineStoresAndAtomics != VK_FALSE);
            if (stage_index == 4 && UsesPartDescriptorSets(false, 0)) {
                Shader::Backend::StartFragmentDescriptorPart(binding);
            }
            Shader::Backend::SPIRV::MarkTextureTableArrays(profile, program.info, false,
                                                          binding.texture_array_limit);
            const std::vector<u32> code{EmitSPIRV(profile, runtime_info, program, binding)};
            hashes.push_back(ShaderCapture::Writer::HashBytes(code.data(), code.size() * sizeof(u32)));
            previous_stage = &program;
        }
        emit_ms = ms(Clock::now() - translated);
        for (VideoCommon::GraphicsSnapshotEnvironment* const env : envs) {
            unbound |= env->ReadUnboundInstructions();
        }
    } catch (const Shader::Exception&) {
        unsupported = true;
    }
    const auto done = Clock::now();
    size_t bytes = 0;
    for (VideoCommon::GraphicsSnapshotEnvironment* const env : envs) {
        bytes += env->SnapshotBytes();
    }

    struct Stats {
        u64 pipelines = 0, identical = 0, different = 0, unsupported = 0, unbound = 0;
        double snapshot_us = 0, snapshot_max_us = 0, translate = 0, emit = 0, work_max = 0;
        double latency = 0, latency_max = 0;
        u64 bytes = 0;
        Clock::time_point last{Clock::now()};
    };
    static Stats stats;
    ++stats.pipelines;
    if (unsupported) {
        ++stats.unsupported;
    } else if (hashes == expected) {
        ++stats.identical;
    } else {
        ++stats.different;
        if (stats.different <= 5) {
            LOG_WARNING(Render_Vulkan,
                        "Shadow translation: pipeline {:016x} made different SPIR-V ({} stages, "
                        "GPU thread {})",
                        key.Hash(), hashes.size(), expected.size());
        }
    }
    stats.unbound += unbound;
    stats.snapshot_us += snapshot_us;
    stats.snapshot_max_us = (std::max)(stats.snapshot_max_us, snapshot_us);
    stats.translate += translate_ms;
    stats.emit += emit_ms;
    stats.work_max = (std::max)(stats.work_max, translate_ms + emit_ms);
    const double latency = ms(done - queued);
    stats.latency += latency;
    stats.latency_max = (std::max)(stats.latency_max, latency);
    stats.bytes += bytes;
    if (done - stats.last >= std::chrono::seconds{1}) {
        const double n = static_cast<double>(stats.pipelines);
        LOG_INFO(Render_Vulkan,
                 "Shadow translation last second: {} pipelines ({} identical SPIR-V, {} "
                 "different, {} unsupported, {} read code outside the snapshot); GPU thread "
                 "snapshot {:.1f} us average ({:.1f} largest, {} KiB); worker translate {:.2f} + "
                 "emit {:.2f} ms average ({:.1f} largest); draw to SPIR-V {:.1f} ms average "
                 "({:.1f} largest)",
                 stats.pipelines, stats.identical, stats.different, stats.unsupported,
                 stats.unbound, stats.snapshot_us / n, stats.snapshot_max_us,
                 static_cast<u64>(stats.bytes / n / 1024), stats.translate / n, stats.emit / n,
                 stats.work_max, stats.latency / n, stats.latency_max);
        stats = Stats{};
        stats.last = done;
    }
}

void PipelineCache::SnapshotSizeDiag(bool new_pipeline) {
    static const bool enabled = [] {
        const char* const value = std::getenv("EDEN_SNAPSHOT_DIAG");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    if (!enabled) {
        return;
    }
    struct Stats {
        u64 draws = 0, draw_bytes = 0, draw_max = 0, draw_tic = 0, draw_tic_max = 0;
        u64 news = 0, new_bytes = 0, new_max = 0, cbufs = 0;
        double copy_us = 0, copy_max_us = 0;
        std::chrono::steady_clock::time_point last{std::chrono::steady_clock::now()};
    };
    static Stats stats;
    static std::vector<u8> scratch;
    const auto& regs{maxwell3d->regs};
    u64 cbuf_bytes = 0;
    u32 cbufs = 0;
    for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
        if (graphics_key.unique_hashes[index] == 0) {
            continue;
        }
        const size_t stage = index == 0 ? 0 : index - 1;
        for (const auto& cbuf : maxwell3d->state.shader_stages[stage].const_buffers) {
            if (cbuf.enabled) {
                cbuf_bytes += cbuf.size;
                ++cbufs;
            }
        }
    }
    const u64 tic_bytes = (static_cast<u64>(regs.tex_header.limit) + 1) * 32;
    const u64 total = cbuf_bytes + tic_bytes;
    ++stats.draws;
    stats.draw_bytes += total;
    stats.draw_max = (std::max)(stats.draw_max, total);
    stats.draw_tic += tic_bytes;
    stats.draw_tic_max = (std::max)(stats.draw_tic_max, tic_bytes);
    if (new_pipeline) {
        ++stats.news;
        stats.new_bytes += total;
        stats.new_max = (std::max)(stats.new_max, total);
        stats.cbufs += cbufs;
        // The copy a snapshot would make (guest memory as it is now: no flush).
        const auto start = std::chrono::steady_clock::now();
        scratch.resize(total);
        size_t offset = 0;
        for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
            if (graphics_key.unique_hashes[index] == 0) {
                continue;
            }
            const size_t stage = index == 0 ? 0 : index - 1;
            for (const auto& cbuf : maxwell3d->state.shader_stages[stage].const_buffers) {
                if (cbuf.enabled && cbuf.size != 0) {
                    gpu_memory->ReadBlockUnsafe(cbuf.address, scratch.data() + offset, cbuf.size);
                    offset += cbuf.size;
                }
            }
        }
        gpu_memory->ReadBlockUnsafe(regs.tex_header.Address(), scratch.data() + offset, tic_bytes);
        const double us = std::chrono::duration<double, std::micro>(
                              std::chrono::steady_clock::now() - start)
                              .count();
        stats.copy_us += us;
        stats.copy_max_us = (std::max)(stats.copy_max_us, us);
    }
    const auto now = std::chrono::steady_clock::now();
    if (now - stats.last >= std::chrono::seconds{1}) {
        LOG_INFO(Render_Vulkan,
                 "Snapshot size last second: {} draws, average {} KiB (texture header table {} "
                 "KiB), largest {} KiB (table {} KiB); {} new pipelines: average {} KiB in {:.1f} "
                 "bound constant buffers, largest {} KiB, copy average {:.1f} us, largest {:.1f} us",
                 stats.draws, stats.draws ? stats.draw_bytes / stats.draws / 1024 : 0,
                 stats.draws ? stats.draw_tic / stats.draws / 1024 : 0, stats.draw_max / 1024,
                 stats.draw_tic_max / 1024, stats.news,
                 stats.news ? stats.new_bytes / stats.news / 1024 : 0,
                 stats.news ? static_cast<double>(stats.cbufs) / stats.news : 0.0,
                 stats.new_max / 1024, stats.news ? stats.copy_us / stats.news : 0.0,
                 stats.copy_max_us);
        stats = Stats{};
        stats.last = now;
    }
}

GraphicsPipeline* PipelineCache::CurrentGraphicsPipelineSlowPath() {
    const auto [pair, is_new]{graphics_cache.try_emplace(graphics_key)};
    auto& pipeline{pair->second};
    if (is_new) {
        if (VideoCore::LookaheadDiag::Enabled()) {
            VideoCore::LookaheadDiag::ShaderState shaders;
            shaders.region = maxwell3d->regs.program_region.Address();
            for (size_t stage = 0; stage < shaders.offsets.size(); ++stage) {
                shaders.enabled[stage] = maxwell3d->regs.IsShaderConfigEnabled(stage);
                shaders.offsets[stage] = maxwell3d->regs.pipelines[stage].offset;
            }
            VideoCore::LookaheadDiag::NoteMiss(shaders);
        }
        SnapshotSizeDiag(true);
        if (async_translation && !keys_built_at_draw.contains(graphics_key)) {
            StartAsyncGraphicsPipeline();
        } else {
            pipeline = CreateGraphicsPipeline();
        }
    }
    if (!pipeline) {
        if (const auto it = pending_graphics.find(graphics_key); it != pending_graphics.end()) {
            return PendingPipeline(it->second);
        }
        return nullptr;
    }
    if (current_pipeline) {
        current_pipeline->AddTransition(pipeline.get());
    }
    current_pipeline = pipeline.get();
    return BuiltPipeline(current_pipeline);
}

GraphicsPipeline* PipelineCache::BuiltPipeline(GraphicsPipeline* pipeline) const noexcept {
    if (pipeline->IsBuilt()) {
        return pipeline;
    }
    if (MustWaitForPipeline(pipeline->HasSideEffects())) {
        return pipeline;
    }
    VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::SkippedDraws);
    return nullptr;
}

bool PipelineCache::MustWaitForPipeline(bool shader_side_effects) const noexcept {
    if (!use_asynchronous_shaders) {
        return true;
    }
    {
        const auto& rt0 = maxwell3d->regs.rt[0];
        const u64 area = u64{rt0.width} * u64{rt0.height};
        if (rt0.width != 0 && area < u64{640} * 360) {
            return true;
        }
    }
    // A draw that writes memory (vertex data computed in a vertex shader, transform feedback, a
    // draw with the rasterizer off) is used by later draws: skipping it breaks them for the
    // session, not one frame (Super Mario Party Jamboree's characters after a fresh shader cache).
    const auto& regs = maxwell3d->regs;
    const bool side_effects{shader_side_effects || regs.transform_feedback_enabled != 0 ||
                            regs.rasterize_enable == 0};
    if (side_effects) {
        return true;
    }
    // If something is using depth, we can assume that games are not rendering anything which
    // will be used one time.
    if (regs.zeta_enable) {
        return false;
    }
    // If games are using a small index count, we can assume these are full screen quads.
    // Usually these shaders are only used once for building textures so we can assume they
    // can't be built async
    const auto& draw_state = maxwell3d->draw_manager.draw_state;
    if (draw_state.index_buffer.count <= 6 || draw_state.vertex_buffer.count <= 6) {
        return true;
    }
    return false;
}

void PipelineCache::StartAsyncGraphicsPipeline() {
    VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::GraphicsPipelines);
    VideoCore::FrameDiag::ScopedTimer timer{VideoCore::FrameDiag::Counter::GraphicsPipelineUs};
    GraphicsEnvironments environments;
    GetGraphicsEnvironments(environments, graphics_key.unique_hashes);
    auto pending = std::make_shared<PendingGraphicsPipeline>();
    for (Shader::Environment* const env : environments.Span()) {
        const auto& graphics_env{*static_cast<const GraphicsEnvironment*>(env)};
        pending->may_write_memory |= graphics_env.CodeMayWriteMemory();
        // The stages share the draw's texture header table: copied once.
        pending->snapshots.push_back(std::make_unique<VideoCommon::GraphicsSnapshotEnvironment>(
            graphics_env, true,
            pending->snapshots.empty() ? nullptr : pending->snapshots.front()->TextureHeaders()));
    }
    pending_graphics.emplace(graphics_key, pending);
    workers.QueueWork([this, key = graphics_key, pending] {
        if (pending->claimed.exchange(true, std::memory_order_acq_rel)) {
            return; // The GPU thread ran it for a draw that waits for it
        }
        ShaderPools pools;
        // As the boot builds pipelines from the disk cache's environments on these workers.
        RunPendingGraphicsPipeline(key, pending, pools, false, false);
    });
}

void PipelineCache::RunPendingGraphicsPipeline(
    const GraphicsPipelineCacheKey& key, const std::shared_ptr<PendingGraphicsPipeline>& pending,
    ShaderPools& pools, bool build_in_parallel, bool at_draw) {
    boost::container::static_vector<Shader::Environment*, Maxwell::MaxShaderProgram> env_ptrs;
    for (const auto& snapshot : pending->snapshots) {
        env_ptrs.push_back(snapshot.get());
    }
    auto pipeline{CreateGraphicsPipeline(pools, key, MakeSpan(env_ptrs), nullptr,
                                         build_in_parallel)};
    // Code outside the snapshot was read from memory now, not at the draw: the result may not be
    // the draw's shader. Built at a draw instead (reading it then, as without the snapshot).
    const bool unbound{!at_draw && std::ranges::any_of(pending->snapshots, [](const auto& snapshot) {
        return snapshot->ReadUnboundInstructions();
    })};
    if (unbound) {
        pipeline.reset();
    }
    if (pipeline && !pipeline_cache_filename.empty()) {
        serialization_thread.QueueWork([this, key, pending] {
            boost::container::static_vector<const GenericEnvironment*, Maxwell::MaxShaderProgram>
                ptrs;
            for (const auto& snapshot : pending->snapshots) {
                ptrs.push_back(snapshot.get());
            }
            SerializePipeline(key, ptrs, pipeline_cache_filename, CACHE_VERSION);
        });
    }
    {
        std::scoped_lock lock{pending_mutex};
        pending->pipeline = std::move(pipeline);
        pending->retry_at_draw = unbound;
        pending->done = true;
        finished_graphics.emplace_back(key, pending);
        any_finished.store(true, std::memory_order_release);
    }
    pending_condvar.notify_all();
}

void PipelineCache::InstallFinishedPipelines() {
    std::vector<std::pair<GraphicsPipelineCacheKey, std::shared_ptr<PendingGraphicsPipeline>>> done;
    {
        std::scoped_lock lock{pending_mutex};
        done.swap(finished_graphics);
        any_finished.store(false, std::memory_order_relaxed);
    }
    for (auto& [key, pending] : done) {
        if (pending->retry_at_draw) {
            // Looked up as new again, and built at that draw.
            keys_built_at_draw.insert(key);
            graphics_cache.erase(key);
        } else if (const auto it = graphics_cache.find(key); it != graphics_cache.end()) {
            it->second = std::move(pending->pipeline);
        }
        pending_graphics.erase(key);
        QueueVulkanPipelineCacheFlush();
    }
}

GraphicsPipeline* PipelineCache::PendingPipeline(
    const std::shared_ptr<PendingGraphicsPipeline>& pending) {
    if (!MustWaitForPipeline(pending->may_write_memory)) {
        VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::SkippedDraws);
        return nullptr;
    }
    if (!pending->claimed.exchange(true, std::memory_order_acq_rel)) {
        // No worker started it: build it here, completely (translation, emission and the
        // driver's compile), as without asynchronous shaders. The draw waits for it either way,
        // and on the workers it would wait behind every pipeline queued before it.
        VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::PipelineBuildWaits);
        VideoCore::FrameDiag::ScopedTimer timer{VideoCore::FrameDiag::Counter::PipelineBuildWaitUs};
        main_pools.ReleaseContents();
        RunPendingGraphicsPipeline(graphics_key, pending, main_pools, false, true);
    } else {
        VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::PipelineBuildWaits);
        VideoCore::FrameDiag::ScopedTimer timer{VideoCore::FrameDiag::Counter::PipelineBuildWaitUs};
        std::unique_lock lock{pending_mutex};
        pending_condvar.wait(lock, [&pending] { return pending->done; });
    }
    const GraphicsPipelineCacheKey key{graphics_key};
    InstallFinishedPipelines();
    auto it = graphics_cache.find(key);
    if (it == graphics_cache.end() && keys_built_at_draw.contains(key)) {
        // The worker's result was dropped (code read outside its snapshot): built now, at the
        // draw that waits for it.
        it = graphics_cache.emplace(key, CreateGraphicsPipeline()).first;
    }
    GraphicsPipeline* const pipeline{it != graphics_cache.end() ? it->second.get() : nullptr};
    if (!pipeline) {
        return nullptr;
    }
    if (current_pipeline) {
        current_pipeline->AddTransition(pipeline);
    }
    current_pipeline = pipeline;
    return BuiltPipeline(pipeline);
}

std::unique_ptr<GraphicsPipeline> PipelineCache::CreateGraphicsPipeline(
    ShaderPools& pools, const GraphicsPipelineCacheKey& key,
    std::span<Shader::Environment* const> envs, PipelineStatistics* statistics,
    bool build_in_parallel, bool at_boot) try {
    auto hash = key.Hash();
    LOG_DEBUG(Render_Vulkan, "{:#016x}", hash);
    size_t env_index{0};
    std::array<Shader::IR::Program, Maxwell::MaxShaderProgram> programs;
    const bool uses_vertex_a{key.unique_hashes[0] != 0};
    const bool uses_vertex_b{key.unique_hashes[1] != 0};

    // Layer passthrough generation for devices without VK_EXT_shader_viewport_index_layer
    Shader::IR::Program* layer_source_program{};
    // Each translated stage's environment (a stage's plain read feedback variant translates it
    // again: emission changes the program it emits).
    std::array<Shader::Environment*, Maxwell::MaxShaderProgram> stage_envs{};
    const auto translate_again = [&](size_t index) {
        const auto translate = [&](size_t stage) {
            Shader::Environment& env{*stage_envs[stage]};
            const u32 cfg_offset{
                static_cast<u32>(env.StartAddress() + sizeof(Shader::ProgramHeader))};
            Shader::Maxwell::Flow::CFG cfg(env, pools.flow_block, cfg_offset, stage == 0);
            return TranslateProgram(pools.inst, pools.block, env, cfg, host_info);
        };
        if (uses_vertex_a && index == 1) {
            Shader::IR::Program program_va{translate(0)};
            Shader::IR::Program program_vb{translate(1)};
            return MergeDualVertexPrograms(program_va, program_vb, *stage_envs[1]);
        }
        return translate(index);
    };

    // Frame diagnostics split the GPU thread's pipeline time: translation reads guest state
    // through the environments, emission and the pipeline object don't.
    using DiagTimer = std::optional<VideoCore::FrameDiag::ScopedTimer>;
    const auto diag_timer = [build_in_parallel](DiagTimer& timer,
                                                VideoCore::FrameDiag::Counter counter) {
        if (build_in_parallel) {
            timer.emplace(counter);
        }
    };
    DiagTimer translate_timer;
    diag_timer(translate_timer, VideoCore::FrameDiag::Counter::ShaderTranslateUs);
    for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
        const bool is_emulated_stage = layer_source_program != nullptr &&
                                       index == static_cast<u32>(Maxwell::ShaderType::Geometry);
        if (key.unique_hashes[index] == 0 && is_emulated_stage) {
            auto topology = MaxwellToOutputTopology(key.state.topology);
            programs[index] = GenerateGeometryPassthrough(pools.inst, pools.block, host_info,
                                                          *layer_source_program, topology);
            continue;
        }
        if (key.unique_hashes[index] == 0) {
            continue;
        }
        Shader::Environment& env{*envs[env_index]};
        ++env_index;
        stage_envs[index] = &env;

        const u32 cfg_offset{static_cast<u32>(env.StartAddress() + sizeof(Shader::ProgramHeader))};
        Shader::Maxwell::Flow::CFG cfg(env, pools.flow_block, cfg_offset, index == 0);
        if (!uses_vertex_a || index != 1) {
            // Normal path
            programs[index] = TranslateProgram(pools.inst, pools.block, env, cfg, host_info);
        } else {
            // VertexB path when VertexA is present.
            auto& program_va{programs[0]};
            auto program_vb{TranslateProgram(pools.inst, pools.block, env, cfg, host_info)};
            programs[index] = MergeDualVertexPrograms(program_va, program_vb, env);
        }

        if (device.GetDriverID() != VK_DRIVER_ID_NVIDIA_PROPRIETARY && Shader::Optimization::HasBrokenPattern(programs[index])) {
            LOG_WARNING(Render_Vulkan, "0x{:016x}: Skipping shader with known issues", key.unique_hashes[index]);
            return nullptr;
        }

        if (Settings::values.dump_guest_shaders) {
            env.Dump(hash, key.unique_hashes[index]);
        }

        if (programs[index].info.requires_layer_emulation) {
            layer_source_program = &programs[index];
        }
    }
    translate_timer.reset();
    DiagTimer emit_timer;
    diag_timer(emit_timer, VideoCore::FrameDiag::Counter::ShaderEmitUs);
    std::array<const Shader::Info*, Maxwell::MaxShaderStage> infos{};
    std::array<vk::ShaderModule, Maxwell::MaxShaderStage> modules;
    // Stages with read feedback also get a variant without its stores, for draws with nothing to
    // report (it keeps the driver's usual depth tests, see KeepEarlyTestsWithReadFeedback).
    std::array<vk::ShaderModule, Maxwell::MaxShaderStage> plain_modules;
    // The SPIR-V hashes pipeline library keys take (PartDescriptorSetsEnabled).
    std::array<u64, Maxwell::MaxShaderStage> spirv_hashes{};
    std::array<u64, Maxwell::MaxShaderStage> plain_spirv_hashes{};
    const bool part_sets{UsesPartDescriptorSets(at_boot, hash)};
    const bool hash_spirv{part_sets};

    const Shader::IR::Program* previous_stage{};
    Shader::Backend::Bindings binding;
    ShaderCapture::Writer* const capture = ShaderCapture::Writer::Get();
    std::vector<ShaderCapture::Stage> captured;
    for (size_t index = uses_vertex_a && uses_vertex_b ? 1 : 0; index < Maxwell::MaxShaderProgram;
         ++index) {
        const bool is_emulated_stage = layer_source_program != nullptr &&
                                       index == static_cast<u32>(Maxwell::ShaderType::Geometry);
        if (key.unique_hashes[index] == 0 && !is_emulated_stage) {
            continue;
        }
        UNIMPLEMENTED_IF(index == 0);

        Shader::IR::Program& program{programs[index]};
        const size_t stage_index{index - 1};
        infos[stage_index] = &program.info;

        const auto runtime_info{MakeRuntimeInfo(programs, key, program, previous_stage, device)};
        ConvertLegacyToGeneric(program, runtime_info);
        // Shaders report the texture array elements they read (stages before rasterization only
        // where the device lets them store).
        program.info.uses_read_feedback =
            read_feedback && Shader::ReadFeedbackSlots(program.info) > 0 &&
            (stage_index == 4 ||
             device.GetEnabledFeatures().features.vertexPipelineStoresAndAtomics != VK_FALSE);
        if (stage_index == 4 && part_sets) {
            Shader::Backend::StartFragmentDescriptorPart(binding);
        }
        Shader::Backend::SPIRV::MarkTextureTableArrays(profile, program.info, false,
                                                      binding.texture_array_limit);
        const Shader::Backend::Bindings stage_binding{binding};
        const std::vector<u32> code{EmitSPIRV(profile, runtime_info, program, binding)};
        if (shadow_expected) {
            shadow_expected->push_back(
                ShaderCapture::Writer::HashBytes(code.data(), code.size() * sizeof(u32)));
        }
        device.SaveShader(code);
        modules[stage_index] = BuildShader(device, code);
        if (hash_spirv) {
            spirv_hashes[stage_index] =
                ShaderCapture::Writer::HashBytes(code.data(), code.size() * sizeof(u32));
        }
        u64 plain_spirv_hash{};
        if (program.info.uses_read_feedback) {
            Shader::RuntimeInfo plain_info{runtime_info};
            plain_info.omit_read_feedback_stores = true;
            // From a program of its own, prepared as the stage's: emitting the stage invalidated
            // instructions of its program (flag, sparse and shuffle helpers), so a second emission
            // from it would refer to values of the first module.
            Shader::IR::Program plain_program{translate_again(index)};
            ConvertLegacyToGeneric(plain_program, runtime_info);
            plain_program.info.uses_read_feedback = true;
            Shader::Backend::SPIRV::MarkTextureTableArrays(profile, plain_program.info, false,
                                                          stage_binding.texture_array_limit);
            Shader::Backend::Bindings plain_binding{stage_binding};
            const std::vector<u32> plain_code{
                EmitSPIRV(profile, plain_info, plain_program, plain_binding)};
            plain_modules[stage_index] = BuildShader(device, plain_code);
            if (hash_spirv) {
                plain_spirv_hashes[stage_index] = ShaderCapture::Writer::HashBytes(
                    plain_code.data(), plain_code.size() * sizeof(u32));
            }
            if (capture) {
                plain_spirv_hash = ShaderCapture::Writer::HashBytes(
                    plain_code.data(), plain_code.size() * sizeof(u32));
            }
        }
        if (capture) {
            captured.push_back({
                .stage_index = static_cast<u8>(stage_index),
                .runtime_info = runtime_info,
                .read_feedback = static_cast<u8>(program.info.uses_read_feedback),
                .spirv_hash = ShaderCapture::Writer::HashBytes(code.data(),
                                                               code.size() * sizeof(u32)),
                .plain_spirv_hash = plain_spirv_hash,
            });
        }

        // Text log + .spv dump. Text log is gated by gpu_log_level != Off; .spv dump
        // is independent and gated only by gpu_log_shader_dumps.
        const bool should_log = GPU::Logging::IsActive();
        const bool should_dump = Settings::values.gpu_log_shader_dumps.GetValue();
        if (should_log || should_dump) {
            static constexpr std::array stage_names{"vertex", "tess_control", "tess_eval", "geometry", "fragment"};
            const std::string shader_name = std::format("shader_{:016x}_{}", key.unique_hashes[index], stage_names[stage_index]);
            if (should_log) {
                const std::string shader_info = std::format("SPIR-V size: {} bytes, hash: {:016x}",
                    code.size() * sizeof(u32), key.unique_hashes[index]);
                GPU::Logging::GPULogger::GetInstance().LogShaderCompilation(shader_name, shader_info);
            }
            if (should_dump) {
                GPU::Logging::DumpSpirvShader(key.unique_hashes[index],
                                              std::span<const u32>(code.data(), code.size()));
            }
        }

        if (device.HasDebuggingToolAttached()) {
            const std::string name{std::format("Shader {:016x}", key.unique_hashes[index])};
            modules[stage_index].SetObjectNameEXT(name.c_str());
        }
        previous_stage = &program;
    }
    emit_timer.reset();
    if (capture) {
        capture->Graphics(ShaderCapture::Writer::HashBytes(&key, sizeof(key)), captured);
    }
    DiagTimer object_timer;
    diag_timer(object_timer, VideoCore::FrameDiag::Counter::PipelineObjectUs);
    Common::ThreadWorker* const thread_worker{build_in_parallel ? &workers : nullptr};
    return std::make_unique<GraphicsPipeline>(
        scheduler, buffer_cache, texture_cache, vulkan_pipeline_cache, &shader_notify, device,
        descriptor_pool, guest_descriptor_queue, descriptor_buffer_ring, thread_worker, statistics,
        render_pass_cache, key, std::move(modules), std::move(plain_modules), infos, spirv_hashes,
        plain_spirv_hashes, part_sets ? library_cache.get() : nullptr, part_sets);

} catch (const Shader::Exception& exception) {
    auto hash = key.Hash();
    size_t env_index{0};
    for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
        if (key.unique_hashes[index] == 0) {
            continue;
        }
        Shader::Environment& env{*envs[env_index]};
        ++env_index;

        const u32 cfg_offset{static_cast<u32>(env.StartAddress() + sizeof(Shader::ProgramHeader))};
        Shader::Maxwell::Flow::CFG cfg(env, pools.flow_block, cfg_offset, index == 0);
        env.Dump(hash, key.unique_hashes[index]);
    }
    LOG_ERROR(Render_Vulkan, "{}", exception.what());
    return nullptr;
}

std::unique_ptr<GraphicsPipeline> PipelineCache::CreateGraphicsPipeline() {
    VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::GraphicsPipelines);
    VideoCore::FrameDiag::ScopedTimer timer{VideoCore::FrameDiag::Counter::GraphicsPipelineUs};
    GraphicsEnvironments environments;
    GetGraphicsEnvironments(environments, graphics_key.unique_hashes);

    main_pools.ReleaseContents();
    static const bool shadow = [] {
        const char* const value = std::getenv("EDEN_SHADOW_TRANSLATE");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    using SnapshotList = std::vector<std::unique_ptr<VideoCommon::GraphicsSnapshotEnvironment>>;
    std::shared_ptr<SnapshotList> snapshots;
    std::shared_ptr<std::promise<std::vector<u64>>> expected_promise;
    std::vector<u64> expected;
    double snapshot_us = 0;
    if (shadow) {
        const auto start = std::chrono::steady_clock::now();
        snapshots = std::make_shared<SnapshotList>();
        for (Shader::Environment* const env : environments.Span()) {
            snapshots->push_back(std::make_unique<VideoCommon::GraphicsSnapshotEnvironment>(
                *static_cast<GraphicsEnvironment*>(env), false));
        }
        snapshot_us = std::chrono::duration<double, std::micro>(
                          std::chrono::steady_clock::now() - start)
                          .count();
        expected_promise = std::make_shared<std::promise<std::vector<u64>>>();
        shadow_worker.QueueWork([this, key = graphics_key, snapshots, snapshot_us,
                                 future = expected_promise->get_future().share(),
                                 queued = std::chrono::steady_clock::now()] {
            std::vector<VideoCommon::GraphicsSnapshotEnvironment*> ptrs;
            for (const auto& snapshot : *snapshots) {
                ptrs.push_back(snapshot.get());
            }
            ShadowTranslate(key, ptrs, future.get(), snapshot_us, queued);
        });
        shadow_expected = &expected;
    }
    auto pipeline{
        CreateGraphicsPipeline(main_pools, graphics_key, environments.Span(), nullptr, true)};
    if (shadow) {
        shadow_expected = nullptr;
        expected_promise->set_value(std::move(expected));
    }
    if (!pipeline || pipeline_cache_filename.empty()) {
        return pipeline;
    }
    serialization_thread.QueueWork([this, key = graphics_key, envs = std::move(environments.envs)] {
        boost::container::static_vector<const GenericEnvironment*, Maxwell::MaxShaderProgram>
            env_ptrs;
        for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
            if (key.unique_hashes[index] != 0) {
                env_ptrs.push_back(&envs[index]);
            }
        }
        SerializePipeline(key, env_ptrs, pipeline_cache_filename, CACHE_VERSION);
    });
    QueueVulkanPipelineCacheFlush();
    return pipeline;
}

std::unique_ptr<ComputePipeline> PipelineCache::CreateComputePipeline(
    const ComputePipelineCacheKey& key, const ShaderInfo* shader) {
    VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::ComputePipelines);
    VideoCore::FrameDiag::ScopedTimer timer{VideoCore::FrameDiag::Counter::ComputePipelineUs};
    const GPUVAddr program_base{kepler_compute->regs.code_loc.Address()};
    const auto& qmd{kepler_compute->launch_description};
    ComputeEnvironment env{*kepler_compute, *gpu_memory, program_base, qmd.program_start};
    env.SetCachedSize(shader->size_bytes);

    main_pools.ReleaseContents();
    auto pipeline{CreateComputePipeline(main_pools, key, env, nullptr, true)};
    if (!pipeline || pipeline_cache_filename.empty()) {
        return pipeline;
    }
    serialization_thread.QueueWork([this, key, env_ = std::move(env)] {
        SerializePipeline(key, std::array<const GenericEnvironment*, 1>{&env_},
                          pipeline_cache_filename, CACHE_VERSION);
    });
    QueueVulkanPipelineCacheFlush();
    return pipeline;
}

std::unique_ptr<ComputePipeline> PipelineCache::CreateComputePipeline(
    ShaderPools& pools, const ComputePipelineCacheKey& key, Shader::Environment& env,
    PipelineStatistics* statistics, bool build_in_parallel) try {
    auto hash = key.Hash();
    if (device.HasBrokenCompute()) {
        LOG_ERROR(Render_Vulkan, "Skipping {:#016x}", hash);
        return nullptr;
    }

    LOG_DEBUG(Render_Vulkan, "{:#016x}", hash);

    Shader::Maxwell::Flow::CFG cfg{env, pools.flow_block, env.StartAddress()};

    // Dump it before error.
    if (Settings::values.dump_guest_shaders) {
        env.Dump(hash, key.unique_hash);
    }

    auto program{TranslateProgram(pools.inst, pools.block, env, cfg, host_info)};
    const VkDriverIdKHR driver_id = device.GetDriverID();
    const bool needs_shared_mem_clamp =
        driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY ||
        driver_id == VK_DRIVER_ID_ARM_PROPRIETARY;
    const u32 max_shared_memory = device.GetMaxComputeSharedMemorySize();
    if (needs_shared_mem_clamp && program.shared_memory_size > max_shared_memory) {
        LOG_WARNING(Render_Vulkan,
                    "Compute shader {:#016x} requests {}KB shared memory but device max is {}KB - clamping",
                    key.unique_hash,
                    program.shared_memory_size / 1024,
                    max_shared_memory / 1024);
        program.shared_memory_size = max_shared_memory;
    }
    program.info.uses_read_feedback =
        read_feedback && Shader::ReadFeedbackSlots(program.info) > 0;
    const std::vector<u32> code{EmitSPIRV(profile, program)};
    device.SaveShader(code);
    vk::ShaderModule spv_module{BuildShader(device, code)};
    if (ShaderCapture::Writer* const capture = ShaderCapture::Writer::Get()) {
        capture->Compute(ShaderCapture::Writer::HashBytes(&key, sizeof(key)),
                         program.info.uses_read_feedback,
                         ShaderCapture::Writer::HashBytes(code.data(), code.size() * sizeof(u32)));
    }

    // Text log + .spv dump. Same split as the graphics path.
    const bool should_log = GPU::Logging::IsActive();
    const bool should_dump = Settings::values.gpu_log_shader_dumps.GetValue();
    if (should_log || should_dump) {
        const std::string shader_name = std::format("shader_{:016x}_compute", key.unique_hash);
        if (should_log) {
            const std::string shader_info = std::format("SPIR-V size: {} bytes, hash: {:016x}",
                code.size() * sizeof(u32), key.unique_hash);
            GPU::Logging::GPULogger::GetInstance().LogShaderCompilation(shader_name, shader_info);
        }
        if (should_dump) {
            GPU::Logging::DumpSpirvShader(key.unique_hash,
                                          std::span<const u32>(code.data(), code.size()));
        }
    }

    if (device.HasDebuggingToolAttached()) {
        const auto name{std::format("Shader {:016x}", key.unique_hash)};
        spv_module.SetObjectNameEXT(name.c_str());
    }
    Common::ThreadWorker* const thread_worker{build_in_parallel ? &workers : nullptr};
    return std::make_unique<ComputePipeline>(device, scheduler, vulkan_pipeline_cache, descriptor_pool,
                                             guest_descriptor_queue, descriptor_buffer_ring,
                                             thread_worker, statistics,
                                             &shader_notify, program.info, std::move(spv_module),
                                             key.unique_hash);

} catch (const Shader::Exception& exception) {
    LOG_ERROR(Render_Vulkan, "{}", exception.what());
    return nullptr;
}

void PipelineCache::SerializeVulkanPipelineCache(const std::filesystem::path& filename,
                                                 const vk::PipelineCache& pipeline_cache,
                                                 u32 cache_version) try {
    std::ofstream file(filename, std::ios::binary);
    file.exceptions(std::ifstream::failbit);
    if (!file.is_open()) {
        LOG_ERROR(Common_Filesystem, "Failed to open Vulkan driver pipeline cache file {}",
                  Common::FS::PathToUTF8String(filename));
        return;
    }
    file.write(VULKAN_CACHE_MAGIC_NUMBER.data(), VULKAN_CACHE_MAGIC_NUMBER.size())
        .write(reinterpret_cast<const char*>(&cache_version), sizeof(cache_version));

    size_t cache_size = 0;
    std::vector<char> cache_data;
    if (pipeline_cache) {
        pipeline_cache.Read(&cache_size, nullptr);
        cache_data.resize(cache_size);
        pipeline_cache.Read(&cache_size, cache_data.data());
    }
    file.write(cache_data.data(), cache_size);

    LOG_INFO(Render_Vulkan, "Vulkan driver pipelines cached at: {}",
             Common::FS::PathToUTF8String(filename));

} catch (const std::ios_base::failure& e) {
    LOG_ERROR(Common_Filesystem, "{}", e.what());
    if (!Common::FS::RemoveFile(filename)) {
        LOG_ERROR(Common_Filesystem, "Failed to delete Vulkan driver pipeline cache file {}",
                  Common::FS::PathToUTF8String(filename));
    }
}

vk::PipelineCache PipelineCache::LoadVulkanPipelineCache(const std::filesystem::path& filename,
                                                         u32 expected_cache_version) {
    const auto create_pipeline_cache = [this](size_t data_size, const void* data) {
        VkPipelineCacheCreateInfo pipeline_cache_ci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .initialDataSize = data_size,
            .pInitialData = data};
        return device.GetLogical().CreatePipelineCache(pipeline_cache_ci);
    };
    try {
        std::ifstream file(filename, std::ios::binary | std::ios::ate);
        if (!file.is_open()) {
            return create_pipeline_cache(0, nullptr);
        }
        file.exceptions(std::ifstream::failbit);
        const auto end{file.tellg()};
        file.seekg(0, std::ios::beg);

        std::array<char, 8> magic_number;
        u32 cache_version;
        file.read(magic_number.data(), magic_number.size())
            .read(reinterpret_cast<char*>(&cache_version), sizeof(cache_version));
        if (magic_number != VULKAN_CACHE_MAGIC_NUMBER || cache_version != expected_cache_version) {
            file.close();
            if (Common::FS::RemoveFile(filename)) {
                if (magic_number != VULKAN_CACHE_MAGIC_NUMBER) {
                    LOG_ERROR(Common_Filesystem, "Invalid Vulkan driver pipeline cache file");
                }
                if (cache_version != expected_cache_version) {
                    LOG_INFO(Common_Filesystem, "Deleting old Vulkan driver pipeline cache");
                }
            } else {
                LOG_ERROR(Common_Filesystem,
                          "Invalid Vulkan pipeline cache file and failed to delete it in \"{}\"",
                          Common::FS::PathToUTF8String(filename));
            }
            return create_pipeline_cache(0, nullptr);
        }

        static constexpr size_t header_size = magic_number.size() + sizeof(cache_version);
        const size_t cache_size = static_cast<size_t>(end) - header_size;
        std::vector<char> cache_data(cache_size);
        file.read(cache_data.data(), cache_size);

        LOG_INFO(Render_Vulkan,
                 "Loaded Vulkan driver pipeline cache: ", Common::FS::PathToUTF8String(filename));

        return create_pipeline_cache(cache_size, cache_data.data());

    } catch (const std::ios_base::failure& e) {
        LOG_ERROR(Common_Filesystem, "{}", e.what());
        if (!Common::FS::RemoveFile(filename)) {
            LOG_ERROR(Common_Filesystem, "Failed to delete Vulkan driver pipeline cache file {}",
                      Common::FS::PathToUTF8String(filename));
        }

        return create_pipeline_cache(0, nullptr);
    }
}

} // namespace Vulkan
