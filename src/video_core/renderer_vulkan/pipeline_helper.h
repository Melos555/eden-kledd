// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include <boost/container/small_vector.hpp>

#include "common/cityhash.h"
#include "common/settings.h"
#include "common/common_types.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/shader_info.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/surface.h"
#include "video_core/texture_cache/types.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/renderer_vulkan/vk_pipeline_library.h"

namespace Vulkan {

using Shader::Backend::SPIRV::NUM_TEXTURE_AND_IMAGE_SCALING_WORDS;
using Shader::Backend::SPIRV::MAX_TEXTURE_ARRAY_LIMITS;
using Shader::Backend::SPIRV::TEXTURE_ARRAY_LIMITS_OFFSET;
using Shader::Backend::SPIRV::TEXTURE_TABLE_MAP_OFFSET;

/// Texture array limits per graphics pipeline (Shader::Profile::max_texture_array_limits), as
/// many as the device's push constant space holds; EDEN_TEXTURE_ARRAY_LIMITS=0 turns them off.
[[nodiscard]] inline u32 MaxTextureArrayLimits(const Device& device) {
    static const bool disabled = [] {
        const char* const value = std::getenv("EDEN_TEXTURE_ARRAY_LIMITS");
        return value != nullptr && std::string_view{value} == "0";
    }();
    const u64 push_size{device.GetMaxPushConstantsSize()};
    if (disabled || push_size < TEXTURE_ARRAY_LIMITS_OFFSET + sizeof(u32)) {
        return 0;
    }
    return static_cast<u32>((std::min<u64>)(MAX_TEXTURE_ARRAY_LIMITS,
                                            (push_size - TEXTURE_ARRAY_LIMITS_OFFSET) / sizeof(u32)));
}

/// Where a draw's texture array limits go: one per limited array, in pipeline order
/// (Shader::Backend::SPIRV::TextureArrayLimitsEnabled).
struct TextureArrayLimits {
    /// Per limit slot: the last element written. nullptr: every element is written.
    const u32* last_written{};
    u32 count{};
    u32 next{}; ///< next slot, as stages are pushed in order
};

[[nodiscard]] inline std::optional<PixelFormat> PixelFormatFromImageFormat(
    Shader::ImageFormat format) {
    switch (format) {
    case Shader::ImageFormat::Typeless:
        return std::nullopt;
    case Shader::ImageFormat::R8_UINT:
        return PixelFormat::R8_UINT;
    case Shader::ImageFormat::R8_SINT:
        return PixelFormat::R8_SINT;
    case Shader::ImageFormat::R16_UINT:
        return PixelFormat::R16_UINT;
    case Shader::ImageFormat::R16_SINT:
        return PixelFormat::R16_SINT;
    case Shader::ImageFormat::R32_UINT:
        return PixelFormat::R32_UINT;
    case Shader::ImageFormat::R32G32_UINT:
        return PixelFormat::R32G32_UINT;
    case Shader::ImageFormat::R32G32B32A32_UINT:
        return PixelFormat::R32G32B32A32_UINT;
    }
    return std::nullopt;
}

[[nodiscard]] inline VkDeviceSize DescriptorSizeForType(const Device& device,
                                                        VkDescriptorType type) {
    const auto& props = device.DescriptorBufferProperties();
    const bool robust = device.IsRobustBufferAccessEnabled();
    switch (type) {
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
        return robust ? props.robustUniformBufferDescriptorSize : props.uniformBufferDescriptorSize;
    case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
        return robust ? props.robustStorageBufferDescriptorSize : props.storageBufferDescriptorSize;
    case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
        return robust ? props.robustUniformTexelBufferDescriptorSize
                      : props.uniformTexelBufferDescriptorSize;
    case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
        return robust ? props.robustStorageTexelBufferDescriptorSize
                      : props.storageTexelBufferDescriptorSize;
    case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
        return props.combinedImageSamplerDescriptorSize;
    case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
        return props.storageImageDescriptorSize;
    default:
        return 0;
    }
}

struct DescriptorBufferBinding {
    VkDescriptorType type;
    u32 count;
    VkDeviceSize offset;
    VkDeviceSize stride;
};

struct DescriptorBufferLayout {
    VkDeviceSize size{};
    boost::container::small_vector<DescriptorBufferBinding, 32> bindings;

    [[nodiscard]] bool Empty() const noexcept {
        return bindings.empty();
    }
};

inline void WriteDescriptorBuffer(const Device& device, const DescriptorBufferLayout& layout,
                                  const DescriptorUpdateEntry* payload, u8* host) {
    const vk::Device& dev = device.GetLogical();
    for (const DescriptorBufferBinding& binding : layout.bindings) {
        for (u32 index = 0; index < binding.count; ++index) {
            const DescriptorUpdateEntry& entry = *(payload++);
            const VkDescriptorAddressInfoEXT address_info{
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
                .pNext = nullptr,
                .address = entry.address.address,
                .range = entry.address.range,
                .format = entry.address.format,
            };
            VkDescriptorGetInfoEXT get_info{
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
                .pNext = nullptr,
                .type = binding.type,
                .data{},
            };
            switch (binding.type) {
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
                get_info.data.pUniformBuffer = &address_info;
                break;
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
                get_info.data.pStorageBuffer = &address_info;
                break;
            case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
                get_info.data.pUniformTexelBuffer = &address_info;
                break;
            case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
                get_info.data.pStorageTexelBuffer = &address_info;
                break;
            case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
                get_info.data.pCombinedImageSampler = &entry.image;
                break;
            case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
                get_info.data.pStorageImage = &entry.image;
                break;
            default:
                continue;
            }
            dev.GetDescriptorEXT(get_info, binding.stride,
                                 host + binding.offset + index * binding.stride);
        }
    }
}

/// Texture descriptors in the draw's descriptor set (GPU texture table arrays take none).
[[nodiscard]] inline u32 NumSetTextureDescriptors(const Shader::Info& info) {
    u32 num{};
    for (const auto& desc : info.texture_descriptors) {
        num += Shader::SetCount(desc);
    }
    return num;
}

/// Whether some texture array of the stage reads the GPU texture table.
[[nodiscard]] inline bool UsesTextureTable(const Shader::Info& info) {
    return std::ranges::any_of(info.texture_descriptors, &Shader::TextureDescriptor::gpu_table);
}

[[nodiscard]] inline u32 NumDescriptorEntries(const Shader::Info& info) {
    return Shader::NumDescriptors(info.constant_buffer_descriptors) +
           Shader::NumDescriptors(info.storage_buffers_descriptors) +
           Shader::NumDescriptors(info.texture_buffer_descriptors) +
           Shader::NumDescriptors(info.image_buffer_descriptors) +
           NumSetTextureDescriptors(info) +
           Shader::NumDescriptors(info.image_descriptors) + (info.uses_read_feedback ? 1U : 0U);
}

/// EDEN_PART_DESCRIPTOR_SETS=1 (development): every graphics pipeline's pre-rasterization stages
/// and fragment stage take their own descriptor sets (Shader::Backend::StartFragmentDescriptorPart;
/// CreatePartPipelineLayout), as pipelines built from libraries do (PipelineCache decides per
/// pipeline: UsesPartDescriptorSets).
[[nodiscard]] inline bool PartDescriptorSetsEnabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("EDEN_PART_DESCRIPTOR_SETS");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
}

class DescriptorLayoutBuilder {
public:
    DescriptorLayoutBuilder(const Device& device_) : device{&device_} {}

    bool CanUsePushDescriptor() const noexcept {
        if (!device->IsKhrPushDescriptorSupported() ||
            num_descriptors > device->MaxPushDescriptors()) {
            return false;
        }
        return !device->IsExtDescriptorBufferSupported() ||
               device->DescriptorBufferProperties().bufferlessPushDescriptors;
    }

    bool CanUseDescriptorBuffer() const noexcept {
        const auto& props = device->DescriptorBufferProperties();
        if (!device->IsExtDescriptorBufferSupported() || bindings.empty() ||
            !props.combinedImageSamplerDescriptorSingleArray) {
            return false;
        }
        return !props.bufferlessPushDescriptors || !CanUsePushDescriptor();
    }

    DescriptorBufferLayout MakeDescriptorBufferLayout(VkDescriptorSetLayout layout) const {
        DescriptorBufferLayout result;
        if (!layout) {
            return result;
        }
        const vk::Device& dev = device->GetLogical();
        result.size = dev.GetDescriptorSetLayoutSizeEXT(layout);
        result.bindings.reserve(bindings.size());
        for (const VkDescriptorSetLayoutBinding& entry : bindings) {
            result.bindings.push_back(DescriptorBufferBinding{
                .type = entry.descriptorType,
                .count = entry.descriptorCount,
                .offset = dev.GetDescriptorSetLayoutBindingOffsetEXT(layout, entry.binding),
                .stride = DescriptorSizeForType(*device, entry.descriptorType),
            });
        }
        return result;
    }

    vk::DescriptorSetLayout CreateDescriptorSetLayout(bool use_push_descriptor,
                                                      bool use_descriptor_buffer = false) const {
        if (bindings.empty()) {
            return nullptr;
        }
        VkDescriptorSetLayoutCreateFlags flags = 0;
        if (use_push_descriptor) {
            flags |= VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        }
        if (use_descriptor_buffer) {
            flags |= VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        }
        boost::container::small_vector<VkDescriptorBindingFlags, 32> binding_flags;
        VkDescriptorSetLayoutBindingFlagsCreateInfo binding_flags_ci{};
        const void* pnext = nullptr;
        if (!use_push_descriptor && device->IsDescriptorBindingPartiallyBoundSupported()) {
            binding_flags.assign(bindings.size(), VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT);
            binding_flags_ci = {
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
                .pNext = nullptr,
                .bindingCount = static_cast<u32>(binding_flags.size()),
                .pBindingFlags = binding_flags.data(),
            };
            pnext = &binding_flags_ci;
        }
        return device->GetLogical().CreateDescriptorSetLayout({
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .pNext = pnext,
            .flags = flags,
            .bindingCount = static_cast<u32>(bindings.size()),
            .pBindings = bindings.data(),
        });
    }

    /// `set`: the set the template pushes (push descriptors).
    vk::DescriptorUpdateTemplate CreateTemplate(VkDescriptorSetLayout descriptor_set_layout,
                                                VkPipelineLayout pipeline_layout,
                                                bool use_push_descriptor, u32 set = 0) const {
        return CreateTemplate(descriptor_set_layout, pipeline_layout, use_push_descriptor,
                              entries, set);
    }

    /// A template with other entries than the layout's (fewer elements of some arrays).
    vk::DescriptorUpdateTemplate CreateTemplate(
        VkDescriptorSetLayout descriptor_set_layout, VkPipelineLayout pipeline_layout,
        bool use_push_descriptor,
        std::span<const VkDescriptorUpdateTemplateEntry> template_entries, u32 set = 0) const {
        if (template_entries.empty()) {
            return nullptr;
        }
        const VkDescriptorUpdateTemplateType type =
            use_push_descriptor ? VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_PUSH_DESCRIPTORS_KHR
                                : VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET;
        return device->GetLogical().CreateDescriptorUpdateTemplate({
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .descriptorUpdateEntryCount = static_cast<u32>(template_entries.size()),
            .pDescriptorUpdateEntries = template_entries.data(),
            .templateType = type,
            .descriptorSetLayout = descriptor_set_layout,
            .pipelineBindPoint =
                is_compute ? VK_PIPELINE_BIND_POINT_COMPUTE : VK_PIPELINE_BIND_POINT_GRAPHICS,
            .pipelineLayout = pipeline_layout,
            .set = set,
        });
    }

    [[nodiscard]] std::span<const VkDescriptorUpdateTemplateEntry> Entries() const noexcept {
        return entries;
    }

    /// `texture_array_limits`: limits pushed after the rescaling and render area constants.
    /// `texture_table`: the GPU texture table's set layout (set 1) for pipelines reading it;
    /// `empty_layout` then stands in for set 0 when the stages have no other descriptors.
    /// The push constants of a pipeline layout (rescaling, render area, texture array limits,
    /// table map, surface model), one range for all stages.
    VkPushConstantRange PushConstantRange(u32 texture_array_limits, bool texture_table,
                                          bool surface_logical) const {
        using Shader::Backend::SPIRV::RenderAreaLayout;
        using Shader::Backend::SPIRV::RescalingLayout;
        const u32 size_offset = is_compute ? sizeof(RescalingLayout::down_factor) : 0u;
        return VkPushConstantRange{
            .stageFlags = static_cast<VkShaderStageFlags>(
                is_compute ? VK_SHADER_STAGE_COMPUTE_BIT : VK_SHADER_STAGE_ALL_GRAPHICS),
            .offset = 0,
            .size = surface_logical
                        ? Shader::Backend::SPIRV::SURFACE_LOGICAL_OFFSET +
                              Shader::Backend::SPIRV::SURFACE_LOGICAL_SIZE
                    : texture_table
                        ? TEXTURE_TABLE_MAP_OFFSET + static_cast<u32>(sizeof(u32))
                    : texture_array_limits > 0
                        ? TEXTURE_ARRAY_LIMITS_OFFSET +
                              texture_array_limits * static_cast<u32>(sizeof(u32))
                        : static_cast<u32>(sizeof(RescalingLayout)) - size_offset +
                              static_cast<u32>(sizeof(RenderAreaLayout)),
        };
    }

    vk::PipelineLayout CreatePipelineLayout(VkDescriptorSetLayout descriptor_set_layout,
                                            u32 texture_array_limits = 0,
                                            VkDescriptorSetLayout texture_table = VK_NULL_HANDLE,
                                            VkDescriptorSetLayout empty_layout = VK_NULL_HANDLE,
                                            bool surface_logical = false) const {
        const VkPushConstantRange range{
            PushConstantRange(texture_array_limits, texture_table != VK_NULL_HANDLE,
                              surface_logical)};
        const std::array<VkDescriptorSetLayout, 2> set_layouts{
            descriptor_set_layout ? descriptor_set_layout : empty_layout, texture_table};
        u32 set_count = texture_table ? 2U : descriptor_set_layout ? 1U : 0U;
        return device->GetLogical().CreatePipelineLayout({
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .setLayoutCount = set_count,
            .pSetLayouts = set_count > 0 ? set_layouts.data() : nullptr,
            .pushConstantRangeCount = 1,
            .pPushConstantRanges = &range,
        });
    }

    /// A graphics pipeline layout with a set per part (PartDescriptorSetsEnabled): set 0 the
    /// pre-rasterization stages', 1 the texture table, 2 the fragment stage's. Sets without
    /// descriptors take `empty_layout`. `texture_table` may be null (set 1 is empty then).
    /// `independent`: for pipeline libraries (VK_PIPELINE_LAYOUT_CREATE_INDEPENDENT_SETS_BIT_EXT),
    /// sets without descriptors stay null instead, as other parts' sets in a library's layout.
    vk::PipelineLayout CreatePartPipelineLayout(VkDescriptorSetLayout pre_rasterization,
                                                VkDescriptorSetLayout fragment,
                                                VkDescriptorSetLayout empty_layout,
                                                VkDescriptorSetLayout texture_table,
                                                u32 texture_array_limits,
                                                bool surface_logical,
                                                bool independent = false) const {
        // Libraries linked together need identical push constant ranges: all of them.
        (void)texture_array_limits;
        (void)surface_logical;
        const VkPushConstantRange range{
            .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
            .offset = 0,
            .size = static_cast<u32>((std::min<u64>)(Shader::Backend::SPIRV::SURFACE_LOGICAL_OFFSET +
                                                         Shader::Backend::SPIRV::SURFACE_LOGICAL_SIZE,
                                                     device->GetMaxPushConstantsSize())),
        };
        const VkDescriptorSetLayout missing{independent ? VK_NULL_HANDLE : empty_layout};
        const std::array<VkDescriptorSetLayout, 3> set_layouts{
            pre_rasterization ? pre_rasterization : missing,
            texture_table ? texture_table : missing,
            fragment ? fragment : missing,
        };
        return device->GetLogical().CreatePipelineLayout({
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .pNext = nullptr,
            .flags = independent ? VkPipelineLayoutCreateFlags{VK_PIPELINE_LAYOUT_CREATE_INDEPENDENT_SETS_BIT_EXT}
                                 : VkPipelineLayoutCreateFlags{},
            .setLayoutCount = static_cast<u32>(set_layouts.size()),
            .pSetLayouts = set_layouts.data(),
            .pushConstantRangeCount = 1,
            .pPushConstantRanges = &range,
        });
    }

    /// Bytes of descriptor payload the added descriptors take (DescriptorUpdateEntry each).
    [[nodiscard]] size_t PayloadBytes() const noexcept {
        return offset;
    }

    /// A hash of the set layout's bindings (numbers, types, counts, stages).
    [[nodiscard]] u64 BindingsHash() const noexcept {
        boost::container::small_vector<u32, 128> words;
        for (const VkDescriptorSetLayoutBinding& entry : bindings) {
            words.insert(words.end(), {entry.binding, static_cast<u32>(entry.descriptorType),
                                       entry.descriptorCount, entry.stageFlags});
        }
        return Common::CityHash64(reinterpret_cast<const char*>(words.data()),
                                  words.size() * sizeof(u32));
    }

    void Add(const Shader::Info& info, VkShaderStageFlags stage) {
        is_compute |= (stage & VK_SHADER_STAGE_COMPUTE_BIT) != 0;

        Add(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, stage, info.constant_buffer_descriptors);
        Add(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, stage, info.storage_buffers_descriptors);
        Add(VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, stage, info.texture_buffer_descriptors);
        Add(VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, stage, info.image_buffer_descriptors);
        Add(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, stage, info.texture_descriptors);
        Add(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, stage, info.image_descriptors);
        if (info.uses_read_feedback) {
            AddOne(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, stage);
        }
    }

private:
    void AddOne(VkDescriptorType type, VkShaderStageFlags stage) {
        struct One {
            u32 count;
        };
        const std::array<One, 1> one{{{1}}};
        Add(type, stage, one);
    }

    template <typename Descriptors>
    void Add(VkDescriptorType type, VkShaderStageFlags stage, const Descriptors& descriptors) {
        const size_t num{descriptors.size()};
        for (size_t i = 0; i < num; ++i) {
            if constexpr (requires { descriptors[i].gpu_table; }) {
                if (descriptors[i].gpu_table) {
                    continue;
                }
            }
            bindings.push_back({
                .binding = binding,
                .descriptorType = type,
                .descriptorCount = descriptors[i].count,
                .stageFlags = stage,
                .pImmutableSamplers = nullptr,
            });
            entries.push_back({
                .dstBinding = binding,
                .dstArrayElement = 0,
                .descriptorCount = descriptors[i].count,
                .descriptorType = type,
                .offset = offset,
                .stride = sizeof(DescriptorUpdateEntry),
            });
            ++binding;
            num_descriptors += descriptors[i].count;
            offset += sizeof(DescriptorUpdateEntry) * descriptors[i].count;
        }
    }

    const Device* device{};
    bool is_compute{};
    boost::container::small_vector<VkDescriptorSetLayoutBinding, 32> bindings;
    boost::container::small_vector<VkDescriptorUpdateTemplateEntry, 32> entries;
    u32 binding{};
    u32 num_descriptors{};
    size_t offset{};
};

class RescalingPushConstant {
public:
    explicit RescalingPushConstant() noexcept {}

    /// `logical`: the logical size (width | height << 16) of a texture bound as the top-left
    /// part of a larger image (surface model), 0 otherwise.
    void PushTexture(bool is_rescaled, u32 logical = 0) noexcept {
        *texture_ptr |= is_rescaled ? texture_bit : 0u;
        if (logical != 0) {
            using Shader::Backend::SPIRV::MAX_SURFACE_LOGICAL_TEXTURES;
            logical_words[texture_ptr - words.data()] |= texture_bit;
            texture_extents[(std::min)(num_texture_logical, MAX_SURFACE_LOGICAL_TEXTURES - 1)] =
                logical;
            ++num_texture_logical;
        }
        texture_bit <<= 1u;
        if (texture_bit == 0u) {
            texture_bit = 1u;
            ++texture_ptr;
        }
    }

    /// The surface model's push constants (SURFACE_LOGICAL_OFFSET): bits, then sizes in the
    /// shader's order (every texture's, of all stages, before every storage image's; stages push
    /// their textures and images in turn, so the two are collected apart).
    [[nodiscard]] std::array<u32, Shader::Backend::SPIRV::NUM_TEXTURE_AND_IMAGE_SCALING_WORDS +
                                      Shader::Backend::SPIRV::MAX_SURFACE_LOGICAL_TEXTURES>
    LogicalData() const noexcept {
        std::array<u32, Shader::Backend::SPIRV::NUM_TEXTURE_AND_IMAGE_SCALING_WORDS +
                            Shader::Backend::SPIRV::MAX_SURFACE_LOGICAL_TEXTURES>
            data{};
        using Shader::Backend::SPIRV::MAX_SURFACE_LOGICAL_TEXTURES;
        std::ranges::copy(logical_words, data.begin());
        u32 slot = Shader::Backend::SPIRV::NUM_TEXTURE_AND_IMAGE_SCALING_WORDS;
        const u32 end = slot + MAX_SURFACE_LOGICAL_TEXTURES;
        for (u32 i = 0; i < (std::min)(num_texture_logical, MAX_SURFACE_LOGICAL_TEXTURES) &&
                        slot < end;
             ++i) {
            data[slot++] = texture_extents[i];
        }
        for (u32 i = 0;
             i < (std::min)(num_image_logical, MAX_SURFACE_LOGICAL_TEXTURES) && slot < end; ++i) {
            data[slot++] = image_extents[i];
        }
        return data;
    }

    /// `logical`: as for PushTexture (a storage image bound as the top-left part of a larger
    /// image); pushed after all textures.
    void PushImage(bool is_rescaled, u32 logical = 0) noexcept {
        *image_ptr |= is_rescaled ? image_bit : 0u;
        if (logical != 0) {
            using Shader::Backend::SPIRV::MAX_SURFACE_LOGICAL_TEXTURES;
            logical_words[image_ptr - words.data()] |= image_bit;
            image_extents[(std::min)(num_image_logical, MAX_SURFACE_LOGICAL_TEXTURES - 1)] =
                logical;
            ++num_image_logical;
        }
        image_bit <<= 1u;
        if (image_bit == 0u) {
            image_bit = 1u;
            ++image_ptr;
        }
    }

    const std::array<u32, NUM_TEXTURE_AND_IMAGE_SCALING_WORDS>& Data() const noexcept {
        return words;
    }

private:
    std::array<u32, NUM_TEXTURE_AND_IMAGE_SCALING_WORDS> words{};
    std::array<u32, NUM_TEXTURE_AND_IMAGE_SCALING_WORDS> logical_words{};
    std::array<u32, Shader::Backend::SPIRV::MAX_SURFACE_LOGICAL_TEXTURES> texture_extents{};
    std::array<u32, Shader::Backend::SPIRV::MAX_SURFACE_LOGICAL_TEXTURES> image_extents{};
    u32 num_texture_logical{};
    u32 num_image_logical{};
    u32* texture_ptr{words.data()};
    u32* image_ptr{words.data() + Shader::Backend::SPIRV::NUM_TEXTURE_SCALING_WORDS};
    u32 texture_bit{1u};
    u32 image_bit{1u};
};

class RenderAreaPushConstant {
public:
    bool uses_render_area{};
    std::array<f32, 4> words{};
};

/// GPU texture table draws with read feedback: the texture header index each run of elements of
/// the stages' table arrays reads, in descriptor order (recorded as the draw touches the
/// handles, reported by PushImageDescriptors once the entries are resolved).
struct TableElementRuns {
    struct Run {
        u32 first;
        u32 end;
        u32 texture_index;
    };
    std::vector<Run> runs;
    std::vector<size_t> ends; ///< per table array: the end of its runs
    size_t next_array{};
    size_t next_run{};

    void Clear() noexcept {
        runs.clear();
        ends.clear();
        next_array = 0;
        next_run = 0;
    }
};

inline void PushImageDescriptors(TextureCache& texture_cache,
                                 GuestDescriptorQueue& guest_descriptor_queue,
                                 const Shader::Info& info, RescalingPushConstant& rescaling,
                                 const VideoCommon::SamplerId*& samplers,
                                 const VideoCommon::ImageViewInOut*& views,
                                 AttachmentSamples* attachment_samples = nullptr,
                                 bool* reports_reads = nullptr,
                                 TextureArrayLimits* array_limits = nullptr,
                                 TableElementRuns* table_runs = nullptr,
                                 ColorSamples* color_samples = nullptr) {
    const u32 num_texture_buffers = Shader::NumDescriptors(info.texture_buffer_descriptors);
    const u32 num_image_buffers = Shader::NumDescriptors(info.image_buffer_descriptors);
    views += num_texture_buffers;
    views += num_image_buffers;
    // Read feedback: views of texture arrays count as read once the GPU reports it, others now.
    // One list per thread, reused: no allocation per draw.
    thread_local std::vector<ReadFeedback::Run> feedback_runs;
    feedback_runs.clear();
    u32 feedback_slot{};
    bool last_reported{}; ///< the previous element's view got a run
    const auto view_levels = [](const VideoCommon::ImageViewBase& view, s32 num_levels) {
        u32 levels{};
        const s32 end = (std::min)(view.range.base.level + view.range.extent.levels, num_levels);
        for (s32 level = view.range.base.level; level < end; ++level) {
            levels |= 1U << level;
        }
        return levels;
    };
    // A run for the view's reads at slots [first, end) when they need reporting: only for
    // textures that can be exported (ASTC) and only for levels not read since the last write;
    // a report changes nothing for the rest. (A later write makes the reads count for nothing.)
    const auto add_run = [&](VideoCommon::ImageViewId image_view_id, u32 first, u32 end) {
        if (!image_view_id) {
            return false;
        }
        const auto& view = texture_cache.GetImageView(image_view_id);
        if (view.IsBuffer() || !view.image_id) {
            return false;
        }
        const auto& image = texture_cache.GetImage(view.image_id);
        const u32 levels = view_levels(view, image.info.resources.levels);
        if (!image.export_pending || !VideoCore::Surface::IsPixelFormatASTC(image.info.format) ||
            (image.levels_read_since_write & levels) == levels) {
            return false;
        }
        feedback_runs.push_back({
            .first = first,
            .end = end,
            .image = view.image_id,
            .image_serial = image.serial,
            .levels = levels,
        });
        return true;
    };
    const bool limits_enabled{array_limits != nullptr && array_limits->last_written != nullptr &&
                              !info.uses_render_area};
    for (const auto& desc : info.texture_descriptors) {
        if (desc.gpu_table) {
            // Read through the GPU texture table: its limit slot is the table's word, and its
            // elements' rescaling is in the slot map.
            if (limits_enabled && array_limits->next < array_limits->count) {
                ++array_limits->next;
            }
            rescaling.PushTexture(false);
            if (info.uses_read_feedback) {
                // Reported by the views the slot map holds for the handles the draw read.
                const size_t end{table_runs->ends[table_runs->next_array++]};
                VideoCommon::ImageViewId previous_id{};
                bool previous_reported{};
                for (; table_runs->next_run < end; ++table_runs->next_run) {
                    const TableElementRuns::Run& run{table_runs->runs[table_runs->next_run]};
                    const VideoCommon::ImageViewId id{
                        texture_cache.TableEntryView(run.texture_index)};
                    if (previous_id && id == previous_id) {
                        if (previous_reported && feedback_runs.back().end == feedback_slot + run.first) {
                            feedback_runs.back().end = feedback_slot + run.end;
                        }
                        continue;
                    }
                    previous_id = id;
                    previous_reported = add_run(id, feedback_slot + run.first,
                                                feedback_slot + run.end);
                }
                feedback_slot += desc.count;
            }
            continue;
        }
        const bool feedback = info.uses_read_feedback && desc.count > 1;
        // Elements after the draw's limit for the array are never accessed: not written.
        u32 write_count{desc.count};
        if (limits_enabled && desc.count > 1 && array_limits->next < array_limits->count) {
            write_count = array_limits->last_written[array_limits->next++] + 1;
        }
        bool is_rescaled{};
        u32 logical_extent{}; ///< surface model: a single texture bound as part of an image
        // Consecutive elements often repeat a view and sampler (array elements past the end of
        // their constant buffer), so the previous element's handles are reused for them.
        VideoCommon::ImageViewId last_view_id{};
        VideoCommon::SamplerId last_sampler_id{};
        VkImageView last_vk_image_view{};
        VkImage last_vk_image{};
        VkSampler last_vk_sampler{};
        bool has_last{};
        bool last_is_attachment_sample{};
        for (u32 index = 0; index < desc.count; ++index) {
            if (index == write_count) {
                const u32 skipped{desc.count - index};
                views += skipped;
                samplers += skipped;
                guest_descriptor_queue.Skip(skipped);
                break;
            }
            const VideoCommon::ImageViewInOut& view_in{*(views++)};
            const VideoCommon::ImageViewId image_view_id{view_in.id};
            const VideoCommon::SamplerId sampler_id{*(samplers++)};
            if (!feedback) {
                if (index == 0 || image_view_id != last_view_id) {
                    texture_cache.NoteSampled(image_view_id);
                }
            } else if (const u32 slot = feedback_slot + index; image_view_id) {
                if (index > 0 && image_view_id == last_view_id) {
                    // The previous element's view: it extends that element's run, if it has one.
                    if (last_reported && feedback_runs.back().end == slot) {
                        ++feedback_runs.back().end;
                    }
                } else {
                    last_reported = add_run(image_view_id, slot, slot + 1);
                }
            }
            if (has_last && image_view_id == last_view_id && sampler_id == last_sampler_id) {
                VkDescriptorImageInfo& descriptor =
                    guest_descriptor_queue.AddSampledImage(last_vk_image_view, last_vk_sampler);
                if (last_is_attachment_sample) {
                    attachment_samples->push_back(attachment_samples->back());
                    attachment_samples->back().descriptor = &descriptor;
                }
                if (color_samples) {
                    color_samples->push_back({&descriptor, last_vk_image});
                }
                continue;
            }
            ImageView& image_view{texture_cache.GetImageView(image_view_id)};
            VkImageView vk_image_view{image_view.Handle(desc.type)};
            if (vk_image_view == VK_NULL_HANDLE) {
                const VkImageView null_image_view{texture_cache.GetImageView(VideoCommon::NULL_IMAGE_VIEW_ID).Handle(desc.type)};
                if (null_image_view != VK_NULL_HANDLE) vk_image_view = null_image_view;
            }
            Sampler& sampler{texture_cache.GetSampler(sampler_id)};
            const VkSampler vk_sampler{sampler.HandleFor(image_view, desc.is_depth)};
            // GPU texture table verification: what the table holds for this element, when its
            // texture and sampler entries need no attention, must be what is written here.
            if (auto& runtime{texture_cache.GetRuntime()}; runtime.table_verify && desc.count > 1 &&
                                                       !view_in.copy_previous &&
                                                       texture_cache.TextureEntryReady(view_in.index) &&
                                                       texture_cache.SamplerEntryReady(view_in.sampler_index)) {
                // Stands in for G2's registration of kinds when pipelines are built.
                const std::optional<u32> kind = GpuTextureTable::Kind(
                    desc.type, desc.is_integer, desc.is_depth, desc.is_multisample);
                if (kind) {
                    runtime.TableAddKind(*kind, [&](VideoCommon::ImageViewId id) -> ImageView& {
                        return texture_cache.GetImageView(id);
                    });
                }
                const u32 sampler_slot = runtime.TableSamplerSlot(
                    sampler_id, sampler, image_view,
                    [&](VideoCommon::SamplerId id) -> Sampler& {
                        return texture_cache.GetSampler(id);
                    });
                runtime.TableVerify(texture_cache.TextureEntrySlot(view_in.index), kind,
                                    vk_image_view, sampler_slot, vk_sampler);
            }
            VkDescriptorImageInfo& descriptor =
                guest_descriptor_queue.AddSampledImage(vk_image_view, vk_sampler);
            if (color_samples) {
                color_samples->push_back({&descriptor, image_view.ImageHandle()});
            }
            // Depth-stencil views are recorded so draws that also write the attachment can be
            // given a copy (see TextureCacheRuntime::SnapshotAttachment).
            last_is_attachment_sample = attachment_samples && image_view.SampledAspectMask() != 0 &&
                                        (image_view.SampledAspectMask() &
                                         VK_IMAGE_ASPECT_COLOR_BIT) == 0;
            if (last_is_attachment_sample) {
                attachment_samples->push_back({
                    .descriptor = &descriptor,
                    .image_id = image_view.image_id,
                    .range = image_view.range,
                    .swizzle = image_view.Swizzle(),
                    .aspect = image_view.SampledAspectMask(),
                    .type = desc.type,
                });
            }
            const bool element_rescaled{texture_cache.IsRescaling(image_view)};
            is_rescaled |= element_rescaled;
            if (image_view.logical_size != 0 && desc.count == 1) {
                // Scaled with the image when it is (the shader compares it with the image's
                // size, as bound).
                u32 width = image_view.logical_size & 0xffff;
                u32 height = image_view.logical_size >> 16;
                if (element_rescaled) {
                    const auto& resolution = Settings::values.resolution_info;
                    width = resolution.ScaleUp(width);
                    // A 3D image is scaled in width only (Image::ScaleUp).
                    if (image_view.type != VideoCommon::ImageViewType::e3D) {
                        height = resolution.ScaleUp(height);
                    }
                }
                logical_extent = width | (height << 16);
            }
            last_view_id = image_view_id;
            last_sampler_id = sampler_id;
            last_vk_image_view = vk_image_view;
            last_vk_image = image_view.ImageHandle();
            last_vk_sampler = vk_sampler;
            has_last = true;
        }
        rescaling.PushTexture(is_rescaled, logical_extent);
        if (feedback) {
            feedback_slot += desc.count;
        }
    }
    for (const auto& desc : info.image_descriptors) {
        bool is_rescaled{};
        u32 logical_extent{}; ///< surface model: a single image bound as part of an image
        for (u32 index = 0; index < desc.count; ++index) {
            ImageView& image_view{texture_cache.GetImageView((views++)->id)};
            if (desc.is_written) {
                texture_cache.MarkModification(image_view.image_id,
                                               TextureCache::WriteSource::ShaderStore);
            }
            const VkImageView vk_image_view{image_view.StorageView(desc.type, desc.format)};
            guest_descriptor_queue.AddImage(vk_image_view);
            const bool element_rescaled{texture_cache.IsRescaling(image_view)};
            is_rescaled |= element_rescaled;
            if (image_view.logical_size != 0 && desc.count == 1) {
                u32 width = image_view.logical_size & 0xffff;
                u32 height = image_view.logical_size >> 16;
                if (element_rescaled) {
                    const auto& resolution = Settings::values.resolution_info;
                    width = resolution.ScaleUp(width);
                    // A 3D image is scaled in width only (Image::ScaleUp).
                    if (image_view.type != VideoCommon::ImageViewType::e3D) {
                        height = resolution.ScaleUp(height);
                    }
                }
                logical_extent = width | (height << 16);
            }
        }
        rescaling.PushImage(is_rescaled, logical_extent);
    }
    if (info.uses_read_feedback) {
        ReadFeedback* const feedback = texture_cache.GetRuntime().GetReadFeedback();
        const u64 seq = texture_cache.NextAccessSeq();
        std::optional<ReadFeedback::Slice> slice;
        if (feedback_runs.empty()) {
            // Nothing this stage reads needs reporting: its stores go to the sink (and draws use
            // shaders without them where the pipeline has such a variant).
            slice = feedback->Sink(feedback_slot);
        } else {
            if (reports_reads) {
                *reports_reads = true;
            }
            slice = feedback->Allocate(feedback_slot, seq, texture_cache.LastWriteSeq(),
                                       feedback_runs);
        }
        if (!slice) {
            // No room (or no slots yet, before the first frame boundary): this draw doesn't
            // report, so its views stay unconfirmed until a later draw that reads them does.
            // Rendering never waits for room.
            slice = feedback->Sink(feedback_slot);
        }
        guest_descriptor_queue.AddBuffer(slice->buffer, slice->address, slice->offset,
                                         slice->size);
    }
}

} // namespace Vulkan
