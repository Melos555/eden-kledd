// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <cstdlib>
#include <deque>
#include <tuple>
#include <optional>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/shader_info.h"
#include "video_core/texture_cache/image_base.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {


/// One descriptor set shared by every draw (EDEN_GPU_TABLE=1): image arrays per kind the shader
/// recompiler can ask for, a sampler array, and the slot map, which takes a texture header
/// index to an image slot and a sampler header index to a sampler slot base.
///
/// Slots are written once: draws already recorded read descriptors when they execute (update
/// after bind), so a slot is never rewritten while work that may use it is pending. A change
/// gets a new slot; the old one is freed once the GPU has finished the work recorded until then.
class GpuTextureTable {
public:
    static constexpr u32 NUM_SLOTS = 4096;
    /// Texture types an array can have (not Buffer).
    static constexpr u32 NUM_DIMENSIONS = Shader::NUM_TEXTURE_TABLE_DIMENSIONS;
    /// Dimension x integer x depth x multisample.
    static constexpr u32 NUM_KINDS = Shader::NUM_TEXTURE_TABLE_KINDS;
    static constexpr u32 NUM_SAMPLER_CLASSES = 16;
    static constexpr u32 NUM_SAMPLER_SLOTS = 4096 * NUM_SAMPLER_CLASSES;
    static constexpr u32 SAMPLER_BINDING = Shader::TEXTURE_TABLE_SAMPLER_BINDING;
    static constexpr u32 MAP_BINDING = Shader::TEXTURE_TABLE_MAP_BINDING;
    static constexpr u32 NO_SLOT = ~0U;
    /// Header indices the slot map covers; larger ones read the null entries.
    static constexpr u32 MAX_MAP_INDEX = 0xffff;

    [[nodiscard]] static bool Supported(const Device& device);
    /// EDEN_GPU_TABLE: 2 (the default) makes shaders read eligible texture arrays through the
    /// table; 1 keeps the table beside today's descriptors (with EDEN_GPU_TABLE_VERIFY comparing
    /// them); 0 turns it off (for debugging).
    [[nodiscard]] static u32 RequestedMode() {
        const char* const value = std::getenv("EDEN_GPU_TABLE");
        return value == nullptr ? 2 : value[0] == '0' ? 0 : value[0] == '1' ? 1 : 2;
    }
    /// Whether shaders read eligible texture arrays through the table (Profile::gpu_texture_table).
    [[nodiscard]] static bool ShadersUseTable(const Device& device) {
        return RequestedMode() == 2 && Supported(device) &&
               device.GetMaxPushConstantsSize() >=
                   Shader::Backend::SPIRV::TEXTURE_TABLE_MAP_OFFSET + sizeof(u32);
    }

    /// The image kind of a texture descriptor; nullopt for texture buffers.
    [[nodiscard]] static std::optional<u32> Kind(Shader::TextureType type, bool is_integer,
                                                 bool is_depth, bool is_multisample);
    [[nodiscard]] static Shader::TextureType KindType(u32 kind) {
        return static_cast<Shader::TextureType>(kind % NUM_DIMENSIONS >=
                                                        static_cast<u32>(Shader::TextureType::Buffer)
                                                    ? kind % NUM_DIMENSIONS + 1
                                                    : kind % NUM_DIMENSIONS);
    }

    explicit GpuTextureTable(const Device& device, MemoryAllocator& allocator);

    [[nodiscard]] VkDescriptorSetLayout SetLayout() const noexcept {
        return *set_layout;
    }
    [[nodiscard]] VkDescriptorSet Set() const noexcept {
        return set;
    }
    /// The image slot of a slot map texture entry.
    [[nodiscard]] static u32 EntrySlot(u32 entry) noexcept {
        return entry & 0xffff;
    }

    /// For set 0 of pipelines whose stages have no other descriptors.
    [[nodiscard]] VkDescriptorSetLayout EmptySetLayout() const noexcept {
        return *empty_set_layout;
    }

    /// The slot map a channel's draws read: its entries (by texture and sampler header index)
    /// change as the texture cache resolves them, and a draw publishes the current state as a
    /// version (Publish), which stays unchanged while work recorded with it may run.
    void SetTextureEntry(size_t channel, u32 index, u32 entry);
    void SetSamplerEntry(size_t channel, u32 index, u32 base);
    [[nodiscard]] u32 TextureEntry(size_t channel, u32 index) const noexcept;
    /// The word offset of the version holding the channel's entries now, for work recorded
    /// before `tick` completes; nullopt when the map buffer is full (Collect, then retry).
    [[nodiscard]] std::optional<u32> Publish(size_t channel, u32 texture_limit, u32 sampler_limit,
                                             u32 null_texture, u32 null_sampler, u64 tick);

    /// A slot for an image view; NO_SLOT when all are taken. Its logical size starts at 0.
    [[nodiscard]] u32 AllocateImageSlot();
    /// Surface model: the logical size (width | height << 16) of the view in an image slot, when
    /// it is the top-left part of a larger image (TEXTURE_TABLE_LOGICAL_WORDS).
    /// A slot's size is fixed while it's allocated (a view's size; rescaling releases the view):
    /// written when it changes, i.e. once per allocation, never while earlier work reads it.
    void SetSlotLogicalSize(u32 slot, u32 size) noexcept {
        if (slot < Shader::Backend::SPIRV::TEXTURE_TABLE_LOGICAL_WORDS &&
            slot_logical_sizes[slot] != size) {
            slot_logical_sizes[slot] = size;
            map_words[slot] = size;
            FlushMap();
        }
    }
    /// Frees the slot once the GPU has finished the work recorded before `tick`.
    void FreeImageSlot(u32 slot, u64 tick);
    [[nodiscard]] u32 AllocateSamplerSlots();
    void FreeSamplerSlots(u32 base, u64 tick);
    /// Returns slots whose work has finished to the free lists.
    void Collect(u64 gpu_tick);

    /// `view` may be VK_NULL_HANDLE (null descriptor, where the device has them).
    /// `layout`: the feedback loop layout for slots of images rendered in it (one draw's).
    void WriteImage(u32 slot, u32 kind, VkImageView view,
                    VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL);
    void WriteSampler(u32 slot, VkSampler sampler);
    /// Whether the slot was written since it was allocated (a null view is a written value).
    [[nodiscard]] bool IsImageWritten(u32 slot, u32 kind) const noexcept {
        return image_written[kind][slot] != 0;
    }
    [[nodiscard]] bool IsSamplerWritten(u32 slot) const noexcept {
        return sampler_written[slot] != 0;
    }
    [[nodiscard]] VkImageView WrittenImage(u32 slot, u32 kind) const noexcept {
        return written_images[kind][slot];
    }
    [[nodiscard]] VkSampler WrittenSampler(u32 slot) const noexcept {
        return written_samplers[slot];
    }

    /// Kinds used by the pipelines built so far: a new slot is written for each of them.
    [[nodiscard]] const std::vector<u32>& UsedKinds() const noexcept {
        return used_kinds;
    }
    /// Returns true when the kind is new (the caller then writes the live slots for it).
    bool AddUsedKind(u32 kind);

    u64 slots_in_use = 0;   ///< diagnostics
    u64 slot_writes = 0;    ///< diagnostics: descriptors written
    u64 slot_failures = 0;  ///< diagnostics: allocations that found no free slot
    u64 map_versions = 0;   ///< diagnostics: slot map versions published
    u64 map_pages = 0;      ///< diagnostics: pages copied for them
    u64 map_words_in_use = 0; ///< diagnostics

private:
    struct MapMirror {
        std::vector<u32> entries[2]; ///< texture, sampler
        std::vector<u32> pages[2];   ///< word offset of each page's current copy, or NO_SLOT
        std::vector<u8> dirty[2];    ///< pages changed since their copy
        bool any_dirty = true;
        u32 version = NO_SLOT;
        std::array<u32, 4> header{}; ///< the limits and null entries of `version`
    };
    MapMirror& Mirror(size_t channel);
    void SetEntry(size_t channel, u32 which, u32 index, u32 value);
    /// A block of the map buffer of at least `words`; NO_SLOT when it is full.
    u32 AllocateMap(u32 words);
    void FreeMap(u32 offset, u32 words, u64 tick);
    static u32 SizeClass(u32 words);

    const Device& device;
    vk::DescriptorSetLayout empty_set_layout;
    vk::DescriptorSetLayout set_layout;
    vk::DescriptorPool pool;
    vk::DescriptorSets sets;
    VkDescriptorSet set{};
    vk::Buffer map_buffer;

    std::vector<u32> free_image_slots;
    std::vector<u32> free_sampler_slots;
    std::deque<std::pair<u64, u32>> pending_image_frees;
    std::deque<std::pair<u64, u32>> pending_sampler_frees;
    std::array<std::vector<VkImageView>, NUM_KINDS> written_images;
    std::array<std::vector<u8>, NUM_KINDS> image_written;
    std::vector<VkSampler> written_samplers;
    std::vector<u8> sampler_written;
    std::vector<u32> used_kinds;

    /// Makes CPU writes to the map visible (only needed without host-coherent memory).
    void FlushMap() const {
        if (!map_coherent) {
            map_buffer.Flush();
        }
    }

    u32* map_words = nullptr;
    bool map_coherent = true;
    /// CPU copy of the slots' logical sizes (TEXTURE_TABLE_LOGICAL_WORDS).
    std::array<u32, Shader::Backend::SPIRV::TEXTURE_TABLE_LOGICAL_WORDS> slot_logical_sizes{};
    u32 map_bump = Shader::Backend::SPIRV::TEXTURE_TABLE_LOGICAL_WORDS; ///< after the logical sizes
    std::vector<std::vector<u32>> map_free; ///< by size class
    std::deque<std::tuple<u64, u32, u32>> pending_map_frees; ///< tick, offset, size class
    std::vector<MapMirror> mirrors;
};

/// One host image per guest surface (EDEN_SURFACE_MODEL), stage 2: single 2D textures may be
/// bound as the top-left part of a larger image, their logical size in push constants
/// (Profile::surface_logical); through the GPU texture table, with the slots' logical sizes
/// (TEXTURE_TABLE_LOGICAL_WORDS). Not in its verification mode (EDEN_GPU_TABLE=1).
[[nodiscard]] inline bool SurfaceLogicalEnabled(const Device& device) {
    return VideoCommon::IsSurfaceModelRequested() &&
           device.GetMaxPushConstantsSize() >= Shader::Backend::SPIRV::SURFACE_LOGICAL_OFFSET +
                                                   Shader::Backend::SPIRV::SURFACE_LOGICAL_SIZE &&
           GpuTextureTable::RequestedMode() != 1;
}

} // namespace Vulkan
