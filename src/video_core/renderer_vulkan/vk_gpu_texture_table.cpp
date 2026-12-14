// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cstring>
#include <numeric>

#include "common/logging.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "video_core/renderer_vulkan/vk_gpu_texture_table.h"
#include "video_core/vulkan_common/vulkan_device.h"

namespace Vulkan {
namespace {
constexpr VkDeviceSize MAP_BUFFER_SIZE = 4ULL << 20;
constexpr VkShaderStageFlags STAGES = VK_SHADER_STAGE_ALL_GRAPHICS;
} // Anonymous namespace

bool GpuTextureTable::Supported(const Device& device) {
    return device.IsGpuTextureTableSupported(NUM_SLOTS * NUM_KINDS, NUM_SAMPLER_SLOTS);
}

std::optional<u32> GpuTextureTable::Kind(Shader::TextureType type, bool is_integer, bool is_depth,
                                         bool is_multisample) {
    const u32 raw = static_cast<u32>(type);
    if (type == Shader::TextureType::Buffer || raw >= Shader::NUM_TEXTURE_TYPES) {
        return std::nullopt;
    }
    return Shader::TextureTableKind(type, is_integer, is_depth, is_multisample);
}

GpuTextureTable::GpuTextureTable(const Device& device_, MemoryAllocator& allocator)
    : device{device_} {
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    std::vector<VkDescriptorBindingFlags> binding_flags;
    constexpr VkDescriptorBindingFlags array_flags =
        VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
        VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT |
        VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
    for (u32 kind = 0; kind < NUM_KINDS; ++kind) {
        bindings.push_back({
            .binding = kind,
            .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            .descriptorCount = NUM_SLOTS,
            .stageFlags = STAGES,
            .pImmutableSamplers = nullptr,
        });
        binding_flags.push_back(array_flags);
    }
    bindings.push_back({
        .binding = SAMPLER_BINDING,
        .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
        .descriptorCount = NUM_SAMPLER_SLOTS,
        .stageFlags = STAGES,
        .pImmutableSamplers = nullptr,
    });
    binding_flags.push_back(array_flags);
    // Written once, when the set is made.
    bindings.push_back({
        .binding = MAP_BINDING,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
        .stageFlags = STAGES,
        .pImmutableSamplers = nullptr,
    });
    binding_flags.push_back(0);

    const VkDescriptorSetLayoutBindingFlagsCreateInfo flags_ci{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
        .pNext = nullptr,
        .bindingCount = static_cast<u32>(binding_flags.size()),
        .pBindingFlags = binding_flags.data(),
    };
    set_layout = device.GetLogical().CreateDescriptorSetLayout({
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .pNext = &flags_ci,
        .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
        .bindingCount = static_cast<u32>(bindings.size()),
        .pBindings = bindings.data(),
    });

    const std::array<VkDescriptorPoolSize, 3> pool_sizes{{
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, NUM_SLOTS * NUM_KINDS},
        {VK_DESCRIPTOR_TYPE_SAMPLER, NUM_SAMPLER_SLOTS},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
    }};
    pool = device.GetLogical().CreateDescriptorPool({
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .pNext = nullptr,
        .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT |
                 VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
        .maxSets = 1,
        .poolSizeCount = static_cast<u32>(pool_sizes.size()),
        .pPoolSizes = pool_sizes.data(),
    });
    empty_set_layout = device.GetLogical().CreateDescriptorSetLayout({
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .bindingCount = 0,
        .pBindings = nullptr,
    });
    const VkDescriptorSetLayout layout_handle = *set_layout;
    sets = pool.Allocate({
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .pNext = nullptr,
        .descriptorPool = *pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &layout_handle,
    });
    set = sets[0];

    // Written by the CPU while the GPU reads published versions: host-coherent memory (else every
    // write is flushed, FlushMap).
    map_buffer = allocator.CreateCoherentBuffer(
        {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .size = MAP_BUFFER_SIZE,
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
        },
        MemoryUsage::Upload);
    const VkDescriptorBufferInfo map_info{
        .buffer = *map_buffer,
        .offset = 0,
        .range = MAP_BUFFER_SIZE,
    };
    const VkWriteDescriptorSet map_write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .pNext = nullptr,
        .dstSet = set,
        .dstBinding = MAP_BINDING,
        .dstArrayElement = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pImageInfo = nullptr,
        .pBufferInfo = &map_info,
        .pTexelBufferView = nullptr,
    };
    device.GetLogical().UpdateDescriptorSets(map_write, {});
    map_coherent = map_buffer.IsHostCoherent();
    map_words = reinterpret_cast<u32*>(map_buffer.Mapped().data());

    free_image_slots.resize(NUM_SLOTS);
    std::iota(free_image_slots.rbegin(), free_image_slots.rend(), 0U);
    free_sampler_slots.resize(NUM_SAMPLER_SLOTS / NUM_SAMPLER_CLASSES);
    std::iota(free_sampler_slots.rbegin(), free_sampler_slots.rend(), 0U);
    for (u32 i = 0; i < free_sampler_slots.size(); ++i) {
        free_sampler_slots[i] *= NUM_SAMPLER_CLASSES;
    }
    for (u32 kind = 0; kind < NUM_KINDS; ++kind) {
        written_images[kind].assign(NUM_SLOTS, VK_NULL_HANDLE);
        image_written[kind].assign(NUM_SLOTS, 0);
    }
    written_samplers.assign(NUM_SAMPLER_SLOTS, VK_NULL_HANDLE);
    sampler_written.assign(NUM_SAMPLER_SLOTS, 0);
    LOG_INFO(Render_Vulkan,
             "GPU texture table: {} image slots x {} kinds, {} sampler slots, {} MiB slot map",
             NUM_SLOTS, NUM_KINDS, NUM_SAMPLER_SLOTS, MAP_BUFFER_SIZE >> 20);
}

u32 GpuTextureTable::AllocateImageSlot() {
    if (free_image_slots.empty()) {
        ++slot_failures;
        return NO_SLOT;
    }
    const u32 slot = free_image_slots.back();
    free_image_slots.pop_back();
    ++slots_in_use;
    SetSlotLogicalSize(slot, 0);
    return slot;
}

void GpuTextureTable::FreeImageSlot(u32 slot, u64 tick) {
    pending_image_frees.emplace_back(tick, slot);
}

u32 GpuTextureTable::AllocateSamplerSlots() {
    if (free_sampler_slots.empty()) {
        ++slot_failures;
        return NO_SLOT;
    }
    const u32 base = free_sampler_slots.back();
    free_sampler_slots.pop_back();
    return base;
}

void GpuTextureTable::FreeSamplerSlots(u32 base, u64 tick) {
    pending_sampler_frees.emplace_back(tick, base);
}

void GpuTextureTable::Collect(u64 gpu_tick) {
    while (!pending_image_frees.empty() && pending_image_frees.front().first <= gpu_tick) {
        const u32 slot = pending_image_frees.front().second;
        pending_image_frees.pop_front();
        for (u32 kind = 0; kind < NUM_KINDS; ++kind) {
            written_images[kind][slot] = VK_NULL_HANDLE;
            image_written[kind][slot] = 0;
        }
        free_image_slots.push_back(slot);
        --slots_in_use;
    }
    while (!pending_map_frees.empty() && std::get<0>(pending_map_frees.front()) <= gpu_tick) {
        const auto [tick, offset, size_class] = pending_map_frees.front();
        pending_map_frees.pop_front();
        map_free[size_class].push_back(offset);
        map_words_in_use -= 64U << size_class;
    }
    while (!pending_sampler_frees.empty() && pending_sampler_frees.front().first <= gpu_tick) {
        const u32 base = pending_sampler_frees.front().second;
        pending_sampler_frees.pop_front();
        std::fill_n(written_samplers.begin() + base, NUM_SAMPLER_CLASSES, VK_NULL_HANDLE);
        std::fill_n(sampler_written.begin() + base, NUM_SAMPLER_CLASSES, u8{0});
        free_sampler_slots.push_back(base);
    }
}

void GpuTextureTable::WriteImage(u32 slot, u32 kind, VkImageView view, VkImageLayout layout) {
    const VkDescriptorImageInfo info{
        .sampler = VK_NULL_HANDLE,
        .imageView = view,
        .imageLayout = layout,
    };
    const VkWriteDescriptorSet write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .pNext = nullptr,
        .dstSet = set,
        .dstBinding = kind,
        .dstArrayElement = slot,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        .pImageInfo = &info,
        .pBufferInfo = nullptr,
        .pTexelBufferView = nullptr,
    };
    device.GetLogical().UpdateDescriptorSets(write, {});
    written_images[kind][slot] = view;
    image_written[kind][slot] = 1;
    ++slot_writes;
}

void GpuTextureTable::WriteSampler(u32 slot, VkSampler sampler) {
    const VkDescriptorImageInfo info{
        .sampler = sampler,
        .imageView = VK_NULL_HANDLE,
        .imageLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    const VkWriteDescriptorSet write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .pNext = nullptr,
        .dstSet = set,
        .dstBinding = SAMPLER_BINDING,
        .dstArrayElement = slot,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
        .pImageInfo = &info,
        .pBufferInfo = nullptr,
        .pTexelBufferView = nullptr,
    };
    device.GetLogical().UpdateDescriptorSets(write, {});
    written_samplers[slot] = sampler;
    sampler_written[slot] = 1;
    ++slot_writes;
}

bool GpuTextureTable::AddUsedKind(u32 kind) {
    if (std::ranges::find(used_kinds, kind) != used_kinds.end()) {
        return false;
    }
    used_kinds.push_back(kind);
    return true;
}

u32 GpuTextureTable::SizeClass(u32 words) {
    u32 size_class = 0;
    while ((64U << size_class) < words) {
        ++size_class;
    }
    return size_class;
}

u32 GpuTextureTable::AllocateMap(u32 words) {
    const u32 size_class = SizeClass(words);
    if (map_free.size() <= size_class) {
        map_free.resize(size_class + 1);
    }
    u32 offset;
    if (!map_free[size_class].empty()) {
        offset = map_free[size_class].back();
        map_free[size_class].pop_back();
    } else {
        const u32 size = 64U << size_class;
        if (map_bump + size > MAP_BUFFER_SIZE / sizeof(u32)) {
            return NO_SLOT;
        }
        offset = map_bump;
        map_bump += size;
    }
    map_words_in_use += 64U << size_class;
    return offset;
}

void GpuTextureTable::FreeMap(u32 offset, u32 words, u64 tick) {
    pending_map_frees.emplace_back(tick, offset, SizeClass(words));
}

GpuTextureTable::MapMirror& GpuTextureTable::Mirror(size_t channel) {
    if (mirrors.size() <= channel) {
        mirrors.resize(channel + 1);
    }
    return mirrors[channel];
}

void GpuTextureTable::SetEntry(size_t channel, u32 which, u32 index, u32 value) {
    if (index > MAX_MAP_INDEX) {
        return;
    }
    MapMirror& mirror = Mirror(channel);
    std::vector<u32>& entries = mirror.entries[which];
    if (entries.size() <= index) {
        // Whole pages, so a page copy reads only entries that exist.
        const size_t size = (index / Shader::Backend::SPIRV::TEXTURE_TABLE_PAGE_SIZE + 1) *
                            Shader::Backend::SPIRV::TEXTURE_TABLE_PAGE_SIZE;
        entries.resize(size, 0);
        mirror.pages[which].resize(size / Shader::Backend::SPIRV::TEXTURE_TABLE_PAGE_SIZE, NO_SLOT);
        mirror.dirty[which].resize(size / Shader::Backend::SPIRV::TEXTURE_TABLE_PAGE_SIZE, 1);
        mirror.any_dirty = true;
    }
    if (entries[index] == value) {
        return;
    }
    entries[index] = value;
    mirror.dirty[which][index >> Shader::Backend::SPIRV::TEXTURE_TABLE_PAGE_SHIFT] = 1;
    mirror.any_dirty = true;
}

void GpuTextureTable::SetTextureEntry(size_t channel, u32 index, u32 entry) {
    SetEntry(channel, 0, index, entry);
}

void GpuTextureTable::SetSamplerEntry(size_t channel, u32 index, u32 base) {
    SetEntry(channel, 1, index, base);
}

u32 GpuTextureTable::TextureEntry(size_t channel, u32 index) const noexcept {
    if (channel >= mirrors.size() || index >= mirrors[channel].entries[0].size()) {
        return 0;
    }
    return mirrors[channel].entries[0][index];
}

std::optional<u32> GpuTextureTable::Publish(size_t channel, u32 texture_limit, u32 sampler_limit,
                                            u32 null_texture, u32 null_sampler, u64 tick) {
    using namespace Shader::Backend::SPIRV;
    MapMirror& mirror = Mirror(channel);
    texture_limit = (std::min)(texture_limit, MAX_MAP_INDEX);
    sampler_limit = (std::min)(sampler_limit, MAX_MAP_INDEX);
    const std::array<u32, 4> header{texture_limit, sampler_limit, null_texture, null_sampler};
    if (!mirror.any_dirty && mirror.version != NO_SLOT && mirror.header == header) {
        return mirror.version;
    }
    // Pages up to the limits; entries never set read 0 (they are resolved before a draw can
    // read them).
    const std::array<u32, 2> limits{texture_limit, sampler_limit};
    std::array<u32, 2> num_pages{};
    for (u32 which = 0; which < 2; ++which) {
        num_pages[which] = limits[which] / TEXTURE_TABLE_PAGE_SIZE + 1;
        const u32 index = num_pages[which] * TEXTURE_TABLE_PAGE_SIZE - 1;
        if (mirror.entries[which].size() <= index) {
            SetEntry(channel, which, index, 0);
        }
    }
    const u32 directory_words = TEXTURE_TABLE_MAP_TEXTURE_DIRECTORY + num_pages[0] + num_pages[1];
    const u32 directory = AllocateMap(directory_words);
    if (directory == NO_SLOT) {
        return std::nullopt;
    }
    u32* const words = map_words;
    for (u32 which = 0; which < 2; ++which) {
        for (u32 page = 0; page < num_pages[which]; ++page) {
            u32& page_offset = mirror.pages[which][page];
            if (page_offset != NO_SLOT && !mirror.dirty[which][page]) {
                continue;
            }
            const u32 copy = AllocateMap(TEXTURE_TABLE_PAGE_SIZE);
            if (copy == NO_SLOT) {
                FreeMap(directory, directory_words, 0);
                return std::nullopt;
            }
            std::memcpy(words + copy, mirror.entries[which].data() + page * TEXTURE_TABLE_PAGE_SIZE,
                        TEXTURE_TABLE_PAGE_SIZE * sizeof(u32));
            if (page_offset != NO_SLOT) {
                // Versions recorded so far may read it.
                FreeMap(page_offset, TEXTURE_TABLE_PAGE_SIZE, tick);
            }
            page_offset = copy;
            mirror.dirty[which][page] = 0;
            ++map_pages;
        }
    }
    u32* const dir = words + directory;
    dir[TEXTURE_TABLE_MAP_TEXTURE_LIMIT] = texture_limit;
    dir[TEXTURE_TABLE_MAP_SAMPLER_LIMIT] = sampler_limit;
    dir[TEXTURE_TABLE_MAP_NULL_TEXTURE] = null_texture;
    dir[TEXTURE_TABLE_MAP_NULL_SAMPLER] = null_sampler;
    dir[TEXTURE_TABLE_MAP_SAMPLER_DIRECTORY] = TEXTURE_TABLE_MAP_TEXTURE_DIRECTORY + num_pages[0];
    std::memcpy(dir + TEXTURE_TABLE_MAP_TEXTURE_DIRECTORY, mirror.pages[0].data(),
                num_pages[0] * sizeof(u32));
    std::memcpy(dir + TEXTURE_TABLE_MAP_TEXTURE_DIRECTORY + num_pages[0], mirror.pages[1].data(),
                num_pages[1] * sizeof(u32));
    if (mirror.version != NO_SLOT) {
        const u32 old_words = map_words[mirror.version + TEXTURE_TABLE_MAP_SAMPLER_DIRECTORY] +
                              map_words[mirror.version + TEXTURE_TABLE_MAP_SAMPLER_LIMIT] /
                                  TEXTURE_TABLE_PAGE_SIZE +
                              1;
        FreeMap(mirror.version, old_words, tick);
    }
    mirror.version = directory;
    mirror.header = header;
    mirror.any_dirty = false;
    ++map_versions;
    FlushMap();
    return directory;
}

} // namespace Vulkan
