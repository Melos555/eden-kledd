// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
#include "vulkan_test.h"
#include "video_core/host1x/ffmpeg.h"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vulkan/vulkan.h>

namespace {
void Check(VkResult result) {
  if (result != VK_SUCCESS)
    throw std::runtime_error("Vulkan result " + std::to_string(result));
}
struct Context {
  VkInstance instance{};
  VkPhysicalDevice physical{};
  VkDevice device{};
  VkQueue queue{};
  u32 family{};
  VkPhysicalDeviceMemoryProperties memory{};
  Context() {
    const VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO,
                                nullptr,
                                "VIC exactness harness",
                                1,
                                nullptr,
                                0,
                                VK_API_VERSION_1_1};
    VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    info.pApplicationInfo = &app;
    Check(vkCreateInstance(&info, nullptr, &instance));
    u32 count{};
    Check(vkEnumeratePhysicalDevices(instance, &count, nullptr));
    std::vector<VkPhysicalDevice> devices(count);
    Check(vkEnumeratePhysicalDevices(instance, &count, devices.data()));
    for (auto candidate : devices) {
      VkPhysicalDeviceFeatures features;
      vkGetPhysicalDeviceFeatures(candidate, &features);
      if (!features.shaderStorageImageWriteWithoutFormat)
        continue;
      u32 families{};
      vkGetPhysicalDeviceQueueFamilyProperties(candidate, &families, nullptr);
      std::vector<VkQueueFamilyProperties> properties(families);
      vkGetPhysicalDeviceQueueFamilyProperties(candidate, &families,
                                               properties.data());
      for (u32 i = 0; i < families; ++i) {
        if (properties[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
          physical = candidate;
          family = i;
          break;
        }
      }
      if (physical)
        break;
    }
    if (!physical)
      throw std::runtime_error(
          "No Vulkan compute device with unformatted storage writes");
    VkPhysicalDeviceProperties properties;
    vkGetPhysicalDeviceProperties(physical, &properties);
    std::cout << "VIC harness device: " << properties.deviceName << '\n';
    float priority = 1.0f;
    const VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                     nullptr,
                                     0,
                                     family,
                                     1,
                                     &priority};
    VkPhysicalDeviceFeatures features{};
    features.shaderStorageImageWriteWithoutFormat = true;
    VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    di.queueCreateInfoCount = 1;
    di.pQueueCreateInfos = &qi;
    di.pEnabledFeatures = &features;
    Check(vkCreateDevice(physical, &di, nullptr, &device));
    vkGetDeviceQueue(device, family, 0, &queue);
    vkGetPhysicalDeviceMemoryProperties(physical, &memory);
  }
  ~Context() {
    if (device) {
      vkDeviceWaitIdle(device);
      vkDestroyDevice(device, nullptr);
    }
    if (instance)
      vkDestroyInstance(instance, nullptr);
  }
  u32 Type(u32 bits, VkMemoryPropertyFlags flags) {
    for (u32 i = 0; i < memory.memoryTypeCount; ++i)
      if ((bits & (1u << i)) &&
          (memory.memoryTypes[i].propertyFlags & flags) == flags)
        return i;
    throw std::runtime_error("No compatible memory type");
  }
};
struct Buffer {
  Context &c;
  VkBuffer buffer{};
  VkDeviceMemory memory{};
  void *mapped{};
  Buffer(Context &context, size_t size, VkBufferUsageFlags usage) : c(context) {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = usage;
    Check(vkCreateBuffer(c.device, &bi, nullptr, &buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c.device, buffer, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex =
        c.Type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    Check(vkAllocateMemory(c.device, &ai, nullptr, &memory));
    Check(vkBindBufferMemory(c.device, buffer, memory, 0));
    Check(vkMapMemory(c.device, memory, 0, VK_WHOLE_SIZE, 0, &mapped));
  }
  ~Buffer() {
    if (mapped)
      vkUnmapMemory(c.device, memory);
    vkDestroyBuffer(c.device, buffer, nullptr);
    vkFreeMemory(c.device, memory, nullptr);
  }
};
struct Resources {
  Context &c;
  struct Plane {
    VkImage image{};
    VkDeviceMemory memory{};
    VkImageView view{};
  };
  std::vector<Plane> images;
  VkShaderModule shader{};
  VkDescriptorSetLayout set_layout{};
  VkPipelineLayout layout{};
  VkPipeline pipeline{};
  VkDescriptorPool descriptors{};
  VkCommandPool commands{};
  ~Resources() {
    vkDeviceWaitIdle(c.device);
    vkDestroyCommandPool(c.device, commands, nullptr);
    vkDestroyDescriptorPool(c.device, descriptors, nullptr);
    vkDestroyPipeline(c.device, pipeline, nullptr);
    vkDestroyPipelineLayout(c.device, layout, nullptr);
    vkDestroyDescriptorSetLayout(c.device, set_layout, nullptr);
    vkDestroyShaderModule(c.device, shader, nullptr);
    for (const auto &image : images) {
      vkDestroyImageView(c.device, image.view, nullptr);
      vkDestroyImage(c.device, image.image, nullptr);
      vkFreeMemory(c.device, image.memory, nullptr);
    }
  }
};
} // namespace
VicShaderResult RunVicShader(const std::string &path,
                             const Tegra::Host1x::VicGpuJob &job) {
  static Context c;
  const auto &p = job.params;
  const size_t output_capacity =
      (std::max)(size_t(p.width) * p.height * 8, job.initial_surface.size());
  size_t raw_capacity = std::max<size_t>(8, job.initial_slot.size());
  for (const auto &stage : job.stages) {
    raw_capacity = (std::max)(raw_capacity, size_t(stage.params.input_width) *
                                              stage.params.input_height * 8);
    if (stage.raw_read_pixels > raw_capacity / 8)
      throw std::runtime_error("Raw read exceeds retained allocation");
  }
  const size_t surface_size = output_capacity;
  Buffer surface(c, surface_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
  std::memset(surface.mapped, 0xa5, surface_size);
  if (!job.initial_surface.empty()) {
    std::memcpy(surface.mapped, job.initial_surface.data(),
                job.initial_surface.size());
  }
  Buffer raw_slot(c, raw_capacity, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
  std::memset(raw_slot.mapped, 0xa5, raw_capacity);
  if (!job.initial_slot.empty())
    std::memcpy(raw_slot.mapped, job.initial_slot.data(),
                job.initial_slot.size());
  std::vector<std::unique_ptr<Buffer>> inputs;
  for (const auto &slot : job.stages) {
    const auto &q = slot.read_params;
    const u32 end = ((q.planar & 1) ? q.v_offset : q.u_offset) +
                    q.uv_stride * ((q.input_height + 1) / 2);
    auto input = std::make_unique<Buffer>(c, (end + 3) & ~3U,
                                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    auto *bytes = static_cast<u8 *>(input->mapped);
    for (u32 plane = 0; plane < ((q.planar & 1) ? 3U : 2U); ++plane) {
      const u32 rows = plane ? (q.input_height + 1) / 2 : q.input_height;
      const u32 cols = plane ? q.uv_stride : q.y_stride;
      const u32 base = plane == 0 ? 0 : plane == 1 ? q.u_offset : q.v_offset;
      for (u32 y = 0; y < rows; ++y)
        std::memcpy(bytes + base + size_t(y) * cols,
                    slot.frame->GetPlane(plane) +
                        ptrdiff_t(y) * slot.frame->GetStride(plane),
                    cols);
    }
    inputs.push_back(std::move(input));
  }
  if (inputs.empty())
    inputs.push_back(
        std::make_unique<Buffer>(c, 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT));
  std::vector<size_t> output_offsets;
  size_t output_size = 0;
  for (const auto &target : job.targets) {
    output_size = (output_size + 3) & ~size_t(3);
    output_offsets.push_back(output_size);
    output_size += size_t(target.width) * target.height * target.components;
  }
  Buffer output(c, output_size, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  Resources r{c};
  for (const auto &target : job.targets) {
    r.images.emplace_back();
    auto &image = r.images.back();
    VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = target.components == 1   ? VK_FORMAT_R8_UNORM
                : target.components == 2 ? VK_FORMAT_R8G8_UNORM
                                         : VK_FORMAT_R8G8B8A8_UNORM;
    ii.extent = {target.width, target.height, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_OPTIMAL;
    ii.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    Check(vkCreateImage(c.device, &ii, nullptr, &image.image));
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(c.device, image.image, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = c.Type(req.memoryTypeBits, 0);
    Check(vkAllocateMemory(c.device, &ai, nullptr, &image.memory));
    Check(vkBindImageMemory(c.device, image.image, image.memory, 0));
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = image.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    vi.format = ii.format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    Check(vkCreateImageView(c.device, &vi, nullptr, &image.view));
  }
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  const auto bytes = file.tellg();
  if (bytes <= 0 || bytes % 4 != 0)
    throw std::runtime_error("Invalid shader file: " + path);
  std::vector<u32> code(size_t(bytes) / 4);
  file.seekg(0);
  file.read(reinterpret_cast<char *>(code.data()), bytes);
  VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  si.codeSize = size_t(bytes);
  si.pCode = code.data();
  Check(vkCreateShaderModule(c.device, &si, nullptr, &r.shader));
  VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT,
       nullptr},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT,
       nullptr},
      {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT,
       nullptr},
      {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT,
       nullptr}};
  VkDescriptorSetLayoutCreateInfo sl{
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  sl.bindingCount = 4;
  sl.pBindings = bindings;
  Check(vkCreateDescriptorSetLayout(c.device, &sl, nullptr, &r.set_layout));
  VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p)};
  VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  li.setLayoutCount = 1;
  li.pSetLayouts = &r.set_layout;
  li.pushConstantRangeCount = 1;
  li.pPushConstantRanges = &range;
  Check(vkCreatePipelineLayout(c.device, &li, nullptr, &r.layout));
  VkComputePipelineCreateInfo pi{
      VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  pi.layout = r.layout;
  pi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
              nullptr,
              0,
              VK_SHADER_STAGE_COMPUTE_BIT,
              r.shader,
              "main",
              nullptr};
  Check(vkCreateComputePipelines(c.device, VK_NULL_HANDLE, 1, &pi, nullptr,
                                 &r.pipeline));
  const u32 stages = u32(job.stages.size());
  const u32 count = stages * 2 + u32(job.targets.size());
  VkDescriptorPoolSize sizes[] = {
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, count * 3},
      {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, count}};
  VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dpi.maxSets = count;
  dpi.poolSizeCount = 2;
  dpi.pPoolSizes = sizes;
  Check(vkCreateDescriptorPool(c.device, &dpi, nullptr, &r.descriptors));
  std::vector<VkDescriptorSetLayout> layouts(count, r.set_layout);
  std::vector<VkDescriptorSet> sets(count);
  VkDescriptorSetAllocateInfo sa{
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  sa.descriptorPool = r.descriptors;
  sa.descriptorSetCount = count;
  sa.pSetLayouts = layouts.data();
  Check(vkAllocateDescriptorSets(c.device, &sa, sets.data()));
  for (u32 n = 0; n < count; ++n) {
    VkDescriptorBufferInfo buffer{
        inputs[std::min<size_t>(n / 2, inputs.size() - 1)]->buffer, 0,
        VK_WHOLE_SIZE};
    VkDescriptorBufferInfo state{surface.buffer, 0, surface_size};
    VkDescriptorImageInfo image{
        VK_NULL_HANDLE, r.images[n < stages * 2 ? 0 : n - stages * 2].view,
        VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorBufferInfo raw{raw_slot.buffer, 0, raw_capacity};
    VkWriteDescriptorSet writes[4]{};
    for (auto &w : writes) {
      w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      w.dstSet = sets[n];
      w.descriptorCount = 1;
    }
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[0].pBufferInfo = &buffer;
    writes[1].dstBinding = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[1].pImageInfo = &image;
    writes[2].dstBinding = 2;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[2].pBufferInfo = &state;
    writes[3].dstBinding = 5;
    writes[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[3].pBufferInfo = &raw;
    vkUpdateDescriptorSets(c.device, 4, writes, 0, nullptr);
  }
  VkCommandPoolCreateInfo ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  ci.queueFamilyIndex = c.family;
  Check(vkCreateCommandPool(c.device, &ci, nullptr, &r.commands));
  VkCommandBufferAllocateInfo ca{
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ca.commandPool = r.commands;
  ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ca.commandBufferCount = 1;
  VkCommandBuffer command;
  Check(vkAllocateCommandBuffers(c.device, &ca, &command));
  VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  Check(vkBeginCommandBuffer(command, &begin));
  VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  barrier.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
  barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  for (const auto &image : r.images) {
    barrier.image = image.image;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &barrier);
  }
  vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, r.pipeline);
  VkMemoryBarrier state_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  state_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  state_barrier.dstAccessMask =
      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  const auto dispatch = [&](u32 set, Tegra::Host1x::VicGpuParams q) {
    vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, r.layout,
                            0, 1, &sets[set], 0, nullptr);
    vkCmdPushConstants(command, r.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       sizeof(q), &q);
    if (q.work_width && q.work_height)
      vkCmdDispatch(command, (q.work_width + 7) / 8, (q.work_height + 7) / 8,
                    1);
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                         &state_barrier, 0, nullptr, 0, nullptr);
  };
  if (job.clear_surface) {
    auto clear = p;
    clear.flags = 512;
    clear.work_width = clear.width;
    clear.work_height = clear.height;
    dispatch(0, clear);
  }
  for (u32 n = 0; n < stages; ++n) {
    dispatch(n * 2, job.stages[n].read_params);
    dispatch(n * 2 + 1, job.stages[n].params);
  }
  for (u32 n = 0; n < job.targets.size(); ++n) {
    const auto &target = job.targets[n];
    auto pack = p;
    pack.flags |= 8;
    if (target.components == 1)
      pack.flags |= 16;
    if (target.components == 2)
      pack.flags |= 32 | (job.chroma_odd_rows ? 64 : 0);
    pack.work_width = target.width;
    pack.work_height = target.height;
    pack.input_height = job.targets[0].height;
    vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, r.layout,
                            0, 1, &sets[stages * 2 + n], 0, nullptr);
    vkCmdPushConstants(command, r.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       sizeof(pack), &pack);
    vkCmdDispatch(command, (target.width + 7) / 8, (target.height + 7) / 8, 1);
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barrier.image = r.images[n].image;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &barrier);
    VkBufferImageCopy copy{};
    copy.bufferOffset = output_offsets[n];
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageExtent = {target.width, target.height, 1};
    vkCmdCopyImageToBuffer(command, r.images[n].image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, output.buffer,
                           1, &copy);
  }
  VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  host.srcAccessMask =
      VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  vkCmdPipelineBarrier(
      command,
      VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0, nullptr, 0, nullptr);
  Check(vkEndCommandBuffer(command));
  VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &command;
  Check(vkQueueSubmit(c.queue, 1, &submit, VK_NULL_HANDLE));
  Check(vkQueueWaitIdle(c.queue));
  VicShaderResult result;
  result.surface.resize(output_capacity);
  result.slot.resize(raw_capacity);
  std::memcpy(result.slot.data(), raw_slot.mapped, raw_capacity);
  for (size_t n = 0; n < job.targets.size(); ++n) {
    const auto &target = job.targets[n];
    const auto *begin =
        static_cast<const u8 *>(output.mapped) + output_offsets[n];
    result.rgba.insert(result.rgba.end(), begin,
                       begin + size_t(target.width) * target.height *
                                   target.components);
  }
  std::memcpy(result.surface.data(), surface.mapped, output_capacity);
  return result;
}
