// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <memory>
#include <mutex>
#include <chrono>
#include <thread>
#include <utility>

#include <format>

#include "video_core/renderer_vulkan/vk_query_cache.h"

#include "common/watchdog.h"
#include "common/settings.h"
#include "common/thread.h"
#include "video_core/gpu_logging/gpu_logging.h"
#include "video_core/renderer_vulkan/vk_command_pool.h"
#include "video_core/renderer_vulkan/vk_graphics_pipeline.h"
#include "video_core/renderer_vulkan/vk_master_semaphore.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_state_tracker.h"
#include "video_core/frame_diag.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

void Scheduler::CommandChunk::ExecuteAll(vk::CommandBuffer cmdbuf,
                                         vk::CommandBuffer upload_cmdbuf) {
    auto command = first;
    while (command != nullptr) {
        auto next = command->GetNext();
        command->Execute(cmdbuf, upload_cmdbuf);
        command->~Command();
        command = next;
    }
    submit = false;
    command_offset = 0;
    first = nullptr;
    last = nullptr;
}

Scheduler::Scheduler(const Device& device_, StateTracker& state_tracker_)
    : device{device_}, state_tracker{state_tracker_},
      master_semaphore{std::make_unique<MasterSemaphore>(device)},
      command_pool{std::make_unique<CommandPool>(*master_semaphore, device)} {

    AcquireNewChunk();
    AllocateWorkerCommandBuffer();
    worker_thread = std::jthread([this](std::stop_token token) { WorkerThread(token); });
    GpuTimingStart();
    watchdog_state = Common::Watchdog::AddState("Vulkan scheduler", [this] {
        std::string queue = "busy";
        if (std::unique_lock lock{queue_mutex, std::try_to_lock}; lock) {
            queue = std::to_string(work_queue.size());
        }
        master_semaphore->Refresh(); // reads the timeline semaphore
        return std::format("tick {} recorded, GPU done up to {}, worker queue {}",
                           master_semaphore->CurrentTick(), master_semaphore->KnownGpuTick(),
                           queue);
    });
}

Scheduler::~Scheduler() {
    Common::Watchdog::RemoveState(watchdog_state);
}

u64 Scheduler::Flush(VkSemaphore signal_semaphore, VkSemaphore wait_semaphore) {
    // When flushing, we only send data to the worker thread; no waiting is necessary.
    const u64 signal_value = SubmitExecution(signal_semaphore, wait_semaphore);
    AllocateNewContext();
    return signal_value;
}

void Scheduler::Finish(VkSemaphore signal_semaphore, VkSemaphore wait_semaphore) {
    // When finishing, we need to wait for the submission to have executed on the device.
    const u64 presubmit_tick = CurrentTick();
    SubmitExecution(signal_semaphore, wait_semaphore);
    Wait(presubmit_tick);
    AllocateNewContext();
}

void Scheduler::WaitWorker() {
    DispatchWork();

    // Ensure the queue is drained.
    {
        std::unique_lock ql{queue_mutex};
        event_cv.wait(ql, [this] { return work_queue.empty(); });
    }

    // Now wait for execution to finish.
    std::scoped_lock el{execution_mutex};
}

void Scheduler::RunApart(const std::function<void(vk::CommandBuffer)>& record) {
    // Every submission requested so far reaches the queue: the worker submits in order and
    // records the work since the last submission into the current command buffer, unsubmitted.
    WaitWorker();
    std::scoped_lock lock{apart_mutex};
    const vk::Device& dev = device.GetLogical();
    if (!apart) {
        ApartContext context;
        context.pool = dev.CreateCommandPool({
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .pNext = nullptr,
            .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT |
                     VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            .queueFamilyIndex = device.GetGraphicsFamily(),
        });
        context.buffers = context.pool.Allocate(1, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
        context.fence = dev.CreateFence({
            .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
        });
        apart.emplace(std::move(context));
    }
    const vk::CommandBuffer cmdbuf{apart->buffers[0], device.GetDispatchLoader()};
    cmdbuf.Begin({
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .pNext = nullptr,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        .pInheritanceInfo = nullptr,
    });
    record(cmdbuf);
    cmdbuf.End();
    const VkSubmitInfo submit_info{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .pNext = nullptr,
        .waitSemaphoreCount = 0,
        .pWaitSemaphores = nullptr,
        .pWaitDstStageMask = nullptr,
        .commandBufferCount = 1,
        .pCommandBuffers = cmdbuf.address(),
        .signalSemaphoreCount = 0,
        .pSignalSemaphores = nullptr,
    };
    apart->fence.Reset();
    VkResult result;
    {
        std::scoped_lock submit_lock{submit_mutex};
        result = device.GetGraphicsQueue().Submit(submit_info, *apart->fence);
    }
    if (result == VK_SUCCESS) {
        result = apart->fence.Wait();
    }
    if (result == VK_ERROR_DEVICE_LOST) {
        device.ReportLoss();
    }
    vk::Check(result);
}

void Scheduler::DispatchWork() {
    if (chunk && !chunk->Empty()) {
        {
            std::scoped_lock ql{queue_mutex};
            work_queue.push(std::move(chunk));
        }
        event_cv.notify_all();
        AcquireNewChunk();
    }
}

void Scheduler::BeginRenderPassImpl(const Framebuffer* framebuffer, VkRenderPass renderpass,
                                    const VkClearValue* clear_values, u32 clear_value_count,
                                    const FeedbackTargets& feedback) {
    const VkFramebuffer framebuffer_handle = framebuffer->Handle();
    const VkExtent2D render_area = framebuffer->RenderArea();
    pass_resumes_framebuffer = framebuffer_handle == last_framebuffer;
    pass_end_before = last_pass_end;
    if (framebuffer_handle != last_framebuffer) {
        last_framebuffer = framebuffer_handle;
        ++framebuffer_generation;
    }
    if (gpu_timing && VideoCore::FrameDiag::GpuTimingPerPass()) {
        GpuTimingMark("outside render passes (copies, compute, clears)");
    }
    renderpass_requests = 0;
    state.renderpass = renderpass;
    state.framebuffer = framebuffer_handle;
    state.render_area = render_area;

    if (GPU::Logging::IsActive() && Settings::values.gpu_log_vulkan_calls.GetValue()) {
        const std::string render_pass_info =
            std::format("renderArea={}x{}, numImages={}", render_area.width, render_area.height,
                        framebuffer->NumImages());
        GPU::Logging::GPULogger::GetInstance().LogRenderPassBegin(render_pass_info);
    }

    std::array<VkClearValue, 9> values{};
    for (u32 i = 0; i < clear_value_count && i < values.size(); ++i) {
        values[i] = clear_values[i];
    }
    Record([renderpass, framebuffer_handle, render_area, values, clear_value_count,
            feedback](vk::CommandBuffer cmdbuf) {
        if (feedback.count != 0) {
            // Into the feedback loop layout (all of each image: descriptors of any of its views
            // name that layout), after every earlier access.
            std::array<VkImageMemoryBarrier, 8> barriers;
            for (u32 i = 0; i < feedback.count; ++i) {
                barriers[i] = VkImageMemoryBarrier{
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
                                     VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                     VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                    .newLayout = VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = feedback.images[i],
                    .subresourceRange = feedback.ranges[i],
                };
            }
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                   VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT, 0, nullptr, nullptr,
                                   vk::Span(barriers.data(), feedback.count));
        }
        const VkRenderPassBeginInfo renderpass_bi{
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .pNext = nullptr,
            .renderPass = renderpass,
            .framebuffer = framebuffer_handle,
            .renderArea =
                {
                    .offset = {.x = 0, .y = 0},
                    .extent = render_area,
                },
            .clearValueCount = clear_value_count,
            .pClearValues = clear_value_count != 0 ? values.data() : nullptr,
        };
        cmdbuf.BeginRenderPass(renderpass_bi, VK_SUBPASS_CONTENTS_INLINE);
    });
    num_renderpass_images = framebuffer->NumImages();
    renderpass_images = framebuffer->Images();
    renderpass_image_ranges = framebuffer->ImageRanges();
    renderpass_feedback = feedback;
    if (feedback.count != 0 && VideoCore::FrameDiag::Enabled()) {
        // Each pass rendering targets in the feedback loop layout transitions them into it
        // (a decompression on drivers keeping them compressed otherwise).
        static auto last_log = std::chrono::steady_clock::now();
        FeedbackStats& stats = feedback_stats;
        ++stats.passes;
        stats.pixels += u64{render_area.width} * render_area.height;
        if (u64{render_area.width} * render_area.height >
            u64{stats.max_width} * stats.max_height) {
            stats.max_width = render_area.width;
            stats.max_height = render_area.height;
        }
        const auto now = std::chrono::steady_clock::now();
        if (now - last_log >= std::chrono::seconds{1}) {
            LOG_INFO(Render_Vulkan,
                     "Feedback loop passes last second: {} ({:.1f} MP in all, largest {}x{}), "
                     "{} draws in them, {} sampling a target",
                     stats.passes, static_cast<double>(stats.pixels) / 1e6, stats.max_width,
                     stats.max_height, stats.draws, stats.reading_draws);
            stats = {};
            last_log = now;
        }
    }
    framebuffer->MarkResolveShadowsUpToDate();
}

void Scheduler::RealizeDeferredClear(const FeedbackTargets& feedback) {
    if (deferred_clear.framebuffer == nullptr) {
        return;
    }
    const DeferredClear dc = deferred_clear;
    deferred_clear = {};

    std::array<VkClearValue, 9> clear_values{};
    u32 count = 0;
    const RenderPassKey& base = dc.framebuffer->RenderPassKeyBase();
    for (u32 slot = 0; slot < 8; ++slot) {
        if (base.color_formats[slot] == VideoCore::Surface::PixelFormat::Invalid) {
            continue;
        }
        clear_values[count++] = dc.color_values[slot];
    }
    if (base.depth_format != VideoCore::Surface::PixelFormat::Invalid) {
        clear_values[count++] = dc.depth_stencil_value;
    }
    const u32 color_discard_mask =
        dc.framebuffer->DiscardsMsaaColor() ? dc.color_clear_mask : 0u;
    const bool depth_stencil_discard =
        dc.depth_stencil && dc.framebuffer->DiscardsMsaaDepthStencil();
    const VkRenderPass renderpass =
        dc.framebuffer->RenderPassVariant(dc.color_clear_mask, dc.depth_stencil,
                                          color_discard_mask, depth_stencil_discard, feedback.mask);
    EndRenderPass();
    BeginRenderPassImpl(dc.framebuffer, renderpass, clear_values.data(), count, feedback);
}

bool Scheduler::DeferColorClear(const Framebuffer* framebuffer, u32 rt_slot,
                                const VkClearValue& value) {
    if (IsRenderPassActive()) {
        return false;
    }
    if (deferred_clear.framebuffer != nullptr && deferred_clear.framebuffer != framebuffer) {
        RealizeDeferredClear();
        EndRenderPass();
    }
    deferred_clear.framebuffer = framebuffer;
    deferred_clear.color_clear_mask |= 1u << rt_slot;
    deferred_clear.color_values[rt_slot] = value;
    return true;
}

bool Scheduler::DeferDepthStencilClear(const Framebuffer* framebuffer, const VkClearValue& value) {
    if (IsRenderPassActive()) {
        return false;
    }
    if (deferred_clear.framebuffer != nullptr && deferred_clear.framebuffer != framebuffer) {
        RealizeDeferredClear();
        EndRenderPass();
    }
    deferred_clear.framebuffer = framebuffer;
    deferred_clear.depth_stencil = true;
    deferred_clear.depth_stencil_value = value;
    return true;
}

void Scheduler::FlushDeferredClear() {
    if (deferred_clear.framebuffer == nullptr) {
        return;
    }
    RealizeDeferredClear();
    EndRenderPass();
}

void Scheduler::RequestRenderpass(const Framebuffer* framebuffer, const FeedbackTargets& feedback) {
    ++renderpass_requests;
    if (deferred_clear.framebuffer == framebuffer) {
        RealizeDeferredClear(feedback);
        return;
    }
    const VkRenderPass renderpass =
        feedback.mask != 0 ? framebuffer->RenderPassVariant(0, false, 0, false, feedback.mask)
                           : framebuffer->RenderPass();
    const VkFramebuffer framebuffer_handle = framebuffer->Handle();
    const VkExtent2D render_area = framebuffer->RenderArea();
    if (renderpass == state.renderpass && framebuffer_handle == state.framebuffer &&
        render_area.width == state.render_area.width &&
        render_area.height == state.render_area.height) {
        return;
    }
    // Ends any active pass and realizes a deferred clear
    EndRenderPass();
    BeginRenderPassImpl(framebuffer, renderpass, nullptr, 0, feedback);
}

void Scheduler::SetColorFeedbackLoop(bool enable) {
    if (!device.IsAttachmentFeedbackLoopDynamicStateSupported()) {
        return; // the pipelines enable it (Device::AttachmentFeedbackLoopPipelineFlags)
    }
    const u32 value = enable ? 1 : 0;
    if (color_feedback_loop == value) {
        return;
    }
    color_feedback_loop = value;
    Record([enable](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetAttachmentFeedbackLoopEnableEXT(enable ? VK_IMAGE_ASPECT_COLOR_BIT
                                                         : VK_IMAGE_ASPECT_NONE);
    });
}

void Scheduler::RequestOutsideRenderPassOperationContext(std::source_location location) {
    EndRenderPass(location);
}

bool Scheduler::UpdateGraphicsPipeline(GraphicsPipeline* pipeline, bool plain) {
    if (state.graphics_pipeline == pipeline && state.graphics_pipeline_plain == plain) {
        if (pipeline && pipeline->UsesExtendedDynamicState() &&
            state.needs_state_enable_refresh) {
            state_tracker.InvalidateStateEnableFlag();
            state.needs_state_enable_refresh = false;
        }
        return false;
    }

    state.graphics_pipeline = pipeline;
    state.graphics_pipeline_plain = plain;

    if (!pipeline) {
        return true;
    }

    if (!pipeline->UsesExtendedDynamicState()) {
        state.needs_state_enable_refresh = true;
    } else if (state.needs_state_enable_refresh) {
        state_tracker.InvalidateStateEnableFlag();
        state.needs_state_enable_refresh = false;
    }

    return true;
}

bool Scheduler::UpdateDescriptorBufferChunk(u32 descriptor_chunk) {
    if (state.descriptor_buffer_bound && descriptor_chunk == state.descriptor_buffer_chunk) {
        return false;
    }
    state.descriptor_buffer_bound = true;
    state.descriptor_buffer_chunk = descriptor_chunk;
    return true;
}

void Scheduler::WorkerThread(std::stop_token stop_token) {
    Common::SetCurrentThreadName("VulkanWorker");
    Common::SetCurrentThreadPriority(Common::ThreadPriority::Critical);
    Common::SetCurrentThreadToPerformanceCores();

    const auto TryPopQueue{[this](auto& work) -> bool {
        if (work_queue.empty()) {
            return false;
        }

        work = std::move(work_queue.front());
        work_queue.pop();
        event_cv.notify_all();
        return true;
    }};

    while (!stop_token.stop_requested()) {
        std::unique_ptr<CommandChunk> work;

        {
            std::unique_lock lk{queue_mutex};

            // Wait for work.
            event_cv.wait(lk, stop_token, [&] { return TryPopQueue(work); });

            // If we've been asked to stop, we're done.
            if (stop_token.stop_requested()) {
                return;
            }

            // Exchange lock ownership so that we take the execution lock before
            // the queue lock goes out of scope. This allows us to force execution
            // to complete in the next step.
            void(std::exchange(lk, std::unique_lock{execution_mutex}));

            // Perform the work, tracking whether the chunk was a submission
            // before executing.
            const bool has_submit = work->HasSubmit();
            work->ExecuteAll(current_cmdbuf, current_upload_cmdbuf);

            // If the chunk was a submission, reallocate the command buffer.
            if (has_submit) {
                AllocateWorkerCommandBuffer();
            }
        }

        {
            std::scoped_lock rl{reserve_mutex};

            // Recycle the chunk back to the reserve.
            chunk_reserve.emplace_back(std::move(work));
        }
    }
}

void Scheduler::AllocateWorkerCommandBuffer() {
    current_cmdbuf = vk::CommandBuffer(command_pool->Commit(), device.GetDispatchLoader());
    current_cmdbuf.Begin({
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .pNext = nullptr,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        .pInheritanceInfo = nullptr,
    });
    current_upload_cmdbuf = vk::CommandBuffer(command_pool->Commit(), device.GetDispatchLoader());
    current_upload_cmdbuf.Begin({
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .pNext = nullptr,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        .pInheritanceInfo = nullptr,
    });
}

void Scheduler::AddTimelineDependency(VkSemaphore semaphore, u64 wait_value, u64 signal_value) {
    // A second use within the same submission continues from the value it already signals.
    for (auto& dependency : timeline_dependencies) {
        if (dependency.semaphore == semaphore && dependency.signal_value == wait_value) {
            dependency.signal_value = signal_value;
            return;
        }
    }
    timeline_dependencies.push_back({semaphore, wait_value, signal_value});
}

u64 Scheduler::SubmitExecution(VkSemaphore signal_semaphore, VkSemaphore wait_semaphore) {
    EndPendingOperations();
    InvalidateState();

    VkQueryPool timing_pool = VK_NULL_HANDLE;
    if (gpu_timing) {
        GpuTimingMark(VideoCore::FrameDiag::GpuTimingPerPass() ? "after the last render pass"
                                                               : "commands");
        timing_pool = *gpu_timing->pool;
    }
    const u64 signal_value = master_semaphore->NextTick();
    const u64 pre_submit = pre_submit_ticket ? pre_submit_ticket() : 0;
    RecordWithUploadBuffer([signal_semaphore, wait_semaphore, signal_value, pre_submit, timing_pool,
                            dependencies = std::exchange(timeline_dependencies, {}),
                            this](vk::CommandBuffer cmdbuf, vk::CommandBuffer upload_cmdbuf) {
        static constexpr VkMemoryBarrier WRITE_BARRIER{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        };
        upload_cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, WRITE_BARRIER);
        if (timing_pool != VK_NULL_HANDLE) {
            upload_cmdbuf.WriteTimestamp(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timing_pool, 1);
        }
        upload_cmdbuf.End();
        cmdbuf.End();

        if (on_submit) {
            on_submit();
        }
        if (pre_submit_wait) {
            pre_submit_wait(pre_submit);
        }

        std::scoped_lock lock{submit_mutex};
        const u64 wait_tick = std::exchange(sparse_bind_wait_tick, 0);
        switch (const VkResult result = master_semaphore->SubmitQueue(
                    cmdbuf, upload_cmdbuf, signal_semaphore, wait_semaphore, signal_value,
                    wait_tick, dependencies)) {
        case VK_SUCCESS:
            // Log successful queue submission
            if (GPU::Logging::IsActive() &&
                Settings::values.gpu_log_vulkan_calls.GetValue()) {
                GPU::Logging::GPULogger::GetInstance().LogVulkanCall(
                    "vkQueueSubmit", "", VK_SUCCESS);
            }
            break;
        case VK_ERROR_DEVICE_LOST:
            device.ReportLoss();
            [[fallthrough]];
        default:
            vk::Check(result);
            break;
        }
    });
    chunk->MarkSubmit();
    DispatchWork();
    if (gpu_timing) {
        gpu_timing->tick = signal_value;
        gpu_timing_pending.push_back(std::move(*gpu_timing));
        gpu_timing.reset();
    }
    GpuTimingCollect();
    return signal_value;
}

u64 Scheduler::BindSparseImage(VkImage image, std::vector<VkSparseImageMemoryBind> binds,
                               bool after_earlier_work, u64 wait_tick) {
    if (!master_semaphore->TimelineHandle()) {
        return 0;
    }
    // The work recorded so far may still use the tiles being unbound: it goes to the queue
    // first, as its own tick, and the bind waits for that tick on the GPU.
    const u64 after_tick = Flush();
    const u64 bind_tick = master_semaphore->NextTick();
    // Runs on the worker thread in queue order: after that submission, before the next one.
    const u64 wait_value = after_earlier_work ? after_tick : wait_tick;
    Record([this, image, binds = std::move(binds), wait_value, bind_tick](vk::CommandBuffer) {
        const u32 waits = wait_value != 0 ? 1U : 0U;
        const VkTimelineSemaphoreSubmitInfo timeline_info{
            .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
            .pNext = nullptr,
            .waitSemaphoreValueCount = waits,
            .pWaitSemaphoreValues = waits ? &wait_value : nullptr,
            .signalSemaphoreValueCount = 1,
            .pSignalSemaphoreValues = &bind_tick,
        };
        const VkSemaphore semaphore = master_semaphore->TimelineHandle();
        const VkSparseImageMemoryBindInfo image_bind{
            .image = image,
            .bindCount = static_cast<u32>(binds.size()),
            .pBinds = binds.data(),
        };
        const VkBindSparseInfo bind_info{
            .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
            .pNext = &timeline_info,
            .waitSemaphoreCount = waits,
            .pWaitSemaphores = waits ? &semaphore : nullptr,
            .bufferBindCount = 0,
            .pBufferBinds = nullptr,
            .imageOpaqueBindCount = 0,
            .pImageOpaqueBinds = nullptr,
            .imageBindCount = 1,
            .pImageBinds = &image_bind,
            .signalSemaphoreCount = 1,
            .pSignalSemaphores = &semaphore,
        };
        std::scoped_lock lock{submit_mutex};
        const auto call_start = std::chrono::steady_clock::now();
        const VkResult bind_result = device.GetGraphicsQueue().BindSparse(bind_info, VK_NULL_HANDLE);
        const double call_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - call_start)
                .count();
        switch (const VkResult result = bind_result) {
        case VK_SUCCESS:
            break;
        case VK_ERROR_DEVICE_LOST:
            device.ReportLoss();
            [[fallthrough]];
        default:
            vk::Check(result);
            break;
        }
        // Work recorded after the bind may write or read the new tiles.
        sparse_bind_wait_tick = bind_tick;
        if (VideoCore::FrameDiag::Enabled()) {
            // Binds are done in this call by some drivers (RADV updates page tables here), which
            // holds up the submissions queued behind it.
            LOG_INFO(Render_Vulkan, "Sparse bind of {} regions: the call took {:.1f} ms",
                     binds.size(), call_ms);
        }
    });
    return bind_tick;
}

void Scheduler::AllocateNewContext() {
    // Enable counters once again. These are disabled when a command buffer is finished.
    GpuTimingStart();
}

void Scheduler::GpuTimingStart() {
    if (!VideoCore::FrameDiag::Enabled() || device.GetTimestampPeriod() == 0.0f) {
        return;
    }
    vk::QueryPool pool;
    if (!gpu_timing_pools.empty()) {
        pool = std::move(gpu_timing_pools.back());
        gpu_timing_pools.pop_back();
    } else {
        pool = device.GetLogical().CreateQueryPool({
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = GpuTimingQueries,
            .pipelineStatistics = 0,
        });
    }
    // Query 0: the start; query 1: the end of the uploads (written when the submission ends).
    RecordWithUploadBuffer([pool = *pool](vk::CommandBuffer, vk::CommandBuffer upload_cmdbuf) {
        upload_cmdbuf.ResetQueryPool(pool, 0, GpuTimingQueries);
        upload_cmdbuf.WriteTimestamp(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, pool, 0);
    });
    gpu_timing.emplace(GpuTiming{.pool = std::move(pool), .labels = {"", "uploads"}});
}

void Scheduler::GpuTimingMark(std::string label) {
    // The last query is kept for the end of the submission.
    if (!gpu_timing || gpu_timing->labels.size() + 1 >= GpuTimingQueries) {
        return;
    }
    const u32 query = static_cast<u32>(gpu_timing->labels.size());
    gpu_timing->labels.push_back(std::move(label));
    Record([pool = *gpu_timing->pool, query](vk::CommandBuffer cmdbuf) {
        cmdbuf.WriteTimestamp(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool, query);
    });
}

void Scheduler::GpuTimingCollect() {
    const double period_ms = device.GetTimestampPeriod() / 1e6;
    while (!gpu_timing_pending.empty() && master_semaphore->IsFree(gpu_timing_pending.front().tick)) {
        GpuTiming timing = std::move(gpu_timing_pending.front());
        gpu_timing_pending.pop_front();
        const u32 count = static_cast<u32>(timing.labels.size());
        std::vector<u64> stamps(count);
        if (device.GetLogical().GetQueryResults(*timing.pool, 0, count, count * sizeof(u64),
                                                stamps.data(), sizeof(u64),
                                                VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
            count >= 3) {
            const double total = static_cast<double>(stamps.back() - stamps.front()) * period_ms;
            if (VideoCore::FrameDiag::GpuTimingPerPass()) {
                GpuPassTotals& totals = gpu_pass_totals;
                totals.total_ms += total;
                for (u32 i = 1; i < count; ++i) {
                    const double ms = stamps[i] >= stamps[i - 1]
                                          ? static_cast<double>(stamps[i] - stamps[i - 1]) * period_ms
                                          : 0.0;
                    const std::string& label = timing.labels[i];
                    const size_t bar = label.find('|');
                    const std::string kind = label.substr(0, bar);
                    const u64 draws = bar == std::string::npos
                                          ? 0
                                          : std::strtoull(label.c_str() + bar + 1, nullptr, 10);
                    auto& [kind_ms, passes, kind_draws] = totals.kinds[kind];
                    kind_ms += ms;
                    ++passes;
                    kind_draws += draws;
                    if (kind.find("(split)") != std::string::npos) {
                        totals.split_ms += ms;
                        ++totals.splits;
                    }
                }
                const auto now = std::chrono::steady_clock::now();
                if (now - totals.last_log >= std::chrono::seconds{1}) {
                    std::vector<std::pair<double, std::string>> sorted;
                    for (const auto& [kind, value] : totals.kinds) {
                        sorted.emplace_back(std::get<0>(value), kind);
                    }
                    std::ranges::sort(sorted, std::greater{});
                    LOG_INFO(Render_Vulkan,
                             "GPU time by work: {:.1f} ms of GPU work, of which render passes "
                             "resuming the previous framebuffer (splits) {} taking {:.1f} ms",
                             totals.total_ms, totals.splits, totals.split_ms);
                    for (size_t i = 0; i < sorted.size() && i < 12; ++i) {
                        const auto& [kind_ms, passes, kind_draws] = totals.kinds[sorted[i].second];
                        LOG_INFO(Render_Vulkan, "GPU time by work: {:.1f} ms in {} x {} ({} draws)",
                                 kind_ms, passes, sorted[i].second, kind_draws);
                    }
                    totals = GpuPassTotals{.last_log = now};
                }
            }
            if (total >= VideoCore::FrameDiag::SlowFrameMs()) {
                // The longest parts, in submission order of their size.
                std::vector<std::pair<double, u32>> parts;
                for (u32 i = 1; i < count; ++i) {
                    const double ms = stamps[i] >= stamps[i - 1]
                                          ? static_cast<double>(stamps[i] - stamps[i - 1]) * period_ms
                                          : 0.0;
                    parts.emplace_back(ms, i);
                }
                std::ranges::sort(parts, std::greater{});
                std::string text;
                for (size_t i = 0; i < parts.size() && i < 6; ++i) {
                    text += std::format("{}{:.1f} ms {}", i ? "; " : "", parts[i].first,
                                        timing.labels[parts[i].second]);
                }
                LOG_INFO(Render_Vulkan, "GPU submission {}: {:.1f} ms on the GPU, {} render passes: {}",
                         timing.tick, total, timing.passes, text);
            }
        }
        gpu_timing_pools.push_back(std::move(timing.pool));
    }
}

void Scheduler::InvalidateState() {
    state.graphics_pipeline = nullptr;
    color_feedback_loop = 2;
    state.descriptor_buffer_bound = false;
    state_tracker.InvalidateCommandBufferState();
}

void Scheduler::EndPendingOperations() {
    query_cache->CounterReset(VideoCommon::QueryType::ZPassPixelCount64);
    EndRenderPass();
}

void Scheduler::EndRenderPass(std::source_location location)
    {
        RealizeDeferredClear();
        if (!state.renderpass) {
            return;
        }
        ++render_pass_ends;
        if (gpu_timing && VideoCore::FrameDiag::GpuTimingPerPass()) {
            const std::string_view file{location.file_name()};
            last_pass_end = std::format("{}:{}", file.substr(file.find_last_of('/') + 1),
                                        location.line());
        }
        VideoCore::FrameDiag::Add(VideoCore::FrameDiag::Counter::RenderPasses);

        query_cache->CounterClose(VideoCommon::QueryType::StreamingByteCount);

        // Log render pass end
        if (GPU::Logging::IsActive() &&
            Settings::values.gpu_log_vulkan_calls.GetValue()) {
            GPU::Logging::GPULogger::GetInstance().LogRenderPassEnd();
        }

        query_cache->CounterEnable(VideoCommon::QueryType::ZPassPixelCount64, false);
        query_cache->NotifySegment(false);

        Record([num_images = num_renderpass_images,
                       images = renderpass_images,
                       ranges = renderpass_image_ranges,
                       feedback = renderpass_feedback,
                       has_transform_feedback = device.IsExtTransformFeedbackSupported()](
                          vk::CommandBuffer cmdbuf) {
            std::array<VkImageMemoryBarrier, 9> barriers;
            u32 num_barriers = 0;
            u32 feedback_done = 0; ///< feedback images already transitioned back
            for (size_t i = 0; i < num_images; ++i) {
                VkImageSubresourceRange range = ranges[i];
                // A target sampled while rendered goes back to GENERAL, all of the image (once,
                // when several attachments are views of it).
                VkImageLayout old_layout = VK_IMAGE_LAYOUT_GENERAL;
                bool skip = false;
                for (u32 f = 0; f < feedback.count; ++f) {
                    if (feedback.images[f] == images[i]) {
                        skip = (feedback_done & (1u << f)) != 0;
                        feedback_done |= 1u << f;
                        old_layout = VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT;
                        range = feedback.ranges[f];
                        break;
                    }
                }
                if (skip) {
                    continue;
                }
                const bool is_color = (range.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) != 0;
                const bool is_depth_stencil = (range.aspectMask
                                              & (VK_IMAGE_ASPECT_DEPTH_BIT
                                                 | VK_IMAGE_ASPECT_STENCIL_BIT)) !=0;

                VkAccessFlags src_access = 0;

                if (is_color)
                    src_access |= VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                else if (is_depth_stencil)
                    src_access |= VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                else
                    src_access |= VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT
                                  | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

                barriers[num_barriers++] = VkImageMemoryBarrier{
                        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                        .pNext = nullptr,
                        .srcAccessMask = src_access,
                        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
                                         | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT
                                         | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT
                                         | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                                         | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                        .oldLayout = old_layout,
                        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .image = images[i],
                        .subresourceRange = range,
                };
            }
            cmdbuf.EndRenderPass();
            // Shader reads of feedback images in the pass come before their transition back.
            const VkPipelineStageFlags src_stages =
                VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                (feedback.count != 0 ? VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT : 0);
            cmdbuf.PipelineBarrier(src_stages, vk::PIPELINE_STAGE_GRAPHICS_COMPUTE, 0, nullptr,
                                   nullptr, vk::Span(barriers.data(), num_barriers));
            if (has_transform_feedback) {
                static constexpr VkMemoryBarrier XFB_OUTPUT_BARRIER{
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT,
                    .dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                };
                cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT,
                                       VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       0, XFB_OUTPUT_BARRIER);
            }
        });

        if (gpu_timing) {
            ++gpu_timing->passes;
            if (VideoCore::FrameDiag::GpuTimingPerPass()) {
                // Kind | draws: the kind (size, attachments, a resumed framebuffer) is what the
                // totals group by.
                GpuTimingMark(std::format("render pass {}x{}, {} attachments{}|{}",
                                          state.render_area.width, state.render_area.height,
                                          num_renderpass_images,
                                          pass_resumes_framebuffer
                                              ? std::format(", resumed (split) after {}",
                                                            pass_end_before)
                                              : std::string{},
                                          renderpass_requests));
            }
        }
        state.renderpass = VkRenderPass{};
        num_renderpass_images = 0;
    }


void Scheduler::AcquireNewChunk() {
    std::scoped_lock rl{reserve_mutex};

    if (chunk_reserve.empty()) {
        // If we don't have anything reserved, we need to make a new chunk.
        chunk = std::make_unique<CommandChunk>();
    } else {
        // Otherwise, we can just take from the reserve.
        chunk = std::move(chunk_reserve.back());
        chunk_reserve.pop_back();
    }
}

} // namespace Vulkan
