// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <condition_variable>
#include <chrono>
#include <tuple>
#include <map>
#include <cstddef>
#include <deque>
#include <optional>
#include <source_location>
#include <string>
#include <vector>
#include <functional>
#include <memory>
#include <thread>
#include <utility>
#include <queue>

#include "common/alignment.h"
#include "common/common_types.h"
#include "common/polyfill_thread.h"
#include "common/settings.h"
#include "video_core/renderer_vulkan/vk_master_semaphore.h"
#include "video_core/renderer_vulkan/vk_feedback_targets.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace VideoCommon {
template <typename Trait>
class QueryCacheBase;
}

namespace Vulkan {

class CommandPool;
class Device;
class Framebuffer;
class GraphicsPipeline;
class StateTracker;

struct QueryCacheParams;

/// The scheduler abstracts command buffer and fence management with an interface that's able to do
/// OpenGL-like operations on Vulkan command buffers.
class Scheduler {
public:
    explicit Scheduler(const Device& device, StateTracker& state_tracker);
    ~Scheduler();

    /// Sends the current execution context to the GPU.
    u64 Flush(VkSemaphore signal_semaphore = {}, VkSemaphore wait_semaphore = {});

    /// Sends the current execution context to the GPU and waits for it to complete.
    void Finish(VkSemaphore signal_semaphore = {}, VkSemaphore wait_semaphore = {});

    /// Waits for the worker thread to finish executing everything. After this function returns it's
    /// safe to touch worker resources.
    void WaitWorker();

    /// Records commands into a command buffer of their own and submits it now, after every
    /// submission so far and before the work recorded since the last one (which is submitted
    /// later, as usual), then waits for it. For readbacks that depend only on submitted work.
    void RunApart(const std::function<void(vk::CommandBuffer)>& record);

    /// Sends currently recorded work to the worker thread.
    void DispatchWork();

    /// Requests to begin a renderpass. Targets sampled while rendered are in the feedback loop
    /// layout in it (a pass with other ones is ended first).
    void RequestRenderpass(const Framebuffer* framebuffer, const FeedbackTargets& feedback = {});

    /// Sets whether the next draws have feedback loops on color attachments, as dynamic state
    /// (Device::IsAttachmentFeedbackLoopDynamicStateSupported; otherwise the pipelines have it).
    void SetColorFeedbackLoop(bool enable);

    /// Counts a draw of a pass rendering targets in the feedback loop layout (diagnostics).
    void NoteFeedbackDraw(bool reads) noexcept {
        ++feedback_stats.draws;
        feedback_stats.reading_draws += reads ? 1 : 0;
    }

    /// Defers a full-attachment color clear so it becomes the next render pass.
    bool DeferColorClear(const Framebuffer* framebuffer, u32 rt_slot, const VkClearValue& value);

    /// Defers a full depth/stencil clear so it becomes the next render pass.
    bool DeferDepthStencilClear(const Framebuffer* framebuffer, const VkClearValue& value);

    /// Realizes any pending deferred clear before its framebuffer can be moved or freed.
    void FlushDeferredClear();

    /// Requests the current execution context to be able to execute operations only allowed outside
    /// of a renderpass.
    void RequestOutsideRenderPassOperationContext(
        std::source_location location = std::source_location::current());

    /// Render passes ended so far: a write inside the render pass being recorded is visible to
    /// shader reads once this changes (each end records a barrier for its attachments).
    [[nodiscard]] u64 RenderPassEnds() const noexcept {
        return render_pass_ends;
    }

    /// Returns true when a render pass is currently active in the scheduler state.
    bool IsRenderPassActive() const {
        return state.renderpass != VK_NULL_HANDLE;
    }

    /// Update the pipeline to the current execution context.
    /// plain: the pipeline's variant without read feedback stores (see GraphicsPipeline).
    bool UpdateGraphicsPipeline(GraphicsPipeline* pipeline, bool plain = false);

    /// Returns true when the descriptor buffer chunk has to be bound into the command buffer.
    bool UpdateDescriptorBufferChunk(u32 descriptor_chunk);

    /// Invalidates current command buffer state except for render passes
    void InvalidateState();

    /// Changes whenever a render pass begins on a different framebuffer than the previous one.
    [[nodiscard]] u64 FramebufferGeneration() const noexcept {
        return framebuffer_generation;
    }

    /// Counts draws that write depth, and guest texture data cache invalidations: a depth
    /// snapshot sampled in place of the attachment stays valid until both happened after it.
    void NoteDepthWrite() noexcept {
        ++depth_writes;
    }
    [[nodiscard]] u64 DepthWrites() const noexcept {
        return depth_writes;
    }
    void NoteTextureDataCacheInvalidation() noexcept {
        ++texture_invalidations;
    }
    [[nodiscard]] u64 TextureDataCacheInvalidations() const noexcept {
        return texture_invalidations;
    }

    /// Assigns the query cache.
    void SetQueryCache(VideoCommon::QueryCacheBase<QueryCacheParams>& query_cache_) {
        query_cache = &query_cache_;
    }

    // Registers a callback to perform on queue submission.
    void RegisterOnSubmit(std::function<void()>&& func) {
        on_submit = std::move(func);
    }

    /// Work that must finish before a submit (CPU writes to staging memory the submitted
    /// commands read): `ticket` is taken when the submit is requested, `wait` runs on the
    /// submitting thread right before vkQueueSubmit. Pass empty functions to remove.
    void SetPreSubmitWait(std::function<u64()> ticket, std::function<void(u64)> wait) {
        pre_submit_ticket = std::move(ticket);
        pre_submit_wait = std::move(wait);
    }

    /// Makes the next submission wait for wait_value on a timeline semaphore that another user of
    /// the device also submits with (a decoded video frame's), and signal signal_value on it.
    void AddTimelineDependency(VkSemaphore semaphore, u64 wait_value, u64 signal_value);

    /// Send work to a separate thread.
    template <typename T>
        requires std::is_invocable_v<T, vk::CommandBuffer, vk::CommandBuffer>
    void RecordWithUploadBuffer(T&& command) {
        if (chunk->Record(command)) {
            return;
        }
        DispatchWork();
        (void)chunk->Record(command);
    }

    template <typename T>
        requires std::is_invocable_v<T, vk::CommandBuffer>
    void Record(T&& c) {
        this->RecordWithUploadBuffer(
            [command = std::move(c)](vk::CommandBuffer cmdbuf, vk::CommandBuffer) {
                command(cmdbuf);
            });
    }

    /// Binds sparse image memory in queue order without waiting on the CPU: after the work
    /// recorded so far has finished on the GPU, and before any work recorded later starts. The
    /// bind takes a tick of its own, so tick waits and resource lifetimes cover it. Returns false
    /// (and does nothing) without timeline semaphores; the caller then has to wait itself.
    /// Without after_earlier_work the bind doesn't wait for the work submitted before it: for an
    /// image nothing has used yet; it then waits only for wait_tick, when not 0 (an earlier bind
    /// of the same image). Returns the bind's tick, 0 without timeline semaphores.
    u64 BindSparseImage(VkImage image, std::vector<VkSparseImageMemoryBind> binds,
                        bool after_earlier_work = true, u64 wait_tick = 0);

    /// Returns the current command buffer tick.
    [[nodiscard]] u64 CurrentTick() const noexcept {
        return master_semaphore->CurrentTick();
    }

    /// Returns true when a tick has been triggered by the GPU.
    [[nodiscard]] bool IsFree(u64 tick) const noexcept {
        return master_semaphore->IsFree(tick);
    }

    /// Waits for the given GPU tick, optionally pacing frames.
    void Wait(u64 tick, double target_fps = 0.0) {
        if (tick > 0) {
            if (tick >= master_semaphore->CurrentTick()) {
                Flush();
            }
            master_semaphore->Wait(tick);
        }
        if (Settings::values.use_speed_limit.GetValue() && target_fps > 0.0) {
            auto now = std::chrono::steady_clock::now();
            if (last_target_fps != target_fps) {
                frame_interval = std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(1.0 / target_fps));
                max_frame_count = static_cast<int>(0.1 * target_fps);
                last_target_fps = target_fps;
                frame_counter = 0;
                start_time = now;
            }
            frame_counter++;
            auto target_time = start_time + frame_interval * frame_counter;
            if (target_time >= now) {
                constexpr auto spin_tail = std::chrono::milliseconds(1);
                auto sleep_time = target_time - now;
                if (sleep_time > spin_tail * 2) {
                    std::this_thread::sleep_for(sleep_time - spin_tail);
                }
                while (std::chrono::steady_clock::now() < target_time) {
                    std::this_thread::yield();
                }
            } else if (frame_counter > max_frame_count) {
                frame_counter = 0;
                start_time = now;
            }
        }
    }

    /// Returns the master timeline semaphore.
    [[nodiscard]] MasterSemaphore& GetMasterSemaphore() const noexcept {
        return *master_semaphore;
    }

    std::mutex submit_mutex;

private:
    /// RunApart's command buffer, made on first use.
    struct ApartContext {
        vk::CommandPool pool;
        vk::CommandBuffers buffers;
        vk::Fence fence;
    };
    std::optional<ApartContext> apart;
    std::mutex apart_mutex;

public:

private:
    class Command {
    public:
        virtual ~Command() = default;

        virtual void Execute(vk::CommandBuffer cmdbuf, vk::CommandBuffer upload_cmdbuf) const = 0;

        Command* GetNext() const {
            return next;
        }

        void SetNext(Command* next_) {
            next = next_;
        }

    private:
        Command* next = nullptr;
    };

    template <typename T>
    class TypedCommand final : public Command {
    public:
        explicit TypedCommand(T&& command_) : command{std::move(command_)} {}
        ~TypedCommand() override = default;

        TypedCommand(TypedCommand&&) = delete;
        TypedCommand& operator=(TypedCommand&&) = delete;

        void Execute(vk::CommandBuffer cmdbuf, vk::CommandBuffer upload_cmdbuf) const override {

            command(cmdbuf, upload_cmdbuf);
        }

    private:
        T command;
    };

    class CommandChunk final {
    public:
        void ExecuteAll(vk::CommandBuffer cmdbuf, vk::CommandBuffer upload_cmdbuf);

        template <typename T>
        bool Record(T& command) {
            using FuncType = TypedCommand<T>;
            static_assert(sizeof(FuncType) < sizeof(data), "Lambda is too large");

            command_offset = Common::AlignUp(command_offset, alignof(FuncType));
            if (command_offset > sizeof(data) - sizeof(FuncType)) {
                return false;
            }
            Command* const current_last = last;
            last = new (data.data() + command_offset) FuncType(std::move(command));

            if (current_last) {
                current_last->SetNext(last);
            } else {
                first = last;
            }
            command_offset += sizeof(FuncType);
            return true;
        }

        void MarkSubmit() {
            submit = true;
        }

        bool Empty() const {
            return command_offset == 0;
        }

        bool HasSubmit() const {
            return submit;
        }

    private:
        Command* first = nullptr;
        Command* last = nullptr;

        size_t command_offset = 0;
        bool submit = false;
        alignas(std::max_align_t) std::array<u8, 0x8000> data{};
    };

    struct State {
        VkRenderPass renderpass{};
        VkFramebuffer framebuffer{};
        VkExtent2D render_area = {0, 0};
        GraphicsPipeline* graphics_pipeline = nullptr;
        bool graphics_pipeline_plain = false;
        bool needs_state_enable_refresh = false;
        u32 descriptor_buffer_chunk = 0;
        bool descriptor_buffer_bound = false;
    };

    struct DeferredClear {
        const Framebuffer* framebuffer = nullptr;
        u32 color_clear_mask = 0;
        std::array<VkClearValue, 8> color_values{};
        bool depth_stencil = false;
        VkClearValue depth_stencil_value{};
    };

    /// Begins a render pass for the given framebuffer, optionally with clear values.
    void BeginRenderPassImpl(const Framebuffer* framebuffer, VkRenderPass renderpass,
                             const VkClearValue* clear_values, u32 clear_value_count,
                             const FeedbackTargets& feedback = {});

    /// If a deferred clear is pending.
    void RealizeDeferredClear(const FeedbackTargets& feedback = {});

    void WorkerThread(std::stop_token stop_token);

    void AllocateWorkerCommandBuffer();

    u64 SubmitExecution(VkSemaphore signal_semaphore, VkSemaphore wait_semaphore);

    void AllocateNewContext();

    void EndPendingOperations();

    void EndRenderPass(std::source_location location = std::source_location::current());

    void AcquireNewChunk();

    const Device& device;
    StateTracker& state_tracker;

    std::unique_ptr<MasterSemaphore> master_semaphore;
    std::unique_ptr<CommandPool> command_pool;

    VideoCommon::QueryCacheBase<QueryCacheParams>* query_cache = nullptr;

    vk::CommandBuffer current_cmdbuf;
    vk::CommandBuffer current_upload_cmdbuf;

    DeferredClear deferred_clear;

    std::unique_ptr<CommandChunk> chunk;
    std::function<void()> on_submit;
    std::function<u64()> pre_submit_ticket;
    std::function<void(u64)> pre_submit_wait;
    /// Tick of the last sparse bind the next submission has to wait for (worker thread only).
    u64 sparse_bind_wait_tick = 0;
    std::vector<TimelineDependency> timeline_dependencies;

    State state;

    u32 num_renderpass_images = 0;
    std::array<VkImage, 9> renderpass_images{};
    std::array<VkImageSubresourceRange, 9> renderpass_image_ranges{};
    FeedbackTargets renderpass_feedback{}; ///< transitioned back to GENERAL when the pass ends
    struct FeedbackStats {
        u64 passes = 0;
        u64 draws = 0;
        u64 reading_draws = 0;
        u64 pixels = 0; ///< render areas of the passes
        u32 max_width = 0;
        u32 max_height = 0;
    } feedback_stats;
    /// Last value set by SetColorFeedbackLoop in the command buffer (2: none since its start or
    /// since a pipeline without the dynamic state, InvalidateState).
    u32 color_feedback_loop = 2;
    VkFramebuffer last_framebuffer = VK_NULL_HANDLE;
    u64 framebuffer_generation = 0;

    /// GPU timing (EDEN_FRAME_DIAG): timestamps at the start of each submission, after its
    /// uploads, around its render passes and at its end. A submission that takes as long as a
    /// slow frame on the GPU is logged with its longest parts. GPU thread only.
    struct GpuTiming {
        vk::QueryPool pool;
        /// labels[i]: the work between query i - 1 and query i.
        std::vector<std::string> labels;
        u64 tick = 0;
        u32 passes = 0;
    };
    static constexpr u32 GpuTimingQueries = 512;
    /// EDEN_GPU_TIMING=passes: GPU time by kind of work, logged about once a second.
    struct GpuPassTotals {
        std::map<std::string, std::tuple<double, u64, u64>> kinds; ///< ms, passes, draws
        double total_ms = 0;
        double split_ms = 0;
        u64 splits = 0;
        std::chrono::steady_clock::time_point last_log{};
    };
    GpuPassTotals gpu_pass_totals;
    /// The render pass being recorded resumes the framebuffer of the one before it (a split).
    bool pass_resumes_framebuffer = false;
    /// EDEN_GPU_TIMING=passes: where the last render pass was ended, and so where a split comes from.
    std::string last_pass_end;
    u64 render_pass_ends = 0;
    std::string pass_end_before; ///< last_pass_end when the current pass began
    void GpuTimingStart();
    void GpuTimingMark(std::string label);
    void GpuTimingCollect();
    std::optional<GpuTiming> gpu_timing;
    std::deque<GpuTiming> gpu_timing_pending;
    std::vector<vk::QueryPool> gpu_timing_pools;
    u32 renderpass_requests = 0;
    u64 depth_writes = 0;
    u64 texture_invalidations = 0;

    std::queue<std::unique_ptr<CommandChunk>> work_queue;
    std::vector<std::unique_ptr<CommandChunk>> chunk_reserve;
    std::mutex execution_mutex;
    std::mutex reserve_mutex;
    std::mutex queue_mutex;
    std::condition_variable_any event_cv;
    std::jthread worker_thread;
    u64 watchdog_state = 0;

    std::chrono::steady_clock::duration frame_interval{};
    std::chrono::steady_clock::time_point start_time{};
    double last_target_fps{};
    u64 max_frame_count{};
    u64 frame_counter{};
};

} // namespace Vulkan
