// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "common/settings_common.h"
#include "common/settings_enums.h"
#include "common/settings_input.h"
#include "common/settings_setting.h"

namespace Settings {

const char* TranslateCategory(Settings::Category category);

struct ResolutionScalingInfo {
    u32 up_scale{1};
    u32 down_shift{0};
    f32 up_factor{1.0f};
    f32 down_factor{1.0f};
    bool active{};
    bool downscale{};

    s32 ScaleUp(s32 value) const {
        if (value == 0) {
            return 0;
        }
        return (std::max)((value * static_cast<s32>(up_scale)) >> static_cast<s32>(down_shift), 1);
    }

    u32 ScaleUp(u32 value) const {
        if (value == 0U) {
            return 0U;
        }
        return (std::max)((value * up_scale) >> down_shift, 1U);
    }
};

#ifndef CANNOT_EXPLICITLY_INSTANTIATE
// Instantiate the classes elsewhere (settings.cpp) to reduce compiler/linker work
// TODO(crueter): Move new enums here
#define SETTING(TYPE, RANGED) extern template class Setting<TYPE, RANGED>
#define SWITCHABLE(TYPE, RANGED) extern template class SwitchableSetting<TYPE, RANGED>

SETTING(AudioEngine, false);
SETTING(bool, false);
SETTING(int, false);
SETTING(s32, false);
SETTING(std::string, false);
SETTING(std::string, false);
SETTING(u16, false);
SWITCHABLE(AnisotropyMode, true);
SWITCHABLE(AntiAliasing, false);
SWITCHABLE(AspectRatio, true);
SWITCHABLE(AstcDecodeMode, true);
SWITCHABLE(AstcRecompression, true);
SWITCHABLE(AudioMode, true);
SWITCHABLE(CpuBackend, true);
SWITCHABLE(CpuAccuracy, true);
SWITCHABLE(FullscreenMode, true);
SWITCHABLE(GpuAccuracy, true);
SWITCHABLE(Language, true);
SWITCHABLE(MemoryLayout, true);
SWITCHABLE(NvdecEmulation, false);
SWITCHABLE(Region, true);
SWITCHABLE(RendererBackend, true);
SWITCHABLE(ScalingFilter, false);
SWITCHABLE(SpirvOptimizeMode, true);
SWITCHABLE(TimeZone, true);
SETTING(VSyncMode, true);
SWITCHABLE(bool, false);
SWITCHABLE(int, false);
SWITCHABLE(int, true);
SWITCHABLE(s64, false);
SWITCHABLE(u16, true);
SWITCHABLE(u32, false);
SWITCHABLE(u8, false);
SWITCHABLE(u8, true);

// Used in UISettings
// TODO see if we can move this to uisettings.h
SWITCHABLE(ConfirmStop, true);

#undef SETTING
#undef SWITCHABLE
#endif

/**
 * The InputSetting class allows for getting a reference to either the global or custom members.
 * This is required as we cannot easily modify the values of user-defined types within containers
 * using the SetValue() member function found in the Setting class. The primary purpose of this
 * class is to store an array of 10 PlayerInput structs for both the global and custom setting and
 * allows for easily accessing and modifying both settings.
 */
template <typename Type>
class InputSetting final {
public:
    InputSetting() = default;
    explicit InputSetting(Type val) : Setting<Type>(val) {}
    ~InputSetting() = default;
    void SetGlobal(bool to_global) {
        use_global = to_global;
    }
    [[nodiscard]] bool UsingGlobal() const {
        return use_global;
    }
    [[nodiscard]] Type& GetValue(bool need_global = false) {
        if (use_global || need_global) {
            return global;
        }
        return custom;
    }

private:
    bool use_global{true}; ///< The setting's global state
    Type global{};         ///< The setting
    Type custom{};         ///< The custom setting value
};

struct TouchFromButtonMap {
    std::string name;
    std::vector<std::string> buttons;
};

struct Values {
    Linkage linkage{};

    // Applet
    SwitchableSetting<AppletMode> cabinet_applet_mode{linkage, AppletMode::LLE, "cabinet_applet_mode",
                                            Category::LibraryApplet};
    SwitchableSetting<AppletMode> controller_applet_mode{linkage, AppletMode::HLE, "controller_applet_mode",
                                               Category::LibraryApplet};
    Setting<AppletMode> data_erase_applet_mode{linkage, AppletMode::HLE, "data_erase_applet_mode",
                                               Category::LibraryApplet};
    SwitchableSetting<AppletMode> error_applet_mode{linkage, AppletMode::LLE, "error_applet_mode",
                                          Category::LibraryApplet};
    Setting<AppletMode> net_connect_applet_mode{linkage, AppletMode::LLE, "net_connect_applet_mode",
                                                Category::LibraryApplet};
    SwitchableSetting<AppletMode> player_select_applet_mode{
                                                  linkage, AppletMode::LLE, "player_select_applet_mode", Category::LibraryApplet};
    SwitchableSetting<AppletMode> swkbd_applet_mode{linkage, AppletMode::HLE, "swkbd_applet_mode",
                                          Category::LibraryApplet};
    SwitchableSetting<AppletMode> mii_edit_applet_mode{linkage, AppletMode::LLE, "mii_edit_applet_mode",
                                             Category::LibraryApplet};
    SwitchableSetting<AppletMode> web_applet_mode{linkage, AppletMode::HLE, "web_applet_mode",
                                        Category::LibraryApplet};
    Setting<AppletMode> shop_applet_mode{linkage, AppletMode::HLE, "shop_applet_mode",
                                         Category::LibraryApplet};
    SwitchableSetting<AppletMode> photo_viewer_applet_mode{
                                                 linkage, AppletMode::LLE, "photo_viewer_applet_mode", Category::LibraryApplet};
    SwitchableSetting<AppletMode> offline_web_applet_mode{linkage, AppletMode::LLE, "offline_web_applet_mode",
                                                Category::LibraryApplet};
    Setting<AppletMode> login_share_applet_mode{linkage, AppletMode::HLE, "login_share_applet_mode",
                                                Category::LibraryApplet};
    Setting<AppletMode> wifi_web_auth_applet_mode{
                                                  linkage, AppletMode::HLE, "wifi_web_auth_applet_mode", Category::LibraryApplet};
    Setting<AppletMode> my_page_applet_mode{linkage, AppletMode::LLE, "my_page_applet_mode",
                                            Category::LibraryApplet};
    SwitchableSetting<bool> enable_overlay{linkage, false, "enable_overlay", Category::LibraryApplet};

    // Audio
    SwitchableSetting<AudioEngine> sink_id{linkage,
#ifdef __ANDROID__
                                           AudioEngine::Sdl3,
#else
                                           AudioEngine::Auto,
#endif
                                           "output_engine", Category::Audio, Specialization::RuntimeList};
    SwitchableSetting<std::string> audio_output_device_id{
                                                          linkage, "auto", "output_device", Category::Audio, Specialization::RuntimeList};
    SwitchableSetting<std::string> audio_input_device_id{
                                                         linkage, "auto", "input_device", Category::Audio, Specialization::RuntimeList};
    SwitchableSetting<AudioMode, true> sound_index{
                                                   linkage,       AudioMode::Stereo,
                                                   "sound_index", Category::SystemAudio, Specialization::Default, true,
                                                   true};
    SwitchableSetting<u8, true> volume{linkage,
                                       100,
                                       0,
                                       200,
                                       "volume",
                                       Category::Audio,
                                       Specialization::Scalar | Specialization::Percentage,
                                       true,
                                       true};
    Setting<bool, false> audio_muted{
                                     linkage, false, "audio_muted", Category::Audio, Specialization::Default, true, true};
    Setting<bool, false> dump_audio_commands{
                                             linkage, false, "dump_audio_commands", Category::Audio, Specialization::Default, false};

    // Core
    SwitchableSetting<bool> use_multi_core{linkage, true, "use_multi_core", Category::Core};
    SwitchableSetting<MemoryLayout, true> memory_layout_mode{linkage,
                                                             MemoryLayout::Memory_4Gb,
                                                             "memory_layout_mode",
                                                             Category::Core,
                                                             Specialization::Default,
                                                             true};
    SwitchableSetting<bool> use_speed_limit{
                                            linkage, true, "use_speed_limit", Category::Core, Specialization::Paired, true, true};

    SwitchableSetting<u16, true> speed_limit{linkage,
                                             100,
                                             0,
                                             9999,
                                             "speed_limit",
                                             Category::Core,
                                             Specialization::Countable | Specialization::Percentage,
                                             true,
                                             true,
                                             &use_speed_limit};

    SwitchableSetting<u16, true> slow_speed_limit{linkage,
                                             50,
                                             0,
                                             9999,
                                             "slow_speed_limit",
                                             Category::Core,
                                             Specialization::Countable | Specialization::Percentage,
                                             true,
                                             true};

    SwitchableSetting<u16, true> turbo_speed_limit{linkage,
                                             200,
                                             0,
                                             9999,
                                             "turbo_speed_limit",
                                             Category::Core,
                                             Specialization::Countable | Specialization::Percentage,
                                             true,
                                             true};

    // The currently used speed mode.
    Setting<SpeedMode> current_speed_mode{linkage, SpeedMode::Standard, "current_speed_mode", Category::Core, Specialization::Default, false, true};

    SwitchableSetting<bool> sync_core_speed{linkage, false, "sync_core_speed", Category::Core,
                                            Specialization::Default};
    SwitchableSetting<bool> enable_cheats_by_default{linkage, true, "enable_cheats_by_default", Category::Core};

    // Cpu
    SwitchableSetting<CpuBackend, true> cpu_backend{linkage,
#ifdef HAS_NCE
                                                    CpuBackend::Nce,
#else
                                                    CpuBackend::Dynarmic,
#endif
                                                    CpuBackend::Dynarmic,
#ifdef HAS_NCE
                                                    CpuBackend::Nce,
#else
                                                    CpuBackend::Dynarmic,
#endif
                                                    "cpu_backend",
                                                    Category::Cpu};
    SwitchableSetting<CpuAccuracy, true> cpu_accuracy{linkage, CpuAccuracy::Auto,
                                                      "cpu_accuracy", Category::Cpu};
    SwitchableSetting<CpuClock> cpu_clock{linkage,
                                              CpuClock::Normal,
                                              "fast_cpu_time",
                                              Category::System,
                                              Specialization::Default,
                                              true,
                                              true};

    SwitchableSetting<bool> use_custom_cpu_ticks{linkage,
                                                 false,
                                                 "use_custom_cpu_ticks",
                                                 Category::Cpu,
                                                 Specialization::Paired,
                                                 true,
                                                 true};

    SwitchableSetting<u32, true> cpu_ticks{linkage,
                                           16000,
                                           77,
                                           65535,
                                           "cpu_ticks",
                                           Category::Cpu,
                                           Specialization::Countable,
                                           true,
                                           true,
                                           &use_custom_cpu_ticks};

    Setting<bool> cpuopt_page_tables{linkage, true, "cpuopt_page_tables", Category::CpuDebug};
    Setting<bool> cpuopt_block_linking{linkage, true, "cpuopt_block_linking", Category::CpuDebug};
    Setting<bool> cpuopt_return_stack_buffer{linkage, true, "cpuopt_return_stack_buffer",
                                             Category::CpuDebug};
    Setting<bool> cpuopt_fast_dispatcher{linkage, true, "cpuopt_fast_dispatcher",
                                         Category::CpuDebug};
    Setting<bool> cpuopt_context_elimination{linkage, true, "cpuopt_context_elimination",
                                             Category::CpuDebug};
    Setting<bool> cpuopt_const_prop{linkage, true, "cpuopt_const_prop", Category::CpuDebug};
    Setting<bool> cpuopt_misc_ir{linkage, true, "cpuopt_misc_ir", Category::CpuDebug};
    Setting<bool> cpuopt_reduce_misalign_checks{linkage, true, "cpuopt_reduce_misalign_checks",
                                                Category::CpuDebug};
    SwitchableSetting<bool> cpuopt_fastmem{linkage, true, "cpuopt_fastmem", Category::CpuDebug};
    SwitchableSetting<bool> cpuopt_fastmem_exclusives{linkage, true, "cpuopt_fastmem_exclusives",
                                                      Category::CpuDebug};
    Setting<bool> cpuopt_recompile_exclusives{linkage, true, "cpuopt_recompile_exclusives",
                                              Category::CpuDebug};
    Setting<bool> cpuopt_ignore_memory_aborts{linkage, true, "cpuopt_ignore_memory_aborts",
                                              Category::CpuDebug};

    SwitchableSetting<bool> cpuopt_unsafe_host_mmu{linkage,
#if !defined(__APPLE__) && !defined(__linux__) && !defined(__ANDROID__) && !defined(_WIN32)
                                        false,
#else
                                        true,
#endif
                                        "cpuopt_unsafe_host_mmu",
                                        Category::CpuUnsafe};
    SwitchableSetting<bool> cpuopt_unsafe_unfuse_fma{linkage, true, "cpuopt_unsafe_unfuse_fma",
                                                     Category::CpuUnsafe};
    SwitchableSetting<bool> cpuopt_unsafe_reduce_fp_error{
                                                          linkage, true, "cpuopt_unsafe_reduce_fp_error", Category::CpuUnsafe};
    SwitchableSetting<bool> cpuopt_unsafe_ignore_standard_fpcr{
                                                               linkage, true, "cpuopt_unsafe_ignore_standard_fpcr", Category::CpuUnsafe};
    SwitchableSetting<bool> cpuopt_unsafe_inaccurate_nan{
                                                         linkage, true, "cpuopt_unsafe_inaccurate_nan", Category::CpuUnsafe};
    SwitchableSetting<bool> cpuopt_unsafe_fastmem_check{
                                                        linkage, true, "cpuopt_unsafe_fastmem_check", Category::CpuUnsafe};
    SwitchableSetting<bool> cpuopt_unsafe_ignore_global_monitor{
                                                                linkage, true, "cpuopt_unsafe_ignore_global_monitor", Category::CpuUnsafe};

    // Renderer
    SwitchableSetting<RendererBackend, true> renderer_backend{linkage,
#if defined(__sun__) || defined(__managarm__)
        RendererBackend::OpenGL_GLSL,
#else
        RendererBackend::Vulkan,
#endif
        "backend", Category::Renderer};
    SwitchableSetting<u32> vulkan_device{linkage, 0, "vulkan_device", Category::Renderer, Specialization::RuntimeList};

    // Graphics Settings
    ResolutionScalingInfo resolution_info{};
    SwitchableSetting<ResolutionSetup> resolution_setup{linkage, ResolutionSetup::Res1X,
                                                        "resolution_setup", Category::Renderer};

    SwitchableSetting<VSyncMode, true> vsync_mode{linkage,
                                                  VSyncMode::Fifo,
                                                  "use_vsync",
                                                  Category::Renderer,
                                                  Specialization::RuntimeList,
                                                  true,
                                                  true};

    SwitchableSetting<ScalingFilter> scaling_filter{linkage,
                                                    ScalingFilter::NearestNeighbor,
                                                    "scaling_filter",
                                                    Category::Renderer,
                                                    Specialization::Default,
                                                    true,
                                                    true};
    SwitchableSetting<int, true> fsr_sharpening_slider{linkage,
#ifdef __ANDROID__
                                                       0,
#else
                                                       25,
#endif
                                                       0,
                                                       200,
                                                       "fsr_sharpening_slider",
                                                       Category::Renderer,
                                                       Specialization::Scalar |
                                                           Specialization::Percentage,
                                                       true,
                                                       true};
    SwitchableSetting<AspectRatio, true> aspect_ratio{linkage,
                                                      AspectRatio::R16_9,
                                                      "aspect_ratio",
                                                      Category::Renderer,
                                                      Specialization::Default,
                                                      true,
                                                      true};

    SwitchableSetting<AntiAliasing> anti_aliasing{linkage,
                                                  AntiAliasing::None,
                                                  "anti_aliasing",
                                                  Category::Renderer,
                                                  Specialization::Default,
                                                  true,
                                                  true};

    SwitchableSetting<std::string> post_shader_chain{linkage,
                                                     std::string(),
                                                     "post_shader_chain",
                                                     Category::Renderer,
                                                     Specialization::Default,
                                                     true,
                                                     true};

    SwitchableSetting<std::string> post_shader_preset{linkage,
                                                      std::string(),
                                                      "post_shader_preset",
                                                      Category::Renderer,
                                                      Specialization::Default,
                                                      true,
                                                      true};

    SwitchableSetting<bool> post_shader_enabled{linkage,
                                                true,
                                                "post_shader_enabled",
                                                Category::Renderer,
                                                Specialization::Default,
                                                true,
                                                true};

    SwitchableSetting<bool> frame_gen{linkage, false, "frame_gen", Category::Renderer,
                                      Specialization::Default, true, false};

    SwitchableSetting<u32, true> frame_gen_multiplier{linkage,
                                                      2,
                                                      2,
                                                      4,
                                                      "frame_gen_multiplier",
                                                      Category::Renderer,
                                                      Specialization::Countable,
                                                      true,
                                                      false,
                                                      &frame_gen};

    SwitchableSetting<u32, true> frame_gen_target_rate{linkage,
                                                       0,
                                                       0,
                                                       240,
                                                       "frame_gen_target_rate",
                                                       Category::Renderer,
                                                       Specialization::Countable,
                                                       true,
                                                       true,
                                                       &frame_gen};

    SwitchableSetting<bool> frame_gen_flow_scale_auto{linkage,
                                                      true,
                                                      "frame_gen_flow_scale_auto",
                                                      Category::Renderer,
                                                      Specialization::Default,
                                                      true,
                                                      false,
                                                      &frame_gen};

    SwitchableSetting<u32, true> frame_gen_flow_scale{linkage,
                                                      75,
                                                      25,
                                                      100,
                                                      "frame_gen_flow_scale",
                                                      Category::Renderer,
                                                      Specialization::Countable |
                                                          Specialization::Percentage,
                                                      true,
                                                      true,
                                                      &frame_gen};

    SwitchableSetting<u32, true> frame_gen_queue_target{linkage,
                                                        0,
                                                        0,
                                                        2,
                                                        "frame_gen_queue_target",
                                                        Category::Renderer,
                                                        Specialization::Countable,
                                                        true,
                                                        false,
                                                        &frame_gen};

    SwitchableSetting<bool> frame_gen_dump_flow{linkage, false, "frame_gen_dump_flow",
                                                Category::Renderer};

    SwitchableSetting<bool> use_asynchronous_gpu_emulation{linkage, true, "use_asynchronous_gpu_emulation",
                                                           Category::Renderer};
    // *nix platforms may have issues with the borderless windowed fullscreen mode.
    // Default to exclusive fullscreen on these platforms for now.
    SwitchableSetting<FullscreenMode, true> fullscreen_mode{linkage,
#ifdef _WIN32
                                                            FullscreenMode::Borderless,
#else
                                                            FullscreenMode::Exclusive,
#endif
                                                            "fullscreen_mode",
                                                            Category::Renderer,
                                                            Specialization::Default,
                                                            true,
                                                            true};

    SwitchableSetting<u8, false> bg_red{
                                        linkage, 0, "bg_red", Category::Renderer, Specialization::Default, true, true};
    SwitchableSetting<u8, false> bg_green{
                                          linkage, 0, "bg_green", Category::Renderer, Specialization::Default, true, true};
    SwitchableSetting<u8, false> bg_blue{
                                         linkage, 0, "bg_blue", Category::Renderer, Specialization::Default, true, true};

    SwitchableSetting<GpuAccuracy, true> gpu_accuracy{linkage,
#ifdef __ANDROID__
                                                      GpuAccuracy::Low,
#else
                                                      GpuAccuracy::High,
#endif
                                                      "gpu_accuracy",
                                                      Category::RendererAdvanced,
                                                      Specialization::Default,
                                                      true,
                                                      true};

    GpuAccuracy current_gpu_accuracy{GpuAccuracy::High};

    SwitchableSetting<DmaAccuracy, true> dma_accuracy{linkage,
                                                      DmaAccuracy::Default,
                                                      "dma_accuracy",
                                                      Category::RendererAdvanced,
                                                      Specialization::Default,
                                                      true,
                                                      true};

    SwitchableSetting<GpuFenceBehavior, true> gpu_fence_behavior{linkage,
                                                                 GpuFenceBehavior::Default,
                                                                 GpuFenceBehavior::Default,
                                                                 GpuFenceBehavior::Accurate,
                                                                 "gpu_fence_behavior",
                                                                 Category::RendererAdvanced,
                                                                 Specialization::Default,
                                                                 true,
                                                                 true};

    SwitchableSetting<VramUsageMode, true> vram_usage_mode{linkage,
                                                           VramUsageMode::Conservative,
                                                           "vram_usage_mode",
                                                           Category::RendererAdvanced};

    SwitchableSetting<NvdecEmulation> nvdec_emulation{linkage, NvdecEmulation::Cpu,
                                                      "nvdec_emulation", Category::RendererAdvanced};

    SwitchableSetting<AnisotropyMode, true> max_anisotropy{linkage,
#ifdef __ANDROID__
                                                           AnisotropyMode::Default,
#else
                                                           AnisotropyMode::Automatic,
#endif
                                                           "max_anisotropy",
                                                           Category::RendererAdvanced};
    SwitchableSetting<AstcDecodeMode, true> accelerate_astc{linkage,
                                                            AstcDecodeMode::Gpu,
                                                            "accelerate_astc",
                                                            Category::RendererAdvanced};

    SwitchableSetting<FramePacingMode, true> frame_pacing_mode{linkage,
                                                               FramePacingMode::Target_Auto,
                                                               FramePacingMode::Target_Auto,
                                                               FramePacingMode::Target_120,
                                                               "frame_pacing_mode",
                                                               Category::RendererAdvanced,
                                                               Specialization::Default,
                                                               true,
                                                               true};

    // eden-kledd v2 golden: BC7 by default (Melos's tested setup, saves video memory)
    // [Kledd] Android: phone GPUs read ASTC natively and have no BC formats -> upstream default
    SwitchableSetting<AstcRecompression, true> astc_recompression{linkage,
#ifdef __ANDROID__
                                                                  AstcRecompression::Uncompressed,
#else
                                                                  AstcRecompression::Bc7,
#endif
                                                                  "astc_recompression",
                                                                  Category::RendererAdvanced};


    SwitchableSetting<bool> sync_memory_operations{linkage,
                                                   false,
                                                   "sync_memory_operations",
                                                   Category::RendererAdvanced,
                                                   Specialization::Default,
                                                   true,
                                                   true};

    SwitchableSetting<bool> renderer_force_max_clock{linkage, false, "force_max_clock",
                                                     Category::RendererAdvanced};

    SwitchableSetting<bool> use_disk_shader_cache{linkage, true, "use_disk_shader_cache",
                                                  Category::RendererAdvanced};

    SwitchableSetting<bool> use_vulkan_driver_pipeline_cache{
        linkage, true, "use_vulkan_driver_pipeline_cache", Category::RendererAdvanced,
        Specialization::Default};

    SwitchableSetting<bool> enable_compute_pipelines{linkage, false, "enable_compute_pipelines",
                                                     Category::RendererAdvanced};

    SwitchableSetting<bool> use_video_framerate{linkage, false, "use_video_framerate",
                                                Category::RendererAdvanced};

    SwitchableSetting<bool> use_reactive_flushing{linkage,
#ifdef __ANDROID__
                                                  false,
#else
                                                  true,
#endif
                                                  "use_reactive_flushing",
                                                  Category::RendererAdvanced};

    SwitchableSetting<bool> barrier_feedback_loops{linkage, true, "barrier_feedback_loops",
                                                   Category::RendererAdvanced};

    SwitchableSetting<bool> enable_buffer_history{linkage,
                                                  false,
                                                  "enable_buffer_history",
                                                  Category::RendererAdvanced,
                                                  Specialization::Default,
                                                  true,
                                                  true};

#ifdef __ANDROID__
    SwitchableSetting<bool> use_optimized_vertex_buffers{linkage,
                                                 false,
                                                 "use_optimized_vertex_buffers",
                                                 Category::RendererAdvanced,
                                                 Specialization::Default,
                                                 true,
                                                 true};
#endif

    // Renderer Hacks //
    SwitchableSetting<GpuClock> gpu_clock{linkage,
                                          GpuClock::Boost,
                                          "fast_gpu_time",
                                          Category::System,
                                          Specialization::Default,
                                          true,
                                          true};

    SwitchableSetting<bool> skip_cpu_inner_invalidation{linkage,
                                                        false,
                                                        "skip_cpu_inner_invalidation",
                                                        Category::RendererHacks,
                                                        Specialization::Default,
                                                        true,
                                                        true};
    SwitchableSetting<bool> nce_invalidation_gpu_readback{
        linkage, false, "nce_invalidation_gpu_readback", Category::RendererHacks};
    SwitchableSetting<bool> async_presentation{linkage,
#ifdef __ANDROID__
                                               true,
#else
                                               false,
#endif
                                               "async_presentation", Category::RendererHacks};

    SwitchableSetting<bool> fix_bloom_effects{linkage, false, "fix_bloom_effects",
                                                     Category::RendererHacks};

    // eden-kledd: log small DMA image-to-buffer readbacks (scan visor investigation)
    SwitchableSetting<bool> kledd_dma_readback_log{linkage, false, "kledd_dma_readback_log",
                                                   Category::RendererHacks};
    // eden-kledd: log frames that take too long, with texture/pipeline work done in them
    SwitchableSetting<bool> kledd_frame_log{linkage, false, "kledd_frame_log",
                                            Category::RendererHacks};
    // eden-kledd: MP4 Beyond 1.1.0 shot probe, writes log/kledd_shot_probe.txt (log only)
    SwitchableSetting<bool> kledd_shot_probe{linkage, false, "kledd_shot_probe",
                                             Category::RendererHacks};
    // eden-kledd: keep recently used textures longer before the garbage collector deletes them
    SwitchableSetting<bool> kledd_gentle_gc{linkage, false, "kledd_gentle_gc",
                                            Category::RendererHacks};
    // eden-kledd "D" preset (Nov 3 2026 tests): delta upload on, early buffer release off,
    // texture cleanup keep 5 s, async unswizzle GPU / Normal are locked in code. Their settings
    // stay defined (hidden in the UI) only so existing config files still load cleanly.
    // eden-kledd: okboomerxd's z-group delta upload for big streamed textures (Prime 4).
    // v2 golden: off by default; with it on, textures go black after doors in every test
    // (docs/logs/delta-upload.md), with it off never
    SwitchableSetting<bool> kledd_delta_upload{linkage, false, "kledd_delta_upload",
                                               Category::RendererHacks};
    // eden-kledd: with delta upload, re-read one z group of a watched pool per frame in the
    // background (catches writes the watch missed: black/stale textures in Prime 4)
    SwitchableSetting<bool> kledd_delta_refresh{linkage, true, "kledd_delta_refresh",
                                                Category::RendererHacks};
    // eden-kledd: with async unswizzle GPU, hand big deltas (>= 16 MiB) to the GPU unswizzle
    // queue. Off = do them on the spot, as in CPU mode (test for the black textures)
    SwitchableSetting<bool> kledd_delta_async{linkage, true, "kledd_delta_async",
                                              Category::RendererHacks};
    // eden-kledd: background refresh speed = z groups re-read per frame, spread round-robin
    // over the watched pools (1 = the old one-per-frame pace)
    SwitchableSetting<u32, true> kledd_delta_refresh_speed{linkage,           4, 1, 16,
                                                           "kledd_delta_refresh_speed",
                                                           Category::RendererHacks,
                                                           Specialization::Countable};
    // eden-kledd: hand the frame buffer back right after compose (Eden #4548) instead of on the
    // next compose. Off = the older behaviour, where the game can't queue frames as far ahead.
    SwitchableSetting<bool> kledd_early_buffer_release{linkage, false,
                                                       "kledd_early_buffer_release",
                                                       Category::RendererHacks};
    // eden-kledd: okboomerxd's audio hold. While the game is stalled (waiting for the GPU, or late
    // with its audio updates) the audio pauses instead of looping a buffer (the buzz).
    SwitchableSetting<bool> kledd_audio_hold{linkage, true, "kledd_audio_hold",
                                             Category::RendererHacks};
    // eden-kledd: John's resumable texture cleanup sweep (Unified-GC branch). Off = the 5 s
    // cleanup with the old walk from the oldest image every frame. v2 golden: off by default.
    SwitchableSetting<bool> kledd_resumable_gc{linkage, false, "kledd_resumable_gc",
                                               Category::RendererHacks};
    // eden-kledd: Eden PR #4640, cheat writes that change nothing are skipped and only writes to
    // code drop translated code. Off = the old behaviour (slower over long sessions with cheats).
    SwitchableSetting<bool> kledd_cheat_write_fix{linkage, true, "kledd_cheat_write_fix",
                                                  Category::RendererHacks};
    // eden-kledd: descriptor stride fix by Amicuchu (Eden PR #4549), as a toggle for testing
    SwitchableSetting<bool> kledd_descriptor_stride_fix{linkage, true,
                                                        "kledd_descriptor_stride_fix",
                                                        Category::RendererHacks};
    // eden-kledd: max descriptors per dynamically indexed array (Eden default 1024)
    SwitchableSetting<u32, true> kledd_descriptor_max{linkage,           256, 32, 1024,
                                                      "kledd_descriptor_max",
                                                      Category::RendererHacks,
                                                      Specialization::Countable};
    // eden-kledd: keep unused textures at least this many seconds (0 = off, count frames)
    SwitchableSetting<u32, true> kledd_gc_seconds{linkage,           5,   0, 120,
                                                  "kledd_gc_seconds", Category::RendererHacks,
                                                  Specialization::Countable};
    // eden-kledd: with BC7 recompression + GPU ASTC decoding, encode BC7 on the GPU (v2 golden: on)
    SwitchableSetting<bool> kledd_gpu_bc7{linkage,
#ifdef __ANDROID__
                                          false, // [Kledd] Android: no BC7 on phone GPUs
#else
                                          true,
#endif
                                          "kledd_gpu_bc7",
                                          Category::RendererHacks};

    // [Kledd] PowerVR: ABGR8 formats can't be storage images there. On: use the byte-identical
    // RGBA8 format instead, and never ask for storage on a format that can't do it.
    // No effect on GPUs where ABGR8 storage works (PC).
    SwitchableSetting<bool> kledd_storage_format_fix{linkage, true, "kledd_storage_format_fix",
                                                     Category::RendererHacks};

    // [Kledd] Probe: save the finished game frame (offscreen, before the screen/swapchain) as
    // log/kledd_frame_*.bmp after ~5, 10 and 20 s of frames.
    SwitchableSetting<bool> kledd_frame_dump{linkage,
#ifdef __ANDROID__
                                             true,
#else
                                             false,
#endif
                                             "kledd_frame_dump", Category::RendererHacks};

    // [Kledd] PowerVR test: don't use 8-bit index buffers (VK_EXT_index_type_uint8). Quads get
    // 16-bit index lists, games' 8-bit indices get converted. Restart the game after changing.
    SwitchableSetting<bool> kledd_no_uint8_indices{linkage,
#ifdef __ANDROID__
                                                   true,
#else
                                                   false,
#endif
                                                   "kledd_no_uint8_indices",
                                                   Category::RendererHacks};

    // [Kledd] Test: read/upload this many extra bytes past each vertex buffer's limit, in case
    // the last vertex's data gets cut off (broken 4th quad corner). 0 = off.
    SwitchableSetting<u32, true> kledd_vertex_pad{linkage,
#ifdef __ANDROID__
                                                  0,
#else
                                                  0,
#endif
                                                  0, 4096, "kledd_vertex_pad",
                                                  Category::RendererHacks};

    // [Kledd] PowerVR test: draw small triangle-list/quad draws (<= 4096 vertices, one instance)
    // as a plain vertex list without an index buffer, so the GPU never reuses a corner.
    SwitchableSetting<bool> kledd_deindex{linkage,
#ifdef __ANDROID__
                                          false,
#else
                                          false,
#endif
                                          "kledd_deindex", Category::RendererHacks};

    // [Kledd] PowerVR test: create the Vulkan device without robustBufferAccess (Kenji-NX/Ryujinx
    // only enables it on NVIDIA).
    SwitchableSetting<bool> kledd_no_robust_buffer{linkage,
#ifdef __ANDROID__
                                                   false,
#else
                                                   false,
#endif
                                                   "kledd_no_robust_buffer",
                                                   Category::RendererHacks};

    // [Kledd] PowerVR test: never hand Vulkan a negative-height (flipped) viewport; flip Y in the
    // last vertex-stage shader instead.
    SwitchableSetting<bool> kledd_shader_yflip{linkage,
#ifdef __ANDROID__
                                               false,
#else
                                               false,
#endif
                                               "kledd_shader_yflip", Category::RendererHacks};

    // [Kledd] PowerVR test: end the render pass after every draw, so the tiler finishes each
    // draw on its own (slow; diagnostic only).
    SwitchableSetting<bool> kledd_draw_own_pass{linkage, false, "kledd_draw_own_pass",
                                                Category::RendererHacks};

    // [Kledd] PowerVR test: vertex shaders write position/varyings into private copies and store
    // each whole vector to the real outputs once at the end.
    SwitchableSetting<bool> kledd_whole_outputs{linkage, false, "kledd_whole_outputs",
                                                Category::RendererHacks};

    // [Kledd] PowerVR test: no SPV_KHR_float_controls execution modes in shaders (Kenji-NX emits
    // none).
    SwitchableSetting<bool> kledd_no_float_controls{linkage, false, "kledd_no_float_controls",
                                                    Category::RendererHacks};

    // [Kledd] PowerVR test: drop every Vulkan extension Kenji-NX never enables (provoking vertex,
    // maintenance5-8, push descriptors, transform feedback, line rasterization, color write
    // enable, border color swizzle, quad control, cubic filters).
    SwitchableSetting<bool> kledd_kenji_mode{linkage, false, "kledd_kenji_mode",
                                             Category::RendererHacks};
    SwitchableSetting<bool> kledd_no_provoking_vertex{linkage, false, "kledd_no_provoking_vertex",
                                                      Category::RendererHacks};
    SwitchableSetting<bool> kledd_no_maintenance{linkage, false, "kledd_no_maintenance",
                                                 Category::RendererHacks};
    SwitchableSetting<bool> kledd_no_push_descriptor{linkage, false, "kledd_no_push_descriptor",
                                                     Category::RendererHacks};
    // [Kledd] Corner probe: fragment shaders paint their first varying as color (uv view);
    // the ids variant also makes vertex shaders write a fixed color per corner.
    SwitchableSetting<bool> kledd_probe_uv{linkage, false, "kledd_probe_uv",
                                           Category::RendererHacks};
    SwitchableSetting<bool> kledd_probe_ids{linkage, false, "kledd_probe_ids",
                                            Category::RendererHacks};
    // [Kledd] PowerVR test: declare gl_Position inside a gl_PerVertex block like Kenji-NX.
    SwitchableSetting<bool> kledd_pervertex{linkage, false, "kledd_pervertex",
                                            Category::RendererHacks};
    // [Kledd] Android switchboard: allow several test switches on at once.
    Setting<bool> kledd_switchboard_multi{linkage, false, "kledd_switchboard_multi",
                                          Category::RendererHacks};

    // [Kledd] PowerVR last-vertex test (needs kledd_deindex): 0 = off, 1 = append one zero-area
    // triangle (3 vertices), 2 = append two (6 vertices) after each de-indexed draw.
    SwitchableSetting<u32, true> kledd_deindex_pad{linkage,
#ifdef __ANDROID__
                                                   0,
#else
                                                   0,
#endif
                                                   0, 2, "kledd_deindex_pad",
                                                   Category::RendererHacks};

    // [Kledd] PowerVR test: give each draw a fresh copy of its small vertex buffers (<= 64 KiB) in
    // the stream buffer. 0 = off (normal Eden), 1 = fresh copy starting on a 64-byte boundary,
    // 2 = fresh copy starting 4 bytes past a 64-byte boundary (so a stride-20 quad's 4th corner
    // no longer straddles a 64-byte line).
    SwitchableSetting<u32, true> kledd_vertex_stream{linkage,
#ifdef __ANDROID__
                                                     0,
#else
                                                     0,
#endif
                                                     0, 2, "kledd_vertex_stream",
                                                     Category::RendererHacks};

    // [Kledd] PowerVR test: uniform buffers up to 64 KiB always go through the stream buffer
    // (a fresh copy per draw) instead of the shared cached buffer updated between draws.
    SwitchableSetting<bool> kledd_ubo_always_stream{linkage,
#ifdef __ANDROID__
                                                    false,
#else
                                                    false,
#endif
                                                    "kledd_ubo_always_stream",
                                                    Category::RendererHacks};

    // [Kledd] PowerVR test: build a fresh 32-bit quad index list per draw in the upload stream
    // buffer instead of using the shared quad index buffer (QuadArrayIndexBuffer).
    SwitchableSetting<bool> kledd_quad_fresh_indices{linkage,
#ifdef __ANDROID__
                                                     true,
#else
                                                     false,
#endif
                                                     "kledd_quad_fresh_indices",
                                                     Category::RendererHacks};

    SwitchableSetting<bool> emulate_bgr565{linkage, false, "emulate_bgr565",
                                            Category::RendererHacks};

    SwitchableSetting<bool> use_asynchronous_shaders{linkage, false, "use_asynchronous_shaders",
                                                     Category::RendererHacks};

    SwitchableSetting<GpuUnswizzleChunk> gpu_unswizzle_chunk_size{linkage,
                                                  GpuUnswizzleChunk::Normal,
                                                  "gpu_unswizzle_chunk_size",
                                                  Category::RendererHacks,
                                                  Specialization::Default};

    // [Kledd] Android: GPU unswizzle is a PC lab feature, untested on phones -> off
    SwitchableSetting<AsyncUnswizzleMode> async_unswizzle_mode{linkage,
#ifdef __ANDROID__
                                                  AsyncUnswizzleMode::Off,
#else
                                                  AsyncUnswizzleMode::Gpu,
#endif
                                                  "async_unswizzle_mode",
                                                  Category::RendererHacks,
                                                  Specialization::Default};

    SwitchableSetting<ExtendedDynamicState> dyna_state{linkage,
#if defined(__ANDROID__)
                                           ExtendedDynamicState::Disabled,
#elif defined(__APPLE__)
                                           ExtendedDynamicState::Disabled,
#else
                                           ExtendedDynamicState::EDS2,
#endif
                                           "dyna_state",
                                           Category::RendererExtensions};

    SwitchableSetting<u32, true> sample_shading{linkage,
                                                0,
                                                0,
                                                100,
                                                "sample_shading_fraction",
                                                Category::RendererExtensions,
                                                Specialization::Scalar};

    SwitchableSetting<bool> vertex_input_dynamic_state{linkage,
#ifdef __ANDROID__
                                                       false,
#else
                                                       true,
#endif
                                                       "vertex_input_dynamic_state", Category::RendererExtensions};

    Setting<bool> renderer_debug{linkage, false, "debug", Category::RendererDebug};
    Setting<bool> renderer_shader_feedback{linkage, false, "shader_feedback",
                                           Category::RendererDebug};
    Setting<bool> enable_nsight_aftermath{linkage, false, "nsight_aftermath",
                                          Category::RendererDebug};
    Setting<bool> disable_shader_loop_safety_checks{
                                                    linkage, false, "disable_shader_loop_safety_checks", Category::RendererDebug};
    Setting<bool> enable_renderdoc_hotkey{linkage, false, "renderdoc_hotkey",
                                          Category::RendererDebug};
#if defined(__ANDROID__) && defined(ARCHITECTURE_arm64)
    // Debug override for automatic BCn patching detection
    Setting<bool> patch_old_qcom_drivers{linkage, false, "patch_old_qcom_drivers",
                                         Category::RendererDebug};
#endif
    SwitchableSetting<bool> disable_buffer_reorder{linkage, false, "disable_buffer_reorder",
                                         Category::RendererDebug,
                                         Specialization::Default,
                                                         true,
                                                         true};

    // System
    SwitchableSetting<Language, true> language_index{linkage,
                                                     Language::EnglishAmerican,
                                                     "language_index",
                                                     Category::System};
    SwitchableSetting<Region, true> region_index{linkage, Region::Usa, "region_index", Category::System};
    SwitchableSetting<TimeZone, true> time_zone_index{linkage, TimeZone::Auto, "time_zone_index", Category::System};
    Setting<u32> serial_battery{linkage, 0, "serial_battery", Category::Debugging};
    Setting<u32> serial_unit{linkage, 0, "serial_unit", Category::Debugging};
    // Measured in seconds since epoch
    SwitchableSetting<bool> custom_rtc_enabled{linkage, false, "custom_rtc_enabled", Category::System, Specialization::Paired, true, true};
    SwitchableSetting<s64> custom_rtc{
                                      linkage, 0,    "custom_rtc",       Category::System, Specialization::Time,
                                      false,   true, &custom_rtc_enabled};
    SwitchableSetting<s64, true> custom_rtc_offset{linkage,
                                                   0,
                                                   (std::numeric_limits<s64>::min)(),
                                                   (std::numeric_limits<s64>::max)(),
                                                   "custom_rtc_offset",
                                                   Category::System,
                                                   Specialization::Countable,
                                                   true,
                                                   true};
    SwitchableSetting<bool> rng_seed_enabled{
                                             linkage, false, "rng_seed_enabled", Category::System, Specialization::Paired, true, true};
    SwitchableSetting<u32> rng_seed{
                                    linkage, 0,    "rng_seed",       Category::System, Specialization::Hex,
                                    true,    true, &rng_seed_enabled};
    Setting<std::string> device_name{
        linkage, "Eden", "device_name", Category::System, Specialization::Default, true, true};

    Setting<s32> current_user{linkage, 0, "current_user", Category::System};

    SwitchableSetting<ConsoleMode> use_docked_mode{linkage,
#ifdef __ANDROID__
                                                   ConsoleMode::Handheld,
#else
                                                   ConsoleMode::Docked,
#endif
                                                   "use_docked_mode",
                                                   Category::System,
                                                   Specialization::Radio,
                                                   true,
                                                   true};

    // Controls
    InputSetting<std::array<PlayerInput, 10>> players;
    Setting<bool> disable_wgi_xinput{
        linkage, false, "disable_wgi_xinput", Category::Controls, Specialization::Default,
// Only read/write disable_wgi_xinput on Windows platforms
#ifdef _WIN32
        true
#else
        false
#endif
    };
    Setting<bool> enable_raw_input{
        linkage, false, "enable_raw_input", Category::Controls, Specialization::Default,
// Only read/write enable_raw_input on Windows platforms
#ifdef _WIN32
        true
#else
        false
#endif
    };
    Setting<bool> controller_navigation{linkage, true, "controller_navigation", Category::Controls};
    Setting<bool> enable_joycon_driver{linkage, true, "enable_joycon_driver", Category::Controls};
    Setting<bool> enable_procon_driver{linkage, false, "enable_procon_driver", Category::Controls};

    SwitchableSetting<bool> vibration_enabled{linkage, true, "vibration_enabled",
                                              Category::Controls};
    SwitchableSetting<bool> enable_accurate_vibrations{linkage, false, "enable_accurate_vibrations",
                                                       Category::Controls};

    SwitchableSetting<bool> motion_enabled{linkage, true, "motion_enabled", Category::Controls};
    Setting<std::string> udp_input_servers{linkage, "127.0.0.1:26760", "udp_input_servers",
                                           Category::Controls};
    Setting<bool> enable_udp_controller{linkage, false, "enable_udp_controller",
                                        Category::Controls};

    Setting<bool> pause_tas_on_load{linkage, true, "pause_tas_on_load", Category::Controls};
    Setting<bool> tas_enable{linkage, false, "tas_enable", Category::Controls};
    Setting<bool> tas_loop{linkage, false, "tas_loop", Category::Controls};
    Setting<bool> tas_show_recording_dialog{linkage, true, "tas_show_recording_dialog", Category::Controls};

    Setting<bool> mouse_panning{
                                linkage, false, "mouse_panning", Category::Controls, Specialization::Default, false};
    Setting<u8, true> mouse_panning_sensitivity{
                                                linkage, 50, 1, 100, "mouse_panning_sensitivity", Category::Controls};
    Setting<bool> mouse_enabled{linkage, false, "mouse_enabled", Category::Controls};

    Setting<u8, true> mouse_panning_x_sensitivity{
                                                  linkage, 50, 1, 100, "mouse_panning_x_sensitivity", Category::Controls};
    Setting<u8, true> mouse_panning_y_sensitivity{
                                                  linkage, 50, 1, 100, "mouse_panning_y_sensitivity", Category::Controls};
    Setting<u8, true> mouse_panning_deadzone_counterweight{
                                                           linkage, 20, 0, 100, "mouse_panning_deadzone_counterweight", Category::Controls};
    Setting<u8, true> mouse_panning_decay_strength{
                                                   linkage, 18, 0, 100, "mouse_panning_decay_strength", Category::Controls};
    Setting<u8, true> mouse_panning_min_decay{
                                              linkage, 6, 0, 100, "mouse_panning_min_decay", Category::Controls};
    // eden-kledd: in mouse panning mode, send mouse movement as gyro (motion) instead of stick
    Setting<bool> kledd_mouse_gyro{linkage, false, "kledd_mouse_gyro", Category::Controls};
    // eden-kledd: put horizontal mouse movement on gyro Z (yaw) instead of gyro Y
    Setting<bool> kledd_mouse_gyro_yaw_z{linkage, true, "kledd_mouse_gyro_yaw_z",
                                         Category::Controls};
    // eden-kledd: mouse gyro smoothing, number of 5 ms updates averaged (1 = off)
    Setting<u8, true> kledd_mouse_gyro_smoothing{linkage, 1, 1, 8, "kledd_mouse_gyro_smoothing",
                                                 Category::Controls};
    // eden-kledd: mouse gyro also reports gravity (v1 behaviour). Off = no gravity, so Eden's
    // drift correction can't pull the aim back toward level
    Setting<bool> kledd_mouse_gyro_gravity{linkage, true, "kledd_mouse_gyro_gravity2",
                                           Category::Controls};
    // eden-kledd: flip the direction of the world-vertical yaw correction (test toggle)
    Setting<bool> kledd_mouse_gyro_tilt_flip{linkage, false, "kledd_mouse_gyro_tilt_flip",
                                             Category::Controls};
    // eden-kledd: when the imaginary controller hits its up/down limit, re-sync Eden's orientation
    Setting<bool> kledd_mouse_gyro_auto_level{linkage, true, "kledd_mouse_gyro_auto_level",
                                              Category::Controls};
    // eden-kledd: skip Eden's drift correction / bias learning for mouse motion
    Setting<bool> kledd_mouse_gyro_no_fusion{linkage, false, "kledd_mouse_gyro_no_fusion",
                                             Category::Controls};
    // eden-kledd: average the mouse gyro over the game's last frame instead of a fixed window
    Setting<bool> kledd_mouse_gyro_frame_avg{linkage, true, "kledd_mouse_gyro_frame_avg",
                                             Category::Controls};
    // eden-kledd: absolute mouse gyro (cursor mode): the mouse position in the game window sets
    // the imaginary controller's angle; the cursor is kept inside the window instead of centered
    Setting<bool> kledd_mouse_gyro_absolute{linkage, false, "kledd_mouse_gyro_absolute",
                                            Category::Controls};
    // eden-kledd: absolute mode calibration: degrees of tilt at the left/right and top/bottom edge
    Setting<u8, true> kledd_mouse_gyro_abs_range_x{linkage, 30, 1, 90,
                                                   "kledd_mouse_gyro_abs_range_x",
                                                   Category::Controls};
    Setting<u8, true> kledd_mouse_gyro_abs_range_y{linkage, 17, 1, 75,
                                                   "kledd_mouse_gyro_abs_range_y",
                                                   Category::Controls};
    // eden-kledd: absolute mode: instead of the degree boxes, take Metroid Prime 4's in-game
    // cursor aiming sensitivity (0-100) and compute the edge angle from it:
    // degrees = 692 / (sensitivity + 11.5), measured by Melos at 0, 26, 45, 75 and 100
    Setting<bool> kledd_mouse_gyro_abs_from_game{linkage, true, "kledd_mouse_gyro_abs_from_game",
                                                 Category::Controls};
    Setting<u8, true> kledd_mouse_gyro_game_sens_x{linkage, 50, 0, 100,
                                                   "kledd_mouse_gyro_game_sens_x",
                                                   Category::Controls};
    Setting<u8, true> kledd_mouse_gyro_game_sens_y{linkage, 50, 0, 100,
                                                   "kledd_mouse_gyro_game_sens_y",
                                                   Category::Controls};
    // eden-kledd: absolute mode: show the real mouse cursor (for calibration)
    Setting<bool> kledd_mouse_gyro_abs_show_cursor{linkage, false,
                                                   "kledd_mouse_gyro_abs_show_cursor",
                                                   Category::Controls};
    // eden-kledd: write log/kledd_mouse_gyro.txt (probe)
    Setting<bool> kledd_mouse_gyro_probe{linkage, false, "kledd_mouse_gyro_probe",
                                         Category::Controls};
    // eden-kledd: with gravity off, re-sync Eden's tilt whenever the up/down aim moved 5 degrees
    // (an automatic Gravity Check), so turning speed doesn't depend on where you look
    Setting<bool> kledd_mouse_gyro_tilt_resync{linkage, false, "kledd_mouse_gyro_tilt_resync",
                                               Category::Controls};
    // eden-kledd: pressing R (the game's own gyro re-center in Metroid Prime 4) also does a
    // Gravity Check, so the mouse/aim and the game's reticle re-center together
    Setting<bool> kledd_mouse_gyro_r_recenter{linkage, false, "kledd_mouse_gyro_r_recenter",
                                              Category::Controls};
    // eden-kledd: camera (relative) mouse gyro: while ZL (lock-on) is held, the mouse drives the
    // right stick instead of the gyro (games that ignore motion while locked on)
    Setting<bool> kledd_mouse_gyro_zl_stick{linkage, false, "kledd_mouse_gyro_zl_stick",
                                            Category::Controls};
    // eden-kledd: right stick sensitivity while the mouse drives the stick (ZL held or toggle)
    Setting<u8, true> kledd_mouse_stick_sensitivity{linkage, 50, 1, 100,
                                                    "kledd_mouse_stick_sensitivity",
                                                    Category::Controls};

    Setting<bool> emulate_analog_keyboard{linkage, false, "emulate_analog_keyboard",
                                          Category::Controls};
    Setting<bool> keyboard_enabled{linkage, false, "keyboard_enabled", Category::Controls};

    Setting<bool> debug_pad_enabled{linkage, false, "debug_pad_enabled", Category::Controls};
    ButtonsRaw debug_pad_buttons;
    AnalogsRaw debug_pad_analogs;

    TouchscreenInput touchscreen;

    Setting<std::string> touch_device{linkage, "min_x:100,min_y:50,max_x:1800,max_y:850",
                                      "touch_device", Category::Controls};
    Setting<u32> touch_from_button_map_index{linkage, 0, "touch_from_button_map",
                                             Category::Controls};
    std::vector<TouchFromButtonMap> touch_from_button_maps;

    Setting<bool> enable_ring_controller{linkage, true, "enable_ring_controller",
                                         Category::Controls};
    RingconRaw ringcon_analogs;

    Setting<bool> enable_ir_sensor{linkage, false, "enable_ir_sensor", Category::Controls};
    Setting<std::string> ir_sensor_device{linkage, "auto", "ir_sensor_device", Category::Controls};

    Setting<bool> random_amiibo_id{linkage, false, "random_amiibo_id", Category::Controls};

    // Data Storage
    Setting<bool> use_virtual_sd{linkage, true, "use_virtual_sd", Category::DataStorage};
    Setting<bool> gamecard_inserted{linkage, false, "gamecard_inserted", Category::DataStorage};
    Setting<bool> gamecard_current_game{linkage, false, "gamecard_current_game",
                                        Category::DataStorage};
    Setting<std::string> gamecard_path{linkage, std::string(), "gamecard_path",
                                       Category::DataStorage};
    Setting<bool> ext_content_from_game_dirs{linkage, true, "ext_content_from_game_dirs",
                                             Category::DataStorage};
    std::vector<std::string> external_content_dirs;

    // Debugging
    bool record_frame_times;
    Setting<bool> use_gdbstub{linkage, false, "use_gdbstub", Category::Debugging};
    Setting<u16> gdbstub_port{linkage, 6543, "gdbstub_port", Category::Debugging};
    SwitchableSetting<std::string> program_args{linkage,
                                                std::string(),
                                                "program_args",
                                                Category::Debugging,
                                                Specialization::Default,
                                                true,    // save_ - persist in config file
                                                false};  // runtime_modifiable_ - startup-only
    Setting<bool> dump_exefs{linkage, false, "dump_exefs", Category::Debugging};
    Setting<bool> dump_nso{linkage, false, "dump_nso", Category::Debugging};
    Setting<bool> dump_guest_shaders{
                               linkage, false, "dump_guest_shaders", Category::DebuggingGraphics, Specialization::Default,
                               false};
    Setting<bool> dump_macros{
                              linkage, false, "dump_macros", Category::DebuggingGraphics, Specialization::Default, false};
    Setting<bool> enable_fs_access_log{linkage, false, "enable_fs_access_log", Category::Debugging};
    Setting<bool> reporting_services{
                                     linkage, false, "reporting_services", Category::Debugging, Specialization::Default, false};
    Setting<bool> quest_flag{linkage, false, "quest_flag", Category::Debugging};
    Setting<bool> use_dev_keys{linkage, false, "use_dev_keys", Category::Debugging};
    Setting<bool> disable_macro_jit{linkage, false, "disable_macro_jit",
                                    Category::DebuggingGraphics};
    Setting<bool> disable_macro_hle{linkage, false, "disable_macro_hle",
                                    Category::DebuggingGraphics};
    Setting<bool> extended_logging{
                                   linkage, false, "extended_logging", Category::Debugging, Specialization::Default, false};
    Setting<bool> use_debug_asserts{linkage, false, "use_debug_asserts", Category::Debugging};
    Setting<bool> use_auto_stub{
                                linkage, false, "use_auto_stub", Category::Debugging};
    Setting<bool> enable_all_controllers{linkage, false, "enable_all_controllers",
                                         Category::Debugging};
    Setting<bool> perform_vulkan_check{linkage, true, "perform_vulkan_check", Category::Debugging};
    Setting<bool> disable_web_applet{linkage, true, "disable_web_applet", Category::Debugging};

    // GPU Logging
    Setting<GpuLogLevel> gpu_log_level{linkage, GpuLogLevel::Off, "gpu_log_level",
                                       Category::Debugging};
    Setting<bool> gpu_log_vulkan_calls{linkage, true, "gpu_log_vulkan_calls", Category::Debugging};
    // [Kledd] Android test builds dump translated SPIR-V shaders (dump/*.spv) for the uploader.
    Setting<bool> gpu_log_shader_dumps{linkage,
#ifdef __ANDROID__
                                       true,
#else
                                       false,
#endif
                                       "gpu_log_shader_dumps", Category::Debugging};
    Setting<bool> gpu_log_memory_tracking{linkage, true, "gpu_log_memory_tracking",
                                           Category::Debugging};
    Setting<bool> gpu_log_driver_debug{linkage, true, "gpu_log_driver_debug", Category::Debugging};
    Setting<s32> gpu_log_ring_buffer_size{linkage, 512, "gpu_log_ring_buffer_size",
                                           Category::Debugging};

    SwitchableSetting<u16, true> debug_knobs{linkage,
                                           0,
                                           0,
                                           65535,
                                           "debug_knobs",
                                           Category::Debugging,
                                           Specialization::Countable,
                                           true,
                                           true};

    // Miscellaneous
    Setting<std::string> log_filter{linkage, "*:Info", "log_filter", Category::Miscellaneous};
    Setting<bool> log_flush_line{linkage,
#ifdef __ANDROID__
                                  true, // [Kledd] Android: write every line so crash logs aren't cut off
#else
                                  false,
#endif
                                  "flush_line", Category::Miscellaneous, Specialization::Default, true, true};
    Setting<bool> censor_username{linkage, true, "censor_username", Category::Miscellaneous};
    Setting<bool> first_launch{linkage, true, "first_launch", Category::Miscellaneous};

    // Network
    Setting<std::string> network_interface{linkage, std::string(), "network_interface",
                                           Category::Network};
    SwitchableSetting<bool> airplane_mode{linkage, true, "airplane_mode", Category::Network};

    // WebService
    Setting<std::string> web_api_url{linkage, "api.ynet-fun.xyz", "web_api_url",
                                     Category::WebService};
    Setting<std::string> eden_username{linkage, "Eden", "eden_username",
                                       Category::WebService};
    Setting<std::string> eden_token{linkage, "",
                                    "eden_token", Category::WebService};

    // Add-Ons
    std::map<u64, std::vector<std::string>> disabled_addons;

    // Per-game overrides
    bool use_squashed_iterated_blend;

};

extern Values values;

constexpr u32 MIN_FRAME_GEN_MULTIPLIER = 2;
constexpr u32 MAX_FRAME_GEN_MULTIPLIER = 4;

[[nodiscard]] u32 FrameGenMultiplier();

[[nodiscard]] size_t FrameGenGenerations();

[[nodiscard]] size_t FrameGenMaxGenerations();

bool GetDebugKnobAt(u8 i);

void UpdateGPUAccuracy();
bool IsGPULevelHigh();

bool IsDMALevelDefault();
bool IsDMALevelSafe();

bool IsGPUFenceBehaviorDefault();
bool IsGPUFenceBehaviorBalanced();
bool IsGPUFenceBehaviorAccurate();

bool IsFastmemEnabled();
void SetNceEnabled(bool is_64bit);
bool IsNceEnabled();

void SetCurrentProgramID(u64 program_id);
u64 GetCurrentProgramID();

bool IsOpenGL();

bool IsDockedMode();

float Volume();

// speed limit ops
u16 SpeedLimit();
void SetSpeedMode(const SpeedMode &mode);
void ToggleStandardMode();
void ToggleTurboMode();
void ToggleSlowMode();

std::string GetTimeZoneString(TimeZone time_zone);

void LogSettings();

void TranslateResolutionInfo(ResolutionSetup setup, ResolutionScalingInfo& info);
void UpdateRescalingInfo();

// Restore the global state of all applicable settings in the Values struct
void RestoreGlobalState(bool is_powered_on);

bool IsConfiguringGlobal();
void SetConfiguringGlobal(bool is_global);

} // namespace Settings
