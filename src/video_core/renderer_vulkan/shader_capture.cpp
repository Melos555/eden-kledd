// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cstdlib>

#define XXH_INLINE_ALL
#include <xxhash.h>

#include "common/logging.h"
#include "common/settings.h"
#include "video_core/renderer_vulkan/shader_capture.h"

namespace Vulkan::ShaderCapture {

Writer* Writer::Get() {
    static const std::unique_ptr<Writer> writer = []() -> std::unique_ptr<Writer> {
        const char* const path = std::getenv("EDEN_SHADER_CAPTURE");
        if (path == nullptr || path[0] == '\0') {
            return nullptr;
        }
        return std::unique_ptr<Writer>(new Writer(path));
    }();
    return writer.get();
}

Writer::Writer(const char* path) : out{path, std::ios::binary | std::ios::trunc} {
    if (!out) {
        LOG_ERROR(Render_Vulkan, "Shader capture: can't write {}", path);
    } else {
        LOG_INFO(Render_Vulkan, "Shader capture: writing {}", path);
    }
}

u64 Writer::HashBytes(const void* data, size_t size) {
    return XXH3_64bits(data, size);
}

void Writer::Begin(const Shader::Profile& profile, const Shader::HostTranslateInfo& host_info) {
    std::scoped_lock lock{mutex};
    if (begun) {
        return;
    }
    begun = true;
    out.write("ESC2", 4);
    WriteRaw(out, static_cast<u32>(sizeof(profile)));
    WriteRaw(out, profile);
    WriteRaw(out, static_cast<u32>(sizeof(host_info)));
    WriteRaw(out, host_info);
    const auto& scaling = ::Settings::values.resolution_info;
    WriteRaw(out, Settings{
                      .up_scale = scaling.up_scale,
                      .down_shift = scaling.down_shift,
                      .up_factor = scaling.up_factor,
                      .down_factor = scaling.down_factor,
                      .active = static_cast<u8>(scaling.active),
                      .renderer_debug = static_cast<u8>(::Settings::values.renderer_debug.GetValue()),
                      .disable_shader_loop_safety_checks = static_cast<u8>(
                          ::Settings::values.disable_shader_loop_safety_checks.GetValue()),
                  });
}

void Writer::Graphics(u64 key_hash, std::span<const Stage> stages) {
    std::scoped_lock lock{mutex};
    out.put('G');
    WriteRaw(out, key_hash);
    WriteRaw(out, static_cast<u8>(stages.size()));
    for (const Stage& stage : stages) {
        WriteRaw(out, stage.stage_index);
        WriteRuntimeInfo(out, stage.runtime_info);
        WriteRaw(out, stage.read_feedback);
        WriteRaw(out, stage.spirv_hash);
        WriteRaw(out, stage.plain_spirv_hash);
    }
    out.flush();
}

void Writer::Compute(u64 key_hash, bool read_feedback, u64 spirv_hash) {
    std::scoped_lock lock{mutex};
    out.put('C');
    WriteRaw(out, key_hash);
    WriteRaw(out, static_cast<u8>(read_feedback));
    WriteRaw(out, spirv_hash);
    out.flush();
}

} // namespace Vulkan::ShaderCapture
