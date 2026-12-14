// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <span>
#include <type_traits>
#include <vector>

#include "common/common_types.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/runtime_info.h"

namespace Vulkan::ShaderCapture {

/// EDEN_SHADER_CAPTURE=<file> (diagnostics): records what translating each pipeline needs beyond
/// the guest code the pipeline cache keeps (the device's profile and host info, each graphics
/// stage's runtime info) and a hash of the SPIR-V it made, so shader translation can be replayed
/// and timed offline from the pipeline cache, with every result checked against Eden's.
///
/// File: "ESC2", u32 sizeof(Profile), Profile, u32 sizeof(HostTranslateInfo), HostTranslateInfo,
/// Settings (the ones translation reads: Settings), then records: 'G' u64 key_hash u8 stages, per stage {u8 stage_index, RuntimeInfo, u8
/// read_feedback, u64 spirv_hash, u64 plain_spirv_hash (0: none)}; 'C' u64 key_hash u8
/// read_feedback u64 spirv_hash. Key hashes are XXH3-64 of the cache key's bytes.

/// The settings shader translation reads.
struct Settings {
    u32 up_scale;
    u32 down_shift;
    f32 up_factor;
    f32 down_factor;
    u8 active;
    u8 renderer_debug;
    u8 disable_shader_loop_safety_checks;
};

struct Stage {
    u8 stage_index{};
    Shader::RuntimeInfo runtime_info;
    u8 read_feedback{};
    u64 spirv_hash{};
    u64 plain_spirv_hash{};
};

static_assert(std::is_trivially_copyable_v<Shader::Profile>);
static_assert(std::is_trivially_copyable_v<Shader::HostTranslateInfo>);
static_assert(std::is_trivially_copyable_v<Shader::VaryingState>);

template <typename T>
void WriteRaw(std::ostream& out, const T& value) {
    static_assert(std::is_trivially_copyable_v<T>);
    out.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

template <typename T>
bool ReadRaw(std::istream& in, T& value) {
    static_assert(std::is_trivially_copyable_v<T>);
    return static_cast<bool>(in.read(reinterpret_cast<char*>(&value), sizeof(value)));
}

inline void WriteRuntimeInfo(std::ostream& out, const Shader::RuntimeInfo& info) {
    WriteRaw(out, info.generic_input_types);
    WriteRaw(out, info.previous_stage_stores);
    WriteRaw(out, static_cast<u32>(info.previous_stage_legacy_stores_mapping.size()));
    for (const auto& [from, to] : info.previous_stage_legacy_stores_mapping) {
        WriteRaw(out, from);
        WriteRaw(out, to);
    }
    WriteRaw(out, info.convert_depth_mode);
    WriteRaw(out, info.force_early_z);
    WriteRaw(out, info.alpha_to_coverage);
    WriteRaw(out, info.omit_read_feedback_stores);
    WriteRaw(out, info.tess_primitive);
    WriteRaw(out, info.tess_spacing);
    WriteRaw(out, info.tess_clockwise);
    WriteRaw(out, info.input_topology);
    WriteRaw(out, info.fixed_state_point_size);
    WriteRaw(out, info.alpha_test_func);
    WriteRaw(out, info.alpha_test_reference);
    WriteRaw(out, info.y_negate);
    WriteRaw(out, info.glasm_use_storage_buffers);
    WriteRaw(out, info.xfb_varyings);
    WriteRaw(out, info.xfb_count);
    WriteRaw(out, info.color_output_types);
    WriteRaw(out, info.dual_source_blend);
}

inline bool ReadRuntimeInfo(std::istream& in, Shader::RuntimeInfo& info) {
    u32 mappings{};
    bool ok = ReadRaw(in, info.generic_input_types) && ReadRaw(in, info.previous_stage_stores) &&
              ReadRaw(in, mappings);
    for (u32 i = 0; ok && i < mappings; ++i) {
        Shader::IR::Attribute from{};
        Shader::IR::Attribute to{};
        ok = ReadRaw(in, from) && ReadRaw(in, to);
        info.previous_stage_legacy_stores_mapping.emplace(from, to);
    }
    return ok && ReadRaw(in, info.convert_depth_mode) && ReadRaw(in, info.force_early_z) &&
           ReadRaw(in, info.alpha_to_coverage) && ReadRaw(in, info.omit_read_feedback_stores) &&
           ReadRaw(in, info.tess_primitive) && ReadRaw(in, info.tess_spacing) &&
           ReadRaw(in, info.tess_clockwise) && ReadRaw(in, info.input_topology) &&
           ReadRaw(in, info.fixed_state_point_size) && ReadRaw(in, info.alpha_test_func) &&
           ReadRaw(in, info.alpha_test_reference) && ReadRaw(in, info.y_negate) &&
           ReadRaw(in, info.glasm_use_storage_buffers) && ReadRaw(in, info.xfb_varyings) &&
           ReadRaw(in, info.xfb_count) && ReadRaw(in, info.color_output_types) &&
           ReadRaw(in, info.dual_source_blend);
}

/// The capture file, when EDEN_SHADER_CAPTURE names one; null otherwise.
class Writer {
public:
    [[nodiscard]] static Writer* Get();

    void Begin(const Shader::Profile& profile, const Shader::HostTranslateInfo& host_info);
    void Graphics(u64 key_hash, std::span<const Stage> stages);
    void Compute(u64 key_hash, bool read_feedback, u64 spirv_hash);

    [[nodiscard]] static u64 HashBytes(const void* data, size_t size);

private:
    explicit Writer(const char* path);

    std::mutex mutex;
    std::ofstream out;
    bool begun{};
};

} // namespace Vulkan::ShaderCapture
