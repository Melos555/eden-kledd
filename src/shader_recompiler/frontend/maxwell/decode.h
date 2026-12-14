// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <optional>

#include "common/common_types.h"
#include "shader_recompiler/frontend/maxwell/opcodes.h"

namespace Shader::Maxwell {

[[nodiscard]] Opcode Decode(u64 insn);

/// Decode for words that may not be instructions (data, scheduling words): nothing for an invalid
/// encoding, without Decode's assertion.
[[nodiscard]] std::optional<Opcode> TryDecode(u64 insn) noexcept;

} // namespace Shader::Maxwell
