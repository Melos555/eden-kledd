// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <bit>
#include <memory>
#include <ranges>
#include <string_view>

#include "common/assert.h"
#include "common/common_types.h"
#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/maxwell/decode.h"
#include "shader_recompiler/frontend/maxwell/opcodes.h"

namespace Shader::Maxwell {

consteval std::pair<u64, u64> MaskValueFromEncoding(const char data[20]) noexcept {
    u64 mask = 0, value = 0, bit = u64(1) << 63;
    for (int i = 0; i < 20; ++i)
        switch (data[i]) {
        case '0':
            mask |= bit;
            bit >>= 1;
            break;
        case '1':
            mask |= bit;
            value |= bit;
            bit >>= 1;
            break;
        case '-':
            bit >>= 1;
            break;
        default:
            break;
        }
    return { mask, value };
}

namespace {
/// Every encoding is a pattern on the top 16 bits of the instruction, so the opcode is a function
/// of those bits: a table of all 65536 values, filled from the last encoding to the first so that
/// the first one that matches wins, as in a search in maxwell.inc's order.
constexpr u16 INVALID_OPCODE = 0xffff;

struct Encoding {
    u64 mask;
    u64 value;
    Opcode opcode;
};

constexpr std::array ENCODINGS{
#define INST(name, cute, encode)                                                                   \
    Encoding{MaskValueFromEncoding(encode).first, MaskValueFromEncoding(encode).second,            \
             Opcode::name},
#include "maxwell.inc"
#undef INST
};
static_assert(std::ranges::all_of(ENCODINGS,
                                  [](const Encoding& e) {
                                      return (e.mask & 0xffff'ffff'ffffULL) == 0 &&
                                             (e.value & ~e.mask) == 0 &&
                                             static_cast<u64>(e.opcode) < INVALID_OPCODE;
                                  }),
              "encodings must only look at the top 16 bits, opcodes must fit the table");

const std::array<u16, 65536>& DecodeTable() {
    static const auto table = [] {
        auto result = std::make_unique<std::array<u16, 65536>>();
        result->fill(INVALID_OPCODE);
        for (auto it = ENCODINGS.rbegin(); it != ENCODINGS.rend(); ++it) {
            const u32 mask = static_cast<u32>(it->mask >> 48);
            const u32 value = static_cast<u32>(it->value >> 48);
            // Every value of the free bits: subsets of ~mask.
            const u32 free = ~mask & 0xffff;
            u32 bits = 0;
            do {
                (*result)[value | bits] = static_cast<u16>(it->opcode);
                bits = (bits - free) & free;
            } while (bits != 0);
        }
        return result;
    }();
    return *table;
}
} // Anonymous namespace

std::optional<Opcode> TryDecode(u64 insn) noexcept {
    const u16 opcode = DecodeTable()[static_cast<size_t>(insn >> 48)];
    if (opcode == INVALID_OPCODE) {
        return std::nullopt;
    }
    return static_cast<Opcode>(opcode);
}

Opcode Decode(u64 insn) {
    const u16 opcode = DecodeTable()[static_cast<size_t>(insn >> 48)];
    if (opcode == INVALID_OPCODE) [[unlikely]] {
        ASSERT_MSG(false, "Invalid insn {:#016x}", insn);
        return Opcode::NOP;
    }
    return static_cast<Opcode>(opcode);
}

} // namespace Shader::Maxwell
