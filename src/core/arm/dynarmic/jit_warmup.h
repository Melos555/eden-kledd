// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <mutex>
#include <unordered_set>
#include <vector>

#include "common/common_types.h"

namespace Dynarmic::A64 {
class Jit;
}

namespace Core {

/// Compiles, at boot, the guest code that made the game late for a frame on an earlier run.
///
/// Blocks a core compiles during a frame for which the GPU waited on the game for longer than one of
/// the game's frames (its swap interval in vsyncs) are listed in a per-title file, with a hash of the instructions their compile read. Each
/// core of a later run compiles the listed blocks before running guest code, and keeps the ones
/// whose instructions hash the same: the compiled code is what the JIT would have compiled at that
/// point of the game, only earlier. Code patched at run time (mods hooking the game, code loaded
/// later) hashes differently and compiles when it runs, as usual. The file is tied to the
/// application's build ID (other versions start a new list) and lists PCs relative to its code
/// address, which ASLR moves from boot to boot. EDEN_JIT_WARMUP=0 turns it off.
class JitWarmup {
public:
    using BuildId = std::array<u8, 0x20>;

    [[nodiscard]] static JitWarmup& Instance();

    /// Reads the list of the application about to start. Before any core runs.
    void Load(u64 program_id, const BuildId& build_id, u64 code_address);
    /// Stops recording and forgets the application.
    void Shutdown();

    [[nodiscard]] bool Active() const noexcept {
        return active.load(std::memory_order_relaxed);
    }
    [[nodiscard]] u64 ProgramId() const noexcept {
        return program_id;
    }

    /// How Precompile's compile callback dealt with a listed block.
    enum class Outcome { Compiled, NotMapped, CodeChanged };

    /// Hands each listed block (location, recorded hash of its instructions) to compile, before
    /// the core runs guest code.
    void Precompile(std::size_t core_index,
                    const std::function<Outcome(u64 location, u64 hash)>& compile);

    /// A core compiled the block at this location descriptor, reading instructions with this hash.
    void NoteCompiled(u64 location, u64 hash);

    /// The GPU thread waited this long for the game's command lists.
    void AddGuestWait(std::chrono::nanoseconds wait) noexcept {
        guest_wait_ns.fetch_add(static_cast<u64>(wait.count()), std::memory_order_relaxed);
    }
    /// The game's frames last this many vsyncs (its swap interval, from the compositor).
    void SetSwapInterval(s32 vsyncs) noexcept {
        swap_interval.store(vsyncs > 0 ? vsyncs : 1, std::memory_order_relaxed);
    }
    /// A frame was presented: lists the blocks compiled during it if the game was late for it.
    void EndFrame();

private:
    struct Listed {
        u64 location;
        u64 hash; ///< Of the instructions the block's compile read (and their addresses)
    };
    struct Compiled {
        std::chrono::steady_clock::time_point time;
        u64 location;
        u64 hash;
    };

    void Append(const std::vector<Listed>& blocks);

    std::atomic<bool> active{false};
    std::atomic<u64> guest_wait_ns{0};
    std::atomic<s32> swap_interval{1};
    u64 program_id{};
    BuildId build_id{};
    u64 code_address{};
    std::filesystem::path path;

    std::mutex mutex;
    std::vector<Listed> listed;           ///< Read at boot plus recorded since, in order
    std::unordered_set<u64> listed_set;   ///< Their locations, for lookups
    std::vector<Compiled> recent;         ///< Compiled since the last presented frame
    bool presented{};                     ///< A frame was presented since Load
};

} // namespace Core
