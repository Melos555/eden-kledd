// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>

#include "common/fs/fs.h"
#include "common/fs/path_util.h"
#include "common/logging.h"
#include "core/arm/dynarmic/jit_warmup.h"

namespace Core {

namespace {
/// The GPU thread waiting on the game for longer than one of the game's frames (its swap interval
/// in vsyncs of 60 Hz) means the game was late.
constexpr std::chrono::nanoseconds VSYNC_PERIOD{16'666'667};
/// Listed blocks kept per title. Blocks take about 260 bytes of host code on average, so this
/// stays near 64 MiB of each core's 512 MiB code cache: precompiling never fills the cache.
constexpr std::size_t MAX_LISTED = 256 * 1024;

constexpr std::array<char, 4> MAGIC{'E', 'J', 'W', '1'};
constexpr u32 VERSION = 5;

/// Blocks are listed as (location descriptor, instruction hash), the descriptor's PC relative to
/// the application's code address, which changes from boot to boot (ASLR): the modules keep their
/// offsets from it.
struct Header {
    std::array<char, 4> magic;
    u32 version;
    JitWarmup::BuildId build_id;
};
static_assert(sizeof(Header) == 40);

/// Same layout as Dynarmic::A64::LocationDescriptor: PC in the low 56 bits.
constexpr u64 PC_MASK = (u64{1} << 56) - 1;

u64 Rebase(u64 location, u64 from, u64 to) {
    return (location & ~PC_MASK) | (((location & PC_MASK) - from + to) & PC_MASK);
}

bool Disabled() {
    const char* const value = std::getenv("EDEN_JIT_WARMUP");
    return value != nullptr && std::strcmp(value, "0") == 0;
}
} // Anonymous namespace

JitWarmup& JitWarmup::Instance() {
    static JitWarmup instance;
    return instance;
}

void JitWarmup::Load(u64 program_id_, const BuildId& build_id_, u64 code_address_) {
    Shutdown();
    if (Disabled()) {
        LOG_INFO(Core_ARM, "JIT warm-up: off (EDEN_JIT_WARMUP=0)");
        return;
    }
    std::scoped_lock lock{mutex};
    program_id = program_id_;
    build_id = build_id_;
    code_address = code_address_;
    const auto dir = Common::FS::GetEdenPath(Common::FS::EdenPath::CacheDir) / "jit";
    if (!Common::FS::CreateDirs(dir)) {
        LOG_ERROR(Core_ARM, "JIT warm-up: can't create {}", Common::FS::PathToUTF8String(dir));
        return;
    }
    path = dir / std::format("{:016X}.bin", program_id);

    std::ifstream file{path, std::ios::binary};
    Header header{};
    bool valid = false;
    if (file.read(reinterpret_cast<char*>(&header), sizeof(header))) {
        valid = header.magic == MAGIC && header.version == VERSION &&
                header.build_id == build_id;
        if (!valid) {
            LOG_INFO(Core_ARM, "JIT warm-up: list for another build of {:016X}, starting a new one",
                     program_id);
        }
    }
    if (valid) {
        Listed entry;
        while (listed.size() < MAX_LISTED &&
               file.read(reinterpret_cast<char*>(&entry), sizeof(entry))) {
            entry.location = Rebase(entry.location, 0, code_address);
            if (listed_set.insert(entry.location).second) {
                listed.push_back(entry);
            }
        }
    }
    file.close();
    if (!valid) {
        // A new list: the header now, blocks as they are recorded.
        std::ofstream out{path, std::ios::binary | std::ios::trunc};
        const Header new_header{MAGIC, VERSION, build_id};
        out.write(reinterpret_cast<const char*>(&new_header), sizeof(new_header));
        if (!out) {
            LOG_ERROR(Core_ARM, "JIT warm-up: can't write {}", Common::FS::PathToUTF8String(path));
            return;
        }
    }
    LOG_INFO(Core_ARM, "JIT warm-up: {} blocks listed for {:016X}", listed.size(), program_id);
    guest_wait_ns.store(0, std::memory_order_relaxed);
    presented = false;
    active.store(true, std::memory_order_relaxed);
}

void JitWarmup::Shutdown() {
    active.store(false, std::memory_order_relaxed);
    std::scoped_lock lock{mutex};
    listed.clear();
    listed_set.clear();
    recent.clear();
    path.clear();
}

void JitWarmup::NoteCompiled(u64 location, u64 hash) {
    if (!Active()) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    std::scoped_lock lock{mutex};
    recent.push_back({now, location, hash});
}

void JitWarmup::EndFrame() {
    if (!Active()) {
        return;
    }
    const std::chrono::nanoseconds wait{guest_wait_ns.exchange(0, std::memory_order_relaxed)};
    const std::chrono::nanoseconds frame{VSYNC_PERIOD * swap_interval.load(std::memory_order_relaxed)};
    std::vector<Listed> added;
    {
        std::scoped_lock lock{mutex};
        // Boot isn't a late frame: there is no frame to drop before the first one. What compiled
        // until then (the boot's code) isn't listed.
        if (wait > frame && presented) {
            for (const Compiled& block : recent) {
                if (listed.size() >= MAX_LISTED) {
                    break;
                }
                // Only the application's code: what is below its code address isn't listable.
                if ((block.location & PC_MASK) < code_address) {
                    continue;
                }
                if (listed_set.insert(block.location).second) {
                    listed.push_back({block.location, block.hash});
                    added.push_back({block.location, block.hash});
                }
            }
        }
        recent.clear();
        presented = true;
    }
    if (!added.empty()) {
        LOG_INFO(Core_ARM,
                 "JIT warm-up: the game was {:.1f} ms late for a frame, listed {} blocks compiled "
                 "during it",
                 std::chrono::duration<double, std::milli>(wait - frame).count(),
                 added.size());
        Append(added);
    }
}

void JitWarmup::Append(const std::vector<Listed>& blocks) {
    std::vector<Listed> relative(blocks);
    for (Listed& entry : relative) {
        entry.location = Rebase(entry.location, code_address, 0);
    }
    std::ofstream out{path, std::ios::binary | std::ios::app};
    out.write(reinterpret_cast<const char*>(relative.data()),
              static_cast<std::streamsize>(relative.size() * sizeof(Listed)));
    if (!out) {
        LOG_ERROR(Core_ARM, "JIT warm-up: can't append to {}", Common::FS::PathToUTF8String(path));
    }
}

void JitWarmup::Precompile(std::size_t core_index,
                           const std::function<Outcome(u64 location, u64 hash)>& compile) {
    if (!Active()) {
        return;
    }
    std::vector<Listed> blocks;
    {
        std::scoped_lock lock{mutex};
        blocks = listed;
    }
    if (blocks.empty()) {
        return;
    }
    // Single stepping is bit 57 of the descriptor (never set for blocks the game ran normally).
    constexpr u64 SINGLE_STEPPING = u64{1} << 57;
    const auto start = std::chrono::steady_clock::now();
    std::size_t compiled = 0;
    std::size_t not_mapped = 0;
    std::size_t changed = 0;
    for (const Listed& block : blocks) {
        if ((block.location & SINGLE_STEPPING) != 0) {
            continue;
        }
        switch (compile(block.location, block.hash)) {
        case Outcome::Compiled:
            ++compiled;
            break;
        case Outcome::NotMapped:
            ++not_mapped;
            break;
        case Outcome::CodeChanged:
            ++changed;
            break;
        }
    }
    LOG_INFO(Core_ARM,
             "JIT warm-up: core {} compiled {} listed blocks in {:.1f} ms ({} not mapped, {} with "
             "other code now)",
             core_index, compiled,
             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                 .count(),
             not_mapped, changed);
}

} // namespace Core
