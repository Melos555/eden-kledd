// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "common/thread_cpu.h"

#if defined(_WIN32) || defined(__linux__)

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <format>
#include <functional>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include "common/common_types.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cstdio>
#include <ctime>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace Common::ThreadCpu {
namespace {
using Clock = std::chrono::steady_clock;

/// Below this share of one core, threads are summed up instead of listed.
constexpr double ListedPercent = 2.0;

struct Thread {
    std::string name;
#ifdef _WIN32
    DWORD id;
    HANDLE handle; ///< keeps the thread's id and times valid after it exits
#else
    pid_t tid;
#endif
    std::optional<u64> last_ns;
};

struct State {
    std::mutex mutex;
    std::vector<Thread> threads;
    std::optional<Clock::time_point> last_sample;
    std::optional<u64> last_process_ns;
};

State& GetState() {
    static State& state = *new State; // never destroyed: threads may register during exit
    return state;
}

bool Enabled() {
    static const bool enabled = std::getenv("EDEN_FRAME_DIAG") != nullptr;
    return enabled;
}

#ifdef _WIN32
u64 ToNs(const FILETIME& kernel, const FILETIME& user) {
    const auto ticks = [](const FILETIME& t) {
        return (u64{t.dwHighDateTime} << 32) | t.dwLowDateTime;
    };
    return (ticks(kernel) + ticks(user)) * 100; // 100 ns units
}

/// CPU time of the thread; nullopt once it has exited.
std::optional<u64> ThreadNs(const Thread& thread) {
    DWORD code{};
    if (!GetExitCodeThread(thread.handle, &code) || code != STILL_ACTIVE) {
        return std::nullopt;
    }
    FILETIME creation, exit, kernel, user;
    if (!GetThreadTimes(thread.handle, &creation, &exit, &kernel, &user)) {
        return std::nullopt;
    }
    return ToNs(kernel, user);
}

std::optional<u64> ProcessNs() {
    FILETIME creation, exit, kernel, user;
    if (!GetProcessTimes(GetCurrentProcess(), &creation, &exit, &kernel, &user)) {
        return std::nullopt;
    }
    return ToNs(kernel, user);
}

void Forget(Thread& thread) {
    CloseHandle(thread.handle);
}
#else
/// CPU time of the thread (first field of its schedstat); nullopt once it has exited.
std::optional<u64> ThreadNs(const Thread& thread) {
    char path[64];
    std::snprintf(path, sizeof(path), "/proc/self/task/%d/schedstat", static_cast<int>(thread.tid));
    std::FILE* const file = std::fopen(path, "r");
    if (file == nullptr) {
        return std::nullopt;
    }
    unsigned long long ns{};
    const bool read = std::fscanf(file, "%llu", &ns) == 1;
    std::fclose(file);
    if (!read) {
        return std::nullopt;
    }
    return u64{ns};
}

std::optional<u64> ProcessNs() {
    timespec ts{};
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts) != 0) {
        return std::nullopt;
    }
    return u64(ts.tv_sec) * 1'000'000'000 + u64(ts.tv_nsec);
}

void Forget(Thread&) {}
#endif
} // Anonymous namespace

void RegisterCurrentThread(const char* name) {
    if (!Enabled()) {
        return;
    }
    State& state = GetState();
    std::scoped_lock lock{state.mutex};
#ifdef _WIN32
    const DWORD id = GetCurrentThreadId();
    const auto it = std::ranges::find(state.threads, id, &Thread::id);
#else
    const auto tid = static_cast<pid_t>(syscall(SYS_gettid));
    const auto it = std::ranges::find(state.threads, tid, &Thread::tid);
#endif
    if (it != state.threads.end()) {
        it->name = name; // renamed
        return;
    }
#ifdef _WIN32
    HANDLE handle{};
    if (!DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &handle,
                         THREAD_QUERY_LIMITED_INFORMATION, FALSE, 0)) {
        return;
    }
    state.threads.push_back(Thread{.name = name, .id = id, .handle = handle, .last_ns = {}});
#else
    state.threads.push_back(Thread{.name = name, .tid = tid, .last_ns = {}});
#endif
}

namespace {
std::atomic<u64> file_read_bytes{0};
std::atomic<u64> file_read_ns{0};
std::atomic<u64> file_reads{0};
} // Anonymous namespace

void AddFileRead(unsigned long long bytes, unsigned long long ns) {
    if (Enabled()) {
        file_read_bytes.fetch_add(bytes, std::memory_order_relaxed);
        file_read_ns.fetch_add(ns, std::memory_order_relaxed);
        file_reads.fetch_add(1, std::memory_order_relaxed);
    }
}

std::string Sample() {
    if (!Enabled()) {
        return {};
    }
    State& state = GetState();
    std::scoped_lock lock{state.mutex};
    const Clock::time_point now = Clock::now();
    const std::optional<u64> process_ns = ProcessNs();
    struct Use {
        std::string name;
        u64 ns;
    };
    std::vector<Use> uses;
    for (auto it = state.threads.begin(); it != state.threads.end();) {
        const std::optional<u64> ns = ThreadNs(*it);
        if (!ns) {
            Forget(*it);
            it = state.threads.erase(it);
            continue;
        }
        if (it->last_ns) {
            uses.push_back(Use{it->name, *ns - *it->last_ns});
        }
        it->last_ns = ns;
        ++it;
    }
    const std::optional<Clock::time_point> last = std::exchange(state.last_sample, now);
    const std::optional<u64> last_process_ns = std::exchange(state.last_process_ns, process_ns);
    if (!last || uses.empty()) {
        return {};
    }
    const double wall_ns = static_cast<double>(std::chrono::nanoseconds(now - *last).count());
    const auto percent = [wall_ns](u64 ns) { return 100.0 * static_cast<double>(ns) / wall_ns; };
    std::ranges::sort(uses, std::greater{}, &Use::ns);
    std::string line = std::format("Thread CPU over {:.2f} s (% of one core):", wall_ns / 1e9);
    u64 named_ns = 0;
    u64 rest_ns = 0;
    size_t rest = 0;
    for (const Use& use : uses) {
        named_ns += use.ns;
        if (percent(use.ns) >= ListedPercent) {
            line += std::format(" {} {:.0f},", use.name, percent(use.ns));
        } else {
            rest_ns += use.ns;
            ++rest;
        }
    }
    line += std::format(" {} others {:.0f}", rest, percent(rest_ns));
    if (process_ns && last_process_ns) {
        const u64 process = *process_ns - *last_process_ns;
        line += std::format(" | unnamed threads {:.0f} | process {:.0f}",
                            percent(process > named_ns ? process - named_ns : 0),
                            percent(process));
    }
    const u64 read_bytes = file_read_bytes.exchange(0, std::memory_order_relaxed);
    const u64 read_ns = file_read_ns.exchange(0, std::memory_order_relaxed);
    const u64 reads = file_reads.exchange(0, std::memory_order_relaxed);
    line += std::format(" | guest file reads {:.1f} MiB in {} requests, {:.0f} ms reading",
                        static_cast<double>(read_bytes) / 1048576.0, reads,
                        static_cast<double>(read_ns) / 1e6);
    return line;
}

} // namespace Common::ThreadCpu

#else

namespace Common::ThreadCpu {
void RegisterCurrentThread(const char*) {}
std::string Sample() {
    return {};
}
void AddFileRead(unsigned long long, unsigned long long) {}
} // namespace Common::ThreadCpu

#endif
