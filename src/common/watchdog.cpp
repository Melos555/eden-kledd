// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "common/watchdog.h"

#ifdef __linux__

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdlib>
#include <format>
#include <fstream>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

#include <dlfcn.h>
#include <execinfo.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "common/logging.h"

namespace Common::Watchdog {
namespace {
using Clock = std::chrono::steady_clock;

constexpr auto FirstReport = std::chrono::seconds(3);
constexpr auto SecondReport = std::chrono::seconds(20);
constexpr int MaxFrames = 40;

struct ThreadInfo {
    pid_t tid;
    std::string name;
};

struct State {
    std::mutex mutex;
    std::vector<ThreadInfo> threads;
    std::map<u64, std::pair<std::string, std::function<std::string()>>> providers;
    u64 next_provider = 1;
};

State& GetState() {
    static State& state = *new State; // never destroyed: threads may register during exit
    return state;
}

std::atomic<s64> last_frame_ns{0};
std::atomic<bool> report_requested{false};

void RequestHandler(int) {
    report_requested.store(true, std::memory_order_relaxed);
}
std::once_flag start_flag;

// One stack capture at a time: the watchdog thread sets the target and waits for its handler.
std::atomic<pid_t> capture_tid{0};
std::atomic<bool> capture_done{false};
void* capture_frames[MaxFrames];
int capture_count = 0;

pid_t CurrentTid() {
    return static_cast<pid_t>(syscall(SYS_gettid));
}

int CaptureSignal() {
    return SIGRTMIN + 4;
}

void CaptureHandler(int) {
    const int saved_errno = errno;
    if (capture_tid.load(std::memory_order_acquire) == CurrentTid() &&
        !capture_done.load(std::memory_order_relaxed)) {
        capture_count = backtrace(capture_frames, MaxFrames);
        capture_done.store(true, std::memory_order_release);
    }
    errno = saved_errno;
}

std::string ReadProc(pid_t tid, const char* file) {
    std::ifstream in(std::format("/proc/self/task/{}/{}", tid, file));
    std::string text;
    std::getline(in, text);
    return text;
}

/// Kernel state (R running, S sleeping, D uninterruptible) and wait channel of a thread.
std::string KernelState(pid_t tid) {
    const std::string stat = ReadProc(tid, "stat");
    const size_t paren = stat.rfind(')');
    const char state = paren != std::string::npos && paren + 2 < stat.size() ? stat[paren + 2] : '?';
    std::string wchan = ReadProc(tid, "wchan");
    if (wchan.empty() || wchan == "0") {
        wchan = "-";
    }
    return std::format("{} {}", state, wchan);
}

std::string FormatFrame(void* pc) {
    Dl_info info{};
    if (dladdr(pc, &info) == 0 || info.dli_fname == nullptr) {
        return std::format("{}", pc);
    }
    std::string module = info.dli_fname;
    if (const size_t slash = module.rfind('/'); slash != std::string::npos) {
        module = module.substr(slash + 1);
    }
    const auto offset = reinterpret_cast<uintptr_t>(pc) - reinterpret_cast<uintptr_t>(info.dli_fbase);
    if (info.dli_sname != nullptr) {
        return std::format("{}+{:#x}({})", module, offset, info.dli_sname);
    }
    return std::format("{}+{:#x}", module, offset);
}

std::string CaptureStack(pid_t tid) {
    capture_done.store(false, std::memory_order_relaxed);
    capture_tid.store(tid, std::memory_order_release);
    if (syscall(SYS_tgkill, getpid(), tid, CaptureSignal()) != 0) {
        capture_tid.store(0);
        return "(gone)";
    }
    const auto deadline = Clock::now() + std::chrono::milliseconds(200);
    while (!capture_done.load(std::memory_order_acquire) && Clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    capture_tid.store(0, std::memory_order_release);
    if (!capture_done.load(std::memory_order_acquire)) {
        return "(no stack: signal not handled in time)";
    }
    std::string stack;
    // Frame 0 is the handler itself, frame 1 the signal trampoline.
    for (int i = 2; i < capture_count; ++i) {
        stack += (i > 2 ? " < " : "") + FormatFrame(capture_frames[i]);
    }
    return stack;
}

void Report(const std::string& reason) {
    State& state = GetState();
    std::vector<ThreadInfo> threads;
    LOG_CRITICAL(Debug, "Watchdog: {}. State:", reason);
    {
        // Called under the lock, so RemoveState (from an owner's destructor) waits for them.
        std::scoped_lock lock{state.mutex};
        threads = state.threads;
        for (const auto& [id, provider] : state.providers) {
            LOG_CRITICAL(Debug, "Watchdog: {}: {}", provider.first, provider.second());
        }
    }
    std::vector<pid_t> gone;
    for (const ThreadInfo& thread : threads) {
        const std::string kernel = KernelState(thread.tid);
        if (kernel.starts_with("? ")) {
            gone.push_back(thread.tid);
            continue;
        }
        LOG_CRITICAL(Debug, "Watchdog: thread {} '{}' [{}]: {}", thread.tid, thread.name, kernel,
                     CaptureStack(thread.tid));
    }
    if (!gone.empty()) {
        std::scoped_lock lock{state.mutex};
        std::erase_if(state.threads, [&](const ThreadInfo& t) {
            return std::ranges::find(gone, t.tid) != gone.end();
        });
    }
}

void Run(std::stop_token stop) {
    s64 seen_frame = 0;
    int reports = 0;
    while (!stop.stop_requested()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        if (report_requested.exchange(false, std::memory_order_relaxed)) {
            Report("report requested (Ctrl+F12, Tools menu or SIGUSR1)");
        }
        const s64 frame = last_frame_ns.load(std::memory_order_relaxed);
        if (frame == 0) { // suspended
            seen_frame = 0;
            reports = 0;
            continue;
        }
        if (frame != seen_frame) {
            seen_frame = frame;
            reports = 0;
            continue;
        }
        const auto stalled = Clock::now().time_since_epoch() - std::chrono::nanoseconds(frame);
        if ((reports == 0 && stalled >= FirstReport) || (reports == 1 && stalled >= SecondReport)) {
            ++reports;
            Report(std::format("no frame from the game for {:.1f} s (normal while loading)",
                               std::chrono::duration<double>(stalled).count()));
        }
    }
}

void Start() {
    if (std::getenv("EDEN_NO_WATCHDOG") != nullptr) {
        return;
    }
    // backtrace() loads its unwinder on first use, which mustn't happen in a signal handler.
    void* warm_up[1];
    backtrace(warm_up, 1);
    struct sigaction action{};
    action.sa_handler = CaptureHandler;
    action.sa_flags = SA_RESTART;
    sigemptyset(&action.sa_mask);
    sigaction(CaptureSignal(), &action, nullptr);
    struct sigaction request{};
    request.sa_handler = RequestHandler;
    request.sa_flags = SA_RESTART;
    sigemptyset(&request.sa_mask);
    sigaction(SIGUSR1, &request, nullptr);
    static std::jthread thread(Run);
    LOG_INFO(Debug, "Watchdog started");
}
} // Anonymous namespace

void RegisterCurrentThread(const char* name) {
    State& state = GetState();
    const pid_t tid = CurrentTid();
    std::scoped_lock lock{state.mutex};
    for (ThreadInfo& thread : state.threads) {
        if (thread.tid == tid) {
            thread.name = name;
            return;
        }
    }
    state.threads.push_back(ThreadInfo{tid, name});
}

void NotifyFrame() {
    last_frame_ns.store(Clock::now().time_since_epoch().count(), std::memory_order_relaxed);
    std::call_once(start_flag, Start);
}

void Suspend() {
    last_frame_ns.store(0, std::memory_order_relaxed);
}

void RequestReport() {
    report_requested.store(true, std::memory_order_relaxed);
    std::call_once(start_flag, Start); // a game can freeze before its first frame
}

u64 AddState(std::string name, std::function<std::string()> provider) {
    State& state = GetState();
    std::scoped_lock lock{state.mutex};
    const u64 id = state.next_provider++;
    state.providers.emplace(id, std::make_pair(std::move(name), std::move(provider)));
    return id;
}

void RemoveState(u64 id) {
    State& state = GetState();
    std::scoped_lock lock{state.mutex};
    state.providers.erase(id);
}

} // namespace Common::Watchdog

#else

namespace Common::Watchdog {
void RegisterCurrentThread(const char*) {}
void NotifyFrame() {}
void Suspend() {}
void RequestReport() {}
u64 AddState(std::string, std::function<std::string()>) {
    return 0;
}
void RemoveState(u64) {}
} // namespace Common::Watchdog

#endif
