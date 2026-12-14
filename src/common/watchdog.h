// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <functional>
#include <string>

#include "common/common_types.h"

/// Stall watchdog (Linux): when the guest presents no frame for a few seconds, logs what every
/// named thread is doing (kernel wait channel and call stack) and the state reported by the
/// registered providers, to diagnose freezes on systems we can't debug directly.
/// A report can also be requested at any time with SIGUSR1 (kill -USR1 <pid>), for freezes where
/// the game keeps presenting frames. Set EDEN_NO_WATCHDOG to turn it off.
namespace Common::Watchdog {

/// Called when a thread is named (SetCurrentThreadName), so its stack can be logged.
void RegisterCurrentThread(const char* name);

/// Called for every frame the guest presents. Starts the watchdog on the first one.
void NotifyFrame();

/// Writes a report now (also started from SIGUSR1), for freezes where frames keep coming.
void RequestReport();

/// Called when emulation pauses or stops: no frames are expected until the next one.
void Suspend();

/// Adds a provider of a line of state for the log; returns an id for RemoveState. Providers run
/// on the watchdog thread and must not block (use try_lock).
u64 AddState(std::string name, std::function<std::string()> provider);
void RemoveState(u64 id);

} // namespace Common::Watchdog
