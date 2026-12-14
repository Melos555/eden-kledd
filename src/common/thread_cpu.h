// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <string>

/// CPU time per named thread (Linux, Android and Windows), for the frame diagnostics
/// (EDEN_FRAME_DIAG): shows whether one thread, such as the GPU thread, limits the frame rate
/// while total CPU use looks low. Threads are only recorded while EDEN_FRAME_DIAG is set.
namespace Common::ThreadCpu {

/// Records the calling thread under `name` (from SetCurrentThreadName).
void RegisterCurrentThread(const char* name);

/// Each named thread's CPU use since the previous call, busiest first, as a log line; empty on
/// the first call and when nothing is recorded.
std::string Sample();

/// Counts a guest file system read (fsp IFile/IStorage) for the next Sample line: bytes and the
/// time the backend took, to tell storage-bound loading from CPU-bound loading.
void AddFileRead(unsigned long long bytes, unsigned long long ns);

} // namespace Common::ThreadCpu
