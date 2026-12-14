// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <string>
#include <vector>

#include "core/file_sys/vfs/vfs.h"

namespace FileSys {

// Converts a RomFS binary blob to VFS Filesystem
// Returns nullptr on failure
VirtualDir ExtractRomFS(VirtualFile file);

struct RomFSFileLocation {
    std::string path; ///< relative to the root, '/'-separated
    u64 offset;       ///< of the file's data in the RomFS image
    u64 size;
};
// Lists every file of a RomFS binary blob with where its data lies in the blob; empty on failure
std::vector<RomFSFileLocation> ListRomFSFiles(const VirtualFile& file);

// Converts a VFS filesystem into a RomFS binary
// Returns nullptr on failure
VirtualFile CreateRomFS(VirtualDir dir, VirtualDir ext = nullptr);

} // namespace FileSys
