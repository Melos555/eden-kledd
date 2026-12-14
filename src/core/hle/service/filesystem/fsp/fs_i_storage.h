// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "core/file_sys/vfs/vfs.h"
#include "core/hle/service/cmif_types.h"
#include "core/hle/service/filesystem/filesystem.h"
#include "core/hle/service/service.h"

#include <memory>

namespace Service::FileSystem {

class RomFsReadHints;

class IStorage final : public ServiceFramework<IStorage> {
public:
    /// hints: the game's RomFS storage's read hints (RomFsReadHints), or nullptr.
    explicit IStorage(Core::System& system_, FileSys::VirtualFile backend_,
                      std::shared_ptr<RomFsReadHints> hints_ = nullptr);

private:
    FileSys::VirtualFile backend;
    std::shared_ptr<RomFsReadHints> hints;

    Result Read(
        OutBuffer<BufferAttr_HipcMapAlias | BufferAttr_HipcMapTransferAllowsNonSecure> out_bytes,
        s64 offset, s64 length);
    Result GetSize(Out<u64> out_size);
};

} // namespace Service::FileSystem
