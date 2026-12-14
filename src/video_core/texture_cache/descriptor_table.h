// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include <boost/container/small_vector.hpp>

#include "common/alignment.h"
#include "common/common_types.h"
#include "common/div_ceil.h"
#include "common/assert.h"
#include "common/slot_vector.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/memory_manager.h"
#include "video_core/rasterizer_interface.h"

namespace VideoCommon {

class DescriptorTablePages;

/// Write tracking of the descriptor tables' pages: they are tracked like images' pages, so CPU
/// writes to them (and the GPU engines' writes, which report themselves) reach
/// TextureCache::WriteMemory, which passes them on here.
class DescriptorTableTracker {
public:
    explicit DescriptorTableTracker(Tegra::MaxwellDeviceMemoryManager& device_memory_)
        : device_memory{device_memory_} {}

    void Track(DescriptorTablePages* table, u32 page, DAddr device);
    void Untrack(DescriptorTablePages* table, u32 page, DAddr device);

    /// Memory at [address, address + size) was written: the tables' pages there are stale.
    void NoteWrite(DAddr address, size_t size);

    /// A frame ended: written pages can be trusted again (see DescriptorTablePages::unstable).
    void NoteFrameEnd();

    /// The memory is about to be unmapped: stop tracking it while it is still mapped (counts on
    /// unmapped pages aren't kept).
    void NoteUnmap(DAddr address, size_t size);

    [[nodiscard]] bool Empty() const noexcept {
        return owners.empty();
    }

    u64 page_writes = 0; ///< diagnostics: written table pages
    u64 tracked = 0;     ///< diagnostics: pages tracked now

private:
    static constexpr u64 PAGE_BITS = 12;
    struct Owner {
        DescriptorTablePages* table;
        u32 page;
    };
    template <typename Func>
    void ForEachOwner(DAddr address, size_t size, Func&& func);

    Tegra::MaxwellDeviceMemoryManager& device_memory;
    std::unordered_map<u64, boost::container::small_vector<Owner, 2>> owners;
};

/// The pages of a descriptor table: their host pointers, and (with a tracker) whether each one
/// was written since its entries were last read.
class DescriptorTablePages {
public:
    DescriptorTablePages() = default;
    DescriptorTablePages(const DescriptorTablePages&) = delete;
    DescriptorTablePages& operator=(const DescriptorTablePages&) = delete;
    ~DescriptorTablePages() {
        UntrackAll();
    }

    /// GPU table model: entries whose resolution (view or sampler) must be redone by the full
    /// path before the table's copy of it can be used. Set by every event that can change it.
    [[nodiscard]] bool NeedsAttention(u32 index) const noexcept {
        return index / 64 >= attention.size() || ((attention[index / 64] >> (index % 64)) & 1) != 0;
    }
    void ClearAttention(u32 index) noexcept {
        if (index / 64 < attention.size()) {
            attention[index / 64] &= ~(u64{1} << (index % 64));
        }
    }
    void MarkAttention(u32 index) noexcept {
        if (index / 64 < attention.size()) {
            attention[index / 64] |= u64{1} << (index % 64);
        }
    }
    void MarkAllAttention() noexcept {
        std::ranges::fill(attention, ~u64{0});
    }
    /// Entries cleared with no view: their resolution depends on whether the texture's memory
    /// is mapped, unlike entries with a view (an unmap deletes the view's image).
    void SetResolvedToNothing(u32 index, bool nothing) noexcept {
        if (index / 64 >= unresolved.size()) {
            return;
        }
        const u64 bit = u64{1} << (index % 64);
        unresolved[index / 64] = nothing ? (unresolved[index / 64] | bit)
                                         : (unresolved[index / 64] & ~bit);
    }
    void MarkUnresolvedAttention() noexcept {
        for (size_t i = 0; i < attention.size() && i < unresolved.size(); ++i) {
            attention[i] |= unresolved[i];
        }
    }

    /// A write to the page: entries read before it are read again. The guest's write is
    /// reported before its bytes are stored, so the page isn't trusted again before the frame
    /// ends (a read between the report and the store would otherwise be kept).
    void MarkWritten(u32 page) noexcept {
        pages[page].epoch = next_epoch++;
        pages[page].unstable = true;
        MarkPageAttention(page);
    }

    void MarkStable(u32 page) noexcept {
        pages[page].unstable = false;
    }

    /// The page stops being tracked (its memory is going away): its entries are read every time
    /// until the next mapping change resolves it again.
    void DropTracking(u32 page) noexcept {
        pages[page].tracked = false;
        pages[page].epoch = next_epoch++;
        MarkPageAttention(page);
    }

    /// The guest invalidated its texture header or sampler cache: every entry is read again.
    void InvalidateHeaders() noexcept {
        for (PageState& page : pages) {
            page.epoch = next_epoch++;
        }
        MarkAllAttention();
    }

    u64 memory_reads = 0;  ///< diagnostics: entries read from memory
    u64 trusted_reads = 0; ///< diagnostics: entries known unchanged without reading them
    u64 remaps = 0;        ///< diagnostics: pages whose mapping changed
    u64 trusted_mismatches = 0; ///< EDEN_GPU_TABLE_VERIFY: trusted entries that had changed

    static bool VerifyTrustedReads() noexcept {
        static const bool verify = [] {
            const char* const value = std::getenv("EDEN_GPU_TABLE_VERIFY");
            return value != nullptr && value[0] != '0';
        }();
        return verify;
    }

protected:
    /// Small GPU pages and device pages are both 4 KiB, so a page's host memory is contiguous.
    static constexpr u64 PAGE_BITS = 12;
    static constexpr u64 PAGE_MASK = (u64{1} << PAGE_BITS) - 1;
    struct PageState {
        const u8* pointer{};
        DAddr device{};
        u32 epoch{};
        bool tracked{};
        bool unstable{}; ///< written this frame: entries are read every time
    };

    /// Resolves every page of the table at [gpu_addr, gpu_addr + bytes); with `rebuild`, the
    /// table moved and the old pages are dropped, else only pages whose mapping changed are
    /// updated. New tracking is added before the old is removed, so a page that stays tracked
    /// never drops to zero.
    void ResolvePages(const Tegra::MemoryManager& gpu_memory, GPUVAddr gpu_addr, u64 bytes,
                      bool rebuild) {
        const GPUVAddr first = gpu_addr & ~PAGE_MASK;
        const size_t count = ((gpu_addr + bytes - 1) >> PAGE_BITS) - (gpu_addr >> PAGE_BITS) + 1;
        std::vector<PageState> old_pages;
        if (rebuild) {
            old_pages = std::exchange(pages, std::vector<PageState>(count));
        }
        boost::container::small_vector<std::pair<u32, DAddr>, 8> untrack;
        for (u32 i = 0; i < pages.size(); ++i) {
            PageState& page = pages[i];
            const GPUVAddr page_addr = first + (u64{i} << PAGE_BITS);
            const std::optional<DAddr> device = gpu_memory.GpuToCpuAddress(page_addr);
            const u8* const pointer = device ? gpu_memory.GetPointer(page_addr) : nullptr;
            const bool want_tracking = tracker != nullptr && trust && pointer != nullptr;
            if (!rebuild && page.pointer == pointer && page.device == device.value_or(0) &&
                page.tracked == want_tracking) {
                continue;
            }
            ++remaps;
            MarkPageAttention(i);
            if (page.tracked) {
                untrack.emplace_back(i, page.device);
            }
            page.pointer = pointer;
            page.device = device.value_or(0);
            page.epoch = next_epoch++;
            page.tracked = want_tracking;
            if (want_tracking) {
                tracker->Track(this, i, page.device);
            }
        }
        for (const auto& [index, device] : untrack) {
            tracker->Untrack(this, index, device);
        }
        for (u32 i = 0; i < old_pages.size(); ++i) {
            if (old_pages[i].tracked) {
                tracker->Untrack(this, i, old_pages[i].device);
            }
        }
    }

    /// The entries lying (partly) in the page.
    void MarkPageAttention(u32 page) noexcept {
        if (entry_count == 0) {
            return;
        }
        const GPUVAddr page_addr = (table_addr & ~PAGE_MASK) + (u64{page} << PAGE_BITS);
        const u64 begin = page_addr > table_addr ? (page_addr - table_addr) / entry_size : 0;
        const u64 end = (std::min)(
            entry_count, (page_addr + (u64{1} << PAGE_BITS) - table_addr + entry_size - 1) /
                             entry_size);
        for (u64 index = begin; index < end; ++index) {
            MarkAttention(static_cast<u32>(index));
        }
    }

    void UntrackAll() {
        for (u32 i = 0; i < pages.size(); ++i) {
            if (pages[i].tracked) {
                pages[i].tracked = false;
                tracker->Untrack(this, i, pages[i].device);
            }
        }
    }

    std::vector<PageState> pages;
    std::shared_ptr<DescriptorTableTracker> tracker;
    /// Whether unchanged entries may be trusted between writes (graphics tables: the guest
    /// invalidates their header caches with methods Eden sees; compute launches carry their
    /// invalidations in the launch descriptor, which Eden doesn't decode).
    bool trust = false;
    u32 next_epoch = 1;
    std::pair<u64, u64> current_mapping{};
    std::vector<u64> attention;
    std::vector<u64> unresolved;
    GPUVAddr table_addr = 0;
    u64 entry_size = 1;
    u64 entry_count = 0;
};

template <typename T>
class DescriptorTable : public DescriptorTablePages {
public:
    struct Entry {
        T descriptor;
        Common::SlotId id;
        u32 generation;
        u32 header_epoch; ///< the page's epoch when the descriptor was read (0: not trusted)
        /// Texture headers: the slot of the view's image and the levels the view covers, once
        /// a read found it prepared (TextureCache::VisitImageView); ~0 otherwise.
        u32 image_slot;
        u32 level_mask;
        /// GPU table model: what the table holds for the entry since its attention was last
        /// cleared (a view or sampler id).
        Common::SlotId model_id;
        /// GPU texture table: the slot holding model_id's descriptors (texture headers).
        u32 table_slot;
        /// GPU texture table: the view the slot map holds for the entry (texture headers), from
        /// its latest resolution: unlike model_id, also while the entry isn't trusted.
        Common::SlotId table_view;
    };

    /// `mapping`: the GPU and device memory mapping generations. While they stay the same, the
    /// table's pages keep the host pointers they were translated to. With a tracker, written
    /// pages are marked and the other entries aren't read again.
    [[nodiscard]] bool Synchronize(const Tegra::MemoryManager& gpu_memory, GPUVAddr gpu_addr,
                                   u32 limit, std::pair<u64, u64> mapping,
                                   const std::shared_ptr<DescriptorTableTracker>& tracker_,
                                   bool trust_) {
        const bool ret = !(current_gpu_addr == gpu_addr && current_limit == limit);
        const bool tracking_changed = tracker != tracker_ || trust != trust_;
        if (tracking_changed) {
            UntrackAll();
            tracker = tracker_;
            trust = trust_;
        }
        if (ret) {
            Refresh(gpu_addr, limit);
        }
        if (ret || tracking_changed || mapping != current_mapping) {
            current_mapping = mapping;
            ResolvePages(gpu_memory, current_gpu_addr, (u64{current_limit} + 1) * sizeof(T),
                         ret);
        }
        return ret;
    }

    void Invalidate() noexcept {
        ++generation;
        MarkAllAttention();
    }

    [[nodiscard]] std::pair<Entry&, bool> Read(Tegra::MemoryManager const& gpu_memory, u32 index) noexcept {
        DEBUG_ASSERT(index <= current_limit);
        const GPUVAddr gpu_addr = current_gpu_addr + index * sizeof(T);
        Entry& entry = entries[index];
        bool changed;
        if (!aligned) {
            T value{};
            gpu_memory.ReadBlockUnsafe(gpu_addr, std::addressof(value), sizeof(T));
            changed = entry.descriptor != value;
            entry.descriptor = value;
            entry.header_epoch = 0;
            ++memory_reads;
        } else {
            // An aligned entry lies in one page, which maps to contiguous host memory.
            const PageState& page =
                pages[(gpu_addr >> PAGE_BITS) - (current_gpu_addr >> PAGE_BITS)];
            if (page.tracked && !page.unstable && entry.header_epoch == page.epoch) {
                // Nothing wrote the page since the entry was read.
                changed = false;
                ++trusted_reads;
                if (VerifyTrustedReads() && page.pointer &&
                    std::memcmp(std::addressof(entry.descriptor),
                                page.pointer + (gpu_addr & PAGE_MASK), sizeof(T)) != 0) {
                    ++trusted_mismatches;
                }
            } else {
                T value{};
                if (page.pointer) {
                    std::memcpy(std::addressof(value), page.pointer + (gpu_addr & PAGE_MASK),
                                sizeof(T));
                }
                changed = entry.descriptor != value;
                entry.descriptor = value;
                entry.header_epoch = page.tracked && !page.unstable ? page.epoch : 0;
                ++memory_reads;
            }
        }
        const bool is_new = entry.generation != generation || changed;
        if (is_new) {
            entry.generation = generation;
        }
        return {entry, is_new};
    }

    void Refresh(GPUVAddr gpu_addr, u32 limit) noexcept {
        current_gpu_addr = gpu_addr;
        current_limit = limit;
        aligned = gpu_addr % sizeof(T) == 0;
        ++generation;
        if (entries.size() <= limit) {
            entries.resize(std::bit_ceil(size_t{limit} + 1));
        }
        table_addr = gpu_addr;
        entry_size = sizeof(T);
        entry_count = u64{limit} + 1;
        attention.assign((entry_count + 63) / 64, ~u64{0});
        unresolved.assign((entry_count + 63) / 64, 0);
    }

    std::vector<Entry> entries;
    GPUVAddr current_gpu_addr{};
    u32 current_limit{};
    u32 generation{1};
    bool aligned{};
};

inline void DescriptorTableTracker::Track(DescriptorTablePages* table, u32 page, DAddr device) {
    owners[device >> PAGE_BITS].push_back({table, page});
    device_memory.UpdatePagesCachedCount(device & ~((u64{1} << PAGE_BITS) - 1),
                                         u64{1} << PAGE_BITS, 1);
    ++tracked;
}

inline void DescriptorTableTracker::Untrack(DescriptorTablePages* table, u32 page, DAddr device) {
    const auto it = owners.find(device >> PAGE_BITS);
    if (it == owners.end()) {
        return;
    }
    auto& list = it->second;
    const auto owner = std::ranges::find_if(
        list, [&](const Owner& o) { return o.table == table && o.page == page; });
    if (owner == list.end()) {
        return;
    }
    list.erase(owner);
    if (list.empty()) {
        owners.erase(it);
    }
    device_memory.UpdatePagesCachedCount(device & ~((u64{1} << PAGE_BITS) - 1),
                                         u64{1} << PAGE_BITS, -1);
    --tracked;
}

template <typename Func>
void DescriptorTableTracker::ForEachOwner(DAddr address, size_t size, Func&& func) {
    if (owners.empty() || size == 0) {
        return;
    }
    const u64 first = address >> PAGE_BITS;
    const u64 last = (address + size - 1) >> PAGE_BITS;
    for (u64 page = first; page <= last; ++page) {
        const auto it = owners.find(page);
        if (it == owners.end()) {
            continue;
        }
        // Copied: the callback may change the list.
        const boost::container::small_vector<Owner, 2> list = it->second;
        for (const Owner& owner : list) {
            func(owner, static_cast<DAddr>(page << PAGE_BITS));
        }
    }
}

inline void DescriptorTableTracker::NoteWrite(DAddr address, size_t size) {
    ForEachOwner(address, size, [this](const Owner& owner, DAddr) {
        owner.table->MarkWritten(owner.page);
        ++page_writes;
    });
}

inline void DescriptorTableTracker::NoteFrameEnd() {
    for (const auto& [page, list] : owners) {
        for (const Owner& owner : list) {
            owner.table->MarkStable(owner.page);
        }
    }
}

inline void DescriptorTableTracker::NoteUnmap(DAddr address, size_t size) {
    ForEachOwner(address, size, [this](const Owner& owner, DAddr page_address) {
        owner.table->DropTracking(owner.page);
        Untrack(owner.table, owner.page, page_address);
    });
}

} // namespace VideoCommon
