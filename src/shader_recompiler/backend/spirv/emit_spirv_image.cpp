// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <optional>

#include <boost/container/static_vector.hpp>

#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/backend/spirv/emit_spirv_instructions.h"
#include "shader_recompiler/backend/spirv/spirv_emit_context.h"
#include "shader_recompiler/frontend/ir/modifiers.h"

namespace Shader::Backend::SPIRV {
namespace {

enum class NonUniformKind {
    SampledImage,
    StorageImage,
    UniformTexelBuffer,
    StorageTexelBuffer,
};

[[nodiscard]] bool IsNonUniformSupported(const Profile& profile, NonUniformKind kind) noexcept {
    switch (kind) {
    case NonUniformKind::SampledImage:
        return profile.support_sampled_image_array_nonuniform_indexing;
    case NonUniformKind::StorageImage:
        return profile.support_storage_image_array_nonuniform_indexing;
    case NonUniformKind::UniformTexelBuffer:
        return profile.support_uniform_texel_buffer_array_nonuniform_indexing;
    case NonUniformKind::StorageTexelBuffer:
        return profile.support_storage_texel_buffer_array_nonuniform_indexing;
    }
    return false;
}

void DecorateNonUniform(EmitContext& ctx, Id object) {
    if (ctx.non_uniform_ids.contains(object.value)) {
        return;
    }
    ctx.Decorate(object, spv::Decoration::NonUniform);
    ctx.non_uniform_ids.insert(object.value);
}

[[nodiscard]] bool MarkNonUniform(EmitContext& ctx, Id idx, const IR::Value& index,
                                  NonUniformKind kind) {
    if (index.IsImmediate() || !IsNonUniformSupported(ctx.profile, kind)) {
        return false;
    }
    DecorateNonUniform(ctx, idx);
    switch (kind) {
    case NonUniformKind::SampledImage:
        ctx.uses_nonuniform_sampled_image = true;
        break;
    case NonUniformKind::StorageImage:
        ctx.uses_nonuniform_storage_image = true;
        break;
    case NonUniformKind::UniformTexelBuffer:
        ctx.uses_nonuniform_uniform_texel_buffer = true;
        break;
    case NonUniformKind::StorageTexelBuffer:
        ctx.uses_nonuniform_storage_texel_buffer = true;
        break;
    }
    return true;
}

class ImageOperands {
public:
    [[maybe_unused]] static constexpr bool ImageSampleOffsetAllowed = false;
    [[maybe_unused]] static constexpr bool ImageGatherOffsetAllowed = true;
    [[maybe_unused]] static constexpr bool ImageFetchOffsetAllowed = false;
    [[maybe_unused]] static constexpr bool ImageGradientOffsetAllowed = false;

    explicit ImageOperands(EmitContext& ctx, bool has_bias, bool has_lod, bool has_lod_clamp,
                           Id lod, const IR::Value& offset) {
        if (has_bias) {
            const Id bias{has_lod_clamp ? ctx.OpCompositeExtract(ctx.F32[1], lod, 0) : lod};
            Add(spv::ImageOperandsMask::Bias, bias);
        }
        if (has_lod) {
            const Id lod_value{has_lod_clamp ? ctx.OpCompositeExtract(ctx.F32[1], lod, 0) : lod};
            Add(spv::ImageOperandsMask::Lod, lod_value);
        }
        AddOffset(ctx, offset, ImageSampleOffsetAllowed);
        if (has_lod_clamp) {
            const Id lod_clamp{has_bias ? ctx.OpCompositeExtract(ctx.F32[1], lod, 1) : lod};
            Add(spv::ImageOperandsMask::MinLod, lod_clamp);
        }
    }

    explicit ImageOperands(EmitContext& ctx, const IR::Value& offset, const IR::Value& offset2) {
        if (offset2.IsEmpty()) {
            AddOffset(ctx, offset, ImageGatherOffsetAllowed);
            return;
        }
        const std::array values{offset.InstRecursive(), offset2.InstRecursive()};
        if (!values[0]->AreAllArgsImmediates() || !values[1]->AreAllArgsImmediates()) {
            LOG_WARNING(Shader_SPIRV, "Not all arguments in PTP are immediate, ignoring");
            return;
        }
        const IR::Opcode opcode{values[0]->GetOpcode()};
        if (opcode != values[1]->GetOpcode() || opcode != IR::Opcode::CompositeConstructU32x4) {
            throw LogicError("Invalid PTP arguments");
        }
        auto read{[&](unsigned int a, unsigned int b) { return static_cast<s32>(values[a]->Arg(b).U32()); }};

        const Id offsets{ctx.ConstantComposite(
            ctx.TypeArray(ctx.S32[2], ctx.Const(4U)), ctx.SConst(read(0, 0), read(0, 1)),
            ctx.SConst(read(0, 2), read(0, 3)), ctx.SConst(read(1, 0), read(1, 1)),
            ctx.SConst(read(1, 2), read(1, 3)))};
        Add(spv::ImageOperandsMask::ConstOffsets, offsets);
    }

    explicit ImageOperands(Id lod, Id ms) {
        if (Sirit::ValidId(lod)) {
            Add(spv::ImageOperandsMask::Lod, lod);
        }
        if (Sirit::ValidId(ms)) {
            Add(spv::ImageOperandsMask::Sample, ms);
        }
    }

    explicit ImageOperands(EmitContext& ctx, bool has_lod_clamp, Id derivatives,
                           u32 num_derivatives, const IR::Value& offset, Id lod_clamp) {
        if (!Sirit::ValidId(derivatives)) {
            throw LogicError("Derivatives must be present");
        }
        boost::container::static_vector<Id, 3> deriv_x_accum;
        boost::container::static_vector<Id, 3> deriv_y_accum;
        for (u32 i = 0; i < num_derivatives; ++i) {
            deriv_x_accum.push_back(ctx.OpCompositeExtract(ctx.F32[1], derivatives, i * 2));
            deriv_y_accum.push_back(ctx.OpCompositeExtract(ctx.F32[1], derivatives, i * 2 + 1));
        }
        const Id derivatives_X{ctx.OpCompositeConstruct(
            ctx.F32[num_derivatives], std::span{deriv_x_accum.data(), deriv_x_accum.size()})};
        const Id derivatives_Y{ctx.OpCompositeConstruct(
            ctx.F32[num_derivatives], std::span{deriv_y_accum.data(), deriv_y_accum.size()})};
        Add(spv::ImageOperandsMask::Grad, derivatives_X, derivatives_Y);
        AddOffset(ctx, offset, ImageGradientOffsetAllowed);
        if (has_lod_clamp) {
            Add(spv::ImageOperandsMask::MinLod, lod_clamp);
        }
    }

    explicit ImageOperands(EmitContext& ctx, bool has_lod_clamp, Id derivatives_1, Id derivatives_2,
                           const IR::Value& offset, Id lod_clamp) {
        if (!Sirit::ValidId(derivatives_1) || !Sirit::ValidId(derivatives_2)) {
            throw LogicError("Derivatives must be present");
        }
        boost::container::static_vector<Id, 3> deriv_1_accum{
            ctx.OpCompositeExtract(ctx.F32[1], derivatives_1, 0),
            ctx.OpCompositeExtract(ctx.F32[1], derivatives_1, 2),
            ctx.OpCompositeExtract(ctx.F32[1], derivatives_2, 0),
        };
        boost::container::static_vector<Id, 3> deriv_2_accum{
            ctx.OpCompositeExtract(ctx.F32[1], derivatives_1, 1),
            ctx.OpCompositeExtract(ctx.F32[1], derivatives_1, 3),
            ctx.OpCompositeExtract(ctx.F32[1], derivatives_2, 1),
        };
        const Id derivatives_id1{ctx.OpCompositeConstruct(
            ctx.F32[3], std::span{deriv_1_accum.data(), deriv_1_accum.size()})};
        const Id derivatives_id2{ctx.OpCompositeConstruct(
            ctx.F32[3], std::span{deriv_2_accum.data(), deriv_2_accum.size()})};
        Add(spv::ImageOperandsMask::Grad, derivatives_id1, derivatives_id2);
        AddOffset(ctx, offset, ImageGradientOffsetAllowed);
        if (has_lod_clamp) {
            Add(spv::ImageOperandsMask::MinLod, lod_clamp);
        }
    }

    std::span<const Id> Span() const noexcept {
        return std::span{operands.data(), operands.size()};
    }

    std::optional<spv::ImageOperandsMask> MaskOptional() const noexcept {
        return mask != spv::ImageOperandsMask{} ? std::make_optional(mask) : std::nullopt;
    }

    spv::ImageOperandsMask Mask() const noexcept {
        return mask;
    }

private:
    void AddOffset(EmitContext& ctx, const IR::Value& offset, bool runtime_offset_allowed) {
        if (offset.IsEmpty()) {
            return;
        }
        if (offset.IsImmediate()) {
            Add(spv::ImageOperandsMask::ConstOffset, ctx.SConst(static_cast<s32>(offset.U32())));
            return;
        }
        IR::Inst* const inst{offset.InstRecursive()};
        if (inst->AreAllArgsImmediates()) {
            switch (inst->GetOpcode()) {
            case IR::Opcode::CompositeConstructU32x2:
                Add(spv::ImageOperandsMask::ConstOffset,
                    ctx.SConst(static_cast<s32>(inst->Arg(0).U32()),
                               static_cast<s32>(inst->Arg(1).U32())));
                return;
            case IR::Opcode::CompositeConstructU32x3:
                Add(spv::ImageOperandsMask::ConstOffset,
                    ctx.SConst(static_cast<s32>(inst->Arg(0).U32()),
                               static_cast<s32>(inst->Arg(1).U32()),
                               static_cast<s32>(inst->Arg(2).U32())));
                return;
            case IR::Opcode::CompositeConstructU32x4:
                Add(spv::ImageOperandsMask::ConstOffset,
                    ctx.SConst(static_cast<s32>(inst->Arg(0).U32()),
                               static_cast<s32>(inst->Arg(1).U32()),
                               static_cast<s32>(inst->Arg(2).U32()),
                               static_cast<s32>(inst->Arg(3).U32())));
                return;
            default:
                break;
            }
        }
        if (runtime_offset_allowed) {
            Add(spv::ImageOperandsMask::Offset, ctx.Def(offset));
        }
    }

    void Add(spv::ImageOperandsMask new_mask, Id value) {
        mask = static_cast<spv::ImageOperandsMask>(static_cast<unsigned>(mask) |
                                                   static_cast<unsigned>(new_mask));
        operands.push_back(value);
    }

    void Add(spv::ImageOperandsMask new_mask, Id value_1, Id value_2) {
        mask = static_cast<spv::ImageOperandsMask>(static_cast<unsigned>(mask) |
                                                   static_cast<unsigned>(new_mask));
        operands.push_back(value_1);
        operands.push_back(value_2);
    }

    boost::container::static_vector<Id, 4> operands;
    spv::ImageOperandsMask mask{};
};

/// Info::uses_read_feedback: marks the array element as read. A plain store of 1 (every reader
/// stores the same value), with the index clamped to the array like the descriptor access.
void NoteArrayRead(EmitContext& ctx, const TextureDefinition& def, Id idx) {
    if (!Sirit::ValidId(ctx.read_feedback) || ctx.runtime_info.omit_read_feedback_stores) {
        return;
    }
    const Id element{ctx.OpUMin(ctx.U32[1], idx, ctx.Const(def.count - 1))};
    const Id slot{ctx.OpIAdd(ctx.U32[1], ctx.Const(def.feedback_base), element)};
    const Id pointer{
        ctx.OpAccessChain(ctx.read_feedback_pointer, ctx.read_feedback, ctx.u32_zero_value, slot)};
    // Many invocations store the same value (1) to the same word. Strictly a data race in
    // Vulkan's memory model, but it can't produce another value. An atomic store was tried
    // (2026-11-27): RADV crashed building MP4's pipelines right after, so plain stores.
    ctx.OpStore(pointer, ctx.Const(1U));
}

/// The element of a texture array an access reads: its index clamped to the draw's limit for
/// the array, when it has one (TEXTURE_ARRAY_LIMITS_OFFSET).
Id TextureArrayElement(EmitContext& ctx, const TextureDefinition& def, Id idx) {
    if (def.clamp_to_count) {
        idx = ctx.OpUMin(ctx.U32[1], idx, ctx.Const(def.count - 1));
    }
    if (def.limit_slot == NO_LIMIT_SLOT) {
        return idx;
    }
    const Id pointer_type{ctx.TypePointer(spv::StorageClass::PushConstant, ctx.U32[1])};
    const Id pointer{ctx.OpAccessChain(pointer_type, ctx.rescaling_push_constants,
                                       ctx.Const(ctx.texture_array_limits_member_index),
                                       ctx.Const(def.limit_slot))};
    return ctx.OpUMin(ctx.U32[1], idx, ctx.OpLoad(ctx.U32[1], pointer));
}

/// GPU texture table: what an element of a table array reads.
struct TableElement {
    Id image;
    Id sampler;
    Id entry; ///< its texture entry (TEXTURE_TABLE_ENTRY_*)
};

Id LoadTableMapWord(EmitContext& ctx, Id word) {
    const Id pointer{ctx.OpAccessChain(ctx.texture_table_map_pointer, ctx.texture_table_map,
                                       ctx.u32_zero_value, word)};
    return ctx.OpLoad(ctx.U32[1], pointer);
}

/// The handle of an element, as the CPU reads it for a draw: its constant buffer word, masked;
/// 0 for elements past the end of the constant buffer (the limit word says how many fit).
Id TableHandle(EmitContext& ctx, const TextureDefinition& def, Id element, Id resolved) {
    const Id in_range{ctx.OpULessThan(ctx.U1, element, resolved)};
    // Elements past the end read word 0 instead, which the bound buffer always holds.
    Id byte_offset{ctx.OpIAdd(ctx.U32[1], ctx.Const(def.cbuf_offset),
                              ctx.OpIMul(ctx.U32[1], element, ctx.Const(def.stride)))};
    byte_offset = ctx.OpSelect(ctx.U32[1], in_range, byte_offset, ctx.u32_zero_value);
    Id raw;
    if (ctx.profile.support_descriptor_aliasing) {
        const Id word{ctx.OpShiftRightLogical(ctx.U32[1], byte_offset, ctx.Const(2U))};
        const Id pointer{ctx.OpAccessChain(ctx.uniform_types.U32, ctx.cbufs[def.cbuf_index].U32,
                                           ctx.u32_zero_value, word)};
        raw = ctx.OpLoad(ctx.U32[1], pointer);
    } else {
        const Id vector_index{ctx.OpShiftRightLogical(ctx.U32[1], byte_offset, ctx.Const(4U))};
        const Id pointer{ctx.OpAccessChain(ctx.uniform_types.U32x4,
                                           ctx.cbufs[def.cbuf_index].U32x4, ctx.u32_zero_value,
                                           vector_index)};
        const Id vector{ctx.OpLoad(ctx.U32[4], pointer)};
        const Id component{ctx.OpBitwiseAnd(
            ctx.U32[1], ctx.OpShiftRightLogical(ctx.U32[1], byte_offset, ctx.Const(2U)),
            ctx.Const(3U))};
        raw = ctx.OpVectorExtractDynamic(ctx.U32[1], vector, component);
    }
    raw = ctx.OpBitwiseAnd(ctx.U32[1], raw, ctx.Const(def.mask));
    return ctx.OpSelect(ctx.U32[1], in_range, raw, ctx.u32_zero_value);
}

/// An entry of the slot map version: `index` past `limit_word`'s value reads `null_word`.
Id TableMapEntry(EmitContext& ctx, Id version, Id index, TextureTableMapWord limit_word,
                 TextureTableMapWord null_word, Id directory) {
    const Id limit{LoadTableMapWord(ctx, ctx.OpIAdd(ctx.U32[1], version, ctx.Const(
                                                                           u32{limit_word})))};
    const Id clamped{ctx.OpUMin(ctx.U32[1], index, limit)};
    const Id page_index{
        ctx.OpShiftRightLogical(ctx.U32[1], clamped, ctx.Const(TEXTURE_TABLE_PAGE_SHIFT))};
    const Id page{LoadTableMapWord(ctx, ctx.OpIAdd(ctx.U32[1], directory, page_index))};
    const Id in_page{
        ctx.OpBitwiseAnd(ctx.U32[1], clamped, ctx.Const(TEXTURE_TABLE_PAGE_SIZE - 1))};
    const Id entry{LoadTableMapWord(ctx, ctx.OpIAdd(ctx.U32[1], page, in_page))};
    const Id null_entry{
        LoadTableMapWord(ctx, ctx.OpIAdd(ctx.U32[1], version, ctx.Const(u32{null_word})))};
    return ctx.OpSelect(ctx.U32[1], ctx.OpUGreaterThan(ctx.U1, index, limit), null_entry, entry);
}

/// The texture and sampler an element of a table array reads: its handle from the constant
/// buffer, the header indices in it, their slots in the draw's slot map version, and the
/// descriptors in those slots.
TableElement LoadTableElement(EmitContext& ctx, const TextureDefinition& def, Id element,
                              bool need_sampler) {
    const Id push_u32{ctx.TypePointer(spv::StorageClass::PushConstant, ctx.U32[1])};
    const Id limit_word{ctx.OpLoad(
        ctx.U32[1], ctx.OpAccessChain(push_u32, ctx.rescaling_push_constants,
                                      ctx.Const(ctx.texture_array_limits_member_index),
                                      ctx.Const(def.limit_slot)))};
    const Id version{ctx.OpLoad(
        ctx.U32[1], ctx.OpAccessChain(push_u32, ctx.rescaling_push_constants,
                                      ctx.Const(ctx.texture_table_map_member_index)))};
    const Id resolved{
        ctx.OpBitwiseAnd(ctx.U32[1], limit_word, ctx.Const(~TEXTURE_TABLE_VIA_HEADER_INDEX))};
    const Id via_header{ctx.OpINotEqual(
        ctx.U1, ctx.OpBitwiseAnd(ctx.U32[1], limit_word, ctx.Const(TEXTURE_TABLE_VIA_HEADER_INDEX)),
        ctx.u32_zero_value)};
    const Id raw{TableHandle(ctx, def, element, resolved)};
    // Tegra::Texture::TexturePair: the texture header index in bits 0-19 and the sampler's in
    // bits 20-31, or both the whole handle.
    const Id texture_index{
        ctx.OpSelect(ctx.U32[1], via_header, raw, ctx.OpBitwiseAnd(ctx.U32[1], raw,
                                                                   ctx.Const(0xfffffU)))};
    const Id texture_directory{
        ctx.OpIAdd(ctx.U32[1], version, ctx.Const(u32{TEXTURE_TABLE_MAP_TEXTURE_DIRECTORY}))};
    const Id entry{TableMapEntry(ctx, version, texture_index, TEXTURE_TABLE_MAP_TEXTURE_LIMIT,
                                 TEXTURE_TABLE_MAP_NULL_TEXTURE, texture_directory)};
    const Id slot{ctx.OpBitwiseAnd(ctx.U32[1], entry, ctx.Const(TEXTURE_TABLE_ENTRY_SLOT_MASK))};
    DecorateNonUniform(ctx, slot);
    const Id image_pointer{ctx.OpAccessChain(ctx.texture_table_image_pointers[def.table_kind],
                                             ctx.texture_table_images[def.table_kind], slot)};
    DecorateNonUniform(ctx, image_pointer);
    const Id image{ctx.OpLoad(def.image_type, image_pointer)};
    DecorateNonUniform(ctx, image);
    Id sampler{};
    if (need_sampler) {
        const Id sampler_index{ctx.OpSelect(ctx.U32[1], via_header, raw,
                                            ctx.OpShiftRightLogical(ctx.U32[1], raw,
                                                                    ctx.Const(20U)))};
        const Id sampler_directory{ctx.OpIAdd(
            ctx.U32[1], version,
            LoadTableMapWord(ctx, ctx.OpIAdd(ctx.U32[1], version,
                                             ctx.Const(u32{TEXTURE_TABLE_MAP_SAMPLER_DIRECTORY}))))};
        const Id base{TableMapEntry(ctx, version, sampler_index, TEXTURE_TABLE_MAP_SAMPLER_LIMIT,
                                    TEXTURE_TABLE_MAP_NULL_SAMPLER, sampler_directory)};
        const Id sampler_class{ctx.OpBitwiseAnd(
            ctx.U32[1],
            ctx.OpShiftRightLogical(ctx.U32[1], entry, ctx.Const(TEXTURE_TABLE_ENTRY_CLASS_SHIFT)),
            ctx.Const(TEXTURE_TABLE_ENTRY_CLASS_MASK))};
        const Id sampler_slot{ctx.OpIAdd(ctx.U32[1], base, sampler_class)};
        DecorateNonUniform(ctx, sampler_slot);
        const Id sampler_pointer{ctx.OpAccessChain(ctx.texture_table_sampler_pointer,
                                                   ctx.texture_table_samplers, sampler_slot)};
        DecorateNonUniform(ctx, sampler_pointer);
        sampler = ctx.OpLoad(ctx.texture_table_sampler_type, sampler_pointer);
        DecorateNonUniform(ctx, sampler);
    }
    return {image, sampler, entry};
}

Id TableArrayIndex(EmitContext& ctx, const IR::Value& index) {
    return index.IsImmediate() ? ctx.Const(index.U32()) : ctx.Def(index);
}

/// Whether an access to a texture reads its texels (samples, fetches, gathers) or only its
/// properties (size, levels, LOD queries), which don't report the element as read.
enum class TexelAccess : bool { Read, QueryOnly };

Id Texture(EmitContext& ctx, IR::TextureInstInfo info, const IR::Value& index,
           TexelAccess access = TexelAccess::Read) {
    const TextureDefinition& def{ctx.textures.at(info.descriptor_index)};
    if (def.gpu_table) {
        const Id idx{TableArrayIndex(ctx, index)};
        if (access == TexelAccess::Read) {
            NoteArrayRead(ctx, def, idx);
        }
        const TableElement element{LoadTableElement(ctx, def, idx, true)};
        const Id object{ctx.OpSampledImage(def.sampled_type, element.image, element.sampler)};
        DecorateNonUniform(ctx, object);
        return object;
    }
    if (def.count > 1) {
        auto const idx = TextureArrayElement(
            ctx, def, index.IsImmediate() ? ctx.Const(index.U32()) : ctx.Def(index));
        const bool non_uniform{MarkNonUniform(ctx, idx, index, NonUniformKind::SampledImage)};
        if (access == TexelAccess::Read) {
            NoteArrayRead(ctx, def, idx);
        }
        const Id pointer{ctx.OpAccessChain(def.pointer_type, def.id, idx)};
        const Id object{ctx.OpLoad(def.sampled_type, pointer)};
        if (non_uniform) {
            DecorateNonUniform(ctx, pointer);
            DecorateNonUniform(ctx, object);
        }
        return object;
    } else {
        return ctx.OpLoad(def.sampled_type, def.id);
    }
}

Id TextureImage(EmitContext& ctx, IR::TextureInstInfo info, const IR::Value& index,
                TexelAccess access = TexelAccess::Read) {
    if (info.type == TextureType::Buffer) {
        const TextureBufferDefinition& def{ctx.texture_buffers.at(info.descriptor_index)};
        if (def.count > 1) {
            const Id idx{index.IsImmediate() ? ctx.Const(index.U32()) : ctx.Def(index)};
            const bool non_uniform{
                MarkNonUniform(ctx, idx, index, NonUniformKind::UniformTexelBuffer)};
            const Id ptr{ctx.OpAccessChain(ctx.image_buffer_type, def.id, idx)};
            const Id object{ctx.OpLoad(ctx.image_buffer_type, ptr)};
            if (non_uniform) {
                DecorateNonUniform(ctx, ptr);
                DecorateNonUniform(ctx, object);
            }
            return object;
        }
        return ctx.OpLoad(ctx.image_buffer_type, def.id);
    } else {
        const TextureDefinition& def{ctx.textures.at(info.descriptor_index)};
        if (def.gpu_table) {
            const Id idx{TableArrayIndex(ctx, index)};
            if (access == TexelAccess::Read) {
                NoteArrayRead(ctx, def, idx);
            }
            return LoadTableElement(ctx, def, idx, false).image;
        }
        if (def.count > 1) {
            auto const idx = TextureArrayElement(
                ctx, def, index.IsImmediate() ? ctx.Const(index.U32()) : ctx.Def(index));
            const bool non_uniform{MarkNonUniform(ctx, idx, index, NonUniformKind::SampledImage)};
            if (access == TexelAccess::Read) {
                NoteArrayRead(ctx, def, idx);
            }
            const Id ptr = ctx.OpAccessChain(def.pointer_type, def.id, idx);
            const Id object = ctx.OpLoad(def.sampled_type, ptr);
            const Id image = ctx.OpImage(def.image_type, object);
            if (non_uniform) {
                DecorateNonUniform(ctx, ptr);
                DecorateNonUniform(ctx, object);
                DecorateNonUniform(ctx, image);
            }
            return image;
        }
        return ctx.OpImage(def.image_type, ctx.OpLoad(def.sampled_type, def.id));
    }
}

std::pair<Id, bool> Image(EmitContext& ctx, const IR::Value& index, IR::TextureInstInfo info) {
    if (info.type == TextureType::Buffer) {
        const ImageBufferDefinition def{ctx.image_buffers.at(info.descriptor_index)};
        if (def.count > 1) {
            const Id idx{index.IsImmediate() ? ctx.Const(index.U32()) : ctx.Def(index)};
            const bool non_uniform{
                MarkNonUniform(ctx, idx, index, NonUniformKind::StorageTexelBuffer)};
            const Id ptr{ctx.OpAccessChain(def.pointer_type, def.id, idx)};
            const Id image{ctx.OpLoad(def.image_type, ptr)};
            if (non_uniform) {
                DecorateNonUniform(ctx, ptr);
                DecorateNonUniform(ctx, image);
            }
            return {image, def.is_integer};
        }
        return {ctx.OpLoad(def.image_type, def.id), def.is_integer};
    } else {
        const ImageDefinition def{ctx.images.at(info.descriptor_index)};
        if (def.count > 1) {
            const Id idx{index.IsImmediate() ? ctx.Const(index.U32()) : ctx.Def(index)};
            const bool non_uniform{MarkNonUniform(ctx, idx, index, NonUniformKind::StorageImage)};
            const Id ptr{ctx.OpAccessChain(def.pointer_type, def.id, idx)};
            const Id image{ctx.OpLoad(def.image_type, ptr)};
            if (non_uniform) {
                DecorateNonUniform(ctx, ptr);
                DecorateNonUniform(ctx, image);
            }
            return {image, def.is_integer};
        }
        return {ctx.OpLoad(def.image_type, def.id), def.is_integer};
    }
}

bool IsTextureMsaa(EmitContext& ctx, const IR::TextureInstInfo& info) {
    if (info.type == TextureType::Buffer) {
        return false;
    }
    return ctx.textures.at(info.descriptor_index).is_multisample;
}

bool IsTextureInteger(EmitContext& ctx, const IR::TextureInstInfo& info) {
    if (info.type == TextureType::Buffer) {
        return false;
    }
    return ctx.textures.at(info.descriptor_index).is_integer;
}

Id Decorate(EmitContext& ctx, IR::Inst* inst, Id sample) {
    const auto info{inst->Flags<IR::TextureInstInfo>()};
    if (info.relaxed_precision != 0) {
        ctx.Decorate(sample, spv::Decoration::RelaxedPrecision);
    }
    return sample;
}

template <typename MethodPtrType, typename... Args>
Id Emit(MethodPtrType sparse_ptr, MethodPtrType non_sparse_ptr, EmitContext& ctx, IR::Inst* inst,
        Id result_type, Args&&... args) {
    IR::Inst* const sparse{inst->GetAssociatedPseudoOperation(IR::Opcode::GetSparseFromOp)};
    if (!sparse) {
        return Decorate(ctx, inst, (ctx.*non_sparse_ptr)(result_type, std::forward<Args>(args)...));
    }
    const Id struct_type{ctx.TypeStruct(ctx.U32[1], result_type)};
    const Id sample{(ctx.*sparse_ptr)(struct_type, std::forward<Args>(args)...)};
    const Id resident_code{ctx.OpCompositeExtract(ctx.U32[1], sample, 0U)};
    sparse->SetDefinition(ctx.OpImageSparseTexelsResident(ctx.U1, resident_code));
    sparse->Invalidate();
    Decorate(ctx, inst, sample);
    return ctx.OpCompositeExtract(result_type, sample, 1U);
}

Id IsScaled(EmitContext& ctx, const IR::Value& index, Id member_index, u32 base_index) {
    const Id push_constant_u32{ctx.TypePointer(spv::StorageClass::PushConstant, ctx.U32[1])};
    Id bit{};
    if (index.IsImmediate()) {
        // Use BitwiseAnd instead of BitfieldExtract for better codegen on Nvidia OpenGL.
        // LOP32I.NZ is used to set the predicate rather than BFE+ISETP.
        const u32 index_value{index.U32() + base_index};
        const Id word_index{ctx.Const(index_value / 32)};
        const Id bit_index_mask{ctx.Const(1u << (index_value % 32))};
        const Id pointer{ctx.OpAccessChain(push_constant_u32, ctx.rescaling_push_constants,
                                           member_index, word_index)};
        const Id word{ctx.OpLoad(ctx.U32[1], pointer)};
        bit = ctx.OpBitwiseAnd(ctx.U32[1], word, bit_index_mask);
    } else {
        Id index_value{ctx.Def(index)};
        if (base_index != 0) {
            index_value = ctx.OpIAdd(ctx.U32[1], index_value, ctx.Const(base_index));
        }
        const Id word_index{ctx.OpShiftRightLogical(ctx.U32[1], index_value, ctx.Const(5u))};
        const Id bit_index{ctx.OpBitwiseAnd(ctx.U32[1], index_value, ctx.Const(31u))};
        const Id pointer{ctx.OpAccessChain(push_constant_u32, ctx.rescaling_push_constants,
                                           member_index, word_index)};
        const Id word{ctx.OpLoad(ctx.U32[1], pointer)};
        const Id bit_index_mask{ctx.OpShiftLeftLogical(ctx.U32[1], ctx.Const(1u), bit_index)};
        bit = ctx.OpBitwiseAnd(ctx.U32[1], word, bit_index_mask);
    }
    return ctx.OpINotEqual(ctx.U1, bit, ctx.u32_zero_value);
}

Id BitTest(EmitContext& ctx, Id mask, Id bit) {
    const Id shifted{ctx.OpShiftRightLogical(ctx.U32[1], mask, bit)};
    const Id bit_value{ctx.OpBitwiseAnd(ctx.U32[1], shifted, ctx.Const(1u))};
    return ctx.OpINotEqual(ctx.U1, bit_value, ctx.u32_zero_value);
}

/// Surface model (Profile::surface_logical): whether a single 2D texture is bound as the
/// top-left part of a larger image, and its logical size (from the push constants).
struct SurfaceLogical {
    Id is_logical; ///< bool
    Id size_u;     ///< uvec2
    Id size_f;     ///< vec2
};
std::optional<SurfaceLogical> SurfaceLogicalOf(EmitContext& ctx,
                                               const IR::TextureInstInfo& info,
                                               const IR::Value& index) {
    if (!ctx.profile.surface_logical || !IsSurfaceLogicalType(info.type)) {
        return std::nullopt;
    }
    const TextureDefinition& def{ctx.textures.at(info.descriptor_index)};
    if (def.is_multisample) {
        return std::nullopt;
    }
    const auto from_extent{[&](Id is_logical, Id extent) {
        const Id width{ctx.OpBitwiseAnd(ctx.U32[1], extent, ctx.Const(0xffffu))};
        const Id height{ctx.OpShiftRightLogical(ctx.U32[1], extent, ctx.Const(16u))};
        return SurfaceLogical{
            .is_logical = is_logical,
            .size_u = ctx.OpCompositeConstruct(ctx.U32[2], width, height),
            .size_f = ctx.OpCompositeConstruct(ctx.F32[2], ctx.OpConvertUToF(ctx.F32[1], width),
                                               ctx.OpConvertUToF(ctx.F32[1], height)),
        };
    }};
    if (def.gpu_table) {
        // An element of a table array: its slot's logical size (TEXTURE_TABLE_LOGICAL_WORDS).
        const Id entry{LoadTableElement(ctx, def, TableArrayIndex(ctx, index), false).entry};
        const Id slot{
            ctx.OpBitwiseAnd(ctx.U32[1], entry, ctx.Const(TEXTURE_TABLE_ENTRY_SLOT_MASK))};
        const Id extent{LoadTableMapWord(ctx, slot)};
        return from_extent(ctx.OpINotEqual(ctx.U1, extent, ctx.u32_zero_value), extent);
    }
    if (!ctx.uses_surface_logical || def.count != 1) {
        return std::nullopt;
    }
    const u32 global{info.descriptor_index + ctx.texture_rescaling_index};
    const u32 word{global / 32};
    const u32 bit{global % 32};
    const Id push_u32{ctx.TypePointer(spv::StorageClass::PushConstant, ctx.U32[1])};
    const auto load_word{[&](u32 member, Id element) {
        return ctx.OpLoad(ctx.U32[1], ctx.OpAccessChain(push_u32, ctx.rescaling_push_constants,
                                                        ctx.Const(member), element));
    }};
    const Id bits{load_word(ctx.surface_logical_bits_member_index, ctx.Const(word))};
    const Id is_logical{ctx.OpINotEqual(
        ctx.U1, ctx.OpBitwiseAnd(ctx.U32[1], bits, ctx.Const(1u << bit)), ctx.u32_zero_value)};
    // Its size is the one after those of the logical textures before it.
    Id slot{ctx.OpBitCount(ctx.U32[1],
                           ctx.OpBitwiseAnd(ctx.U32[1], bits, ctx.Const((1u << bit) - 1u)))};
    for (u32 i = 0; i < word; ++i) {
        slot = ctx.OpIAdd(ctx.U32[1], slot,
                          ctx.OpBitCount(ctx.U32[1], load_word(ctx.surface_logical_bits_member_index,
                                                               ctx.Const(i))));
    }
    slot = ctx.OpUMin(ctx.U32[1], slot, ctx.Const(MAX_SURFACE_LOGICAL_TEXTURES - 1));
    return from_extent(is_logical, load_word(ctx.surface_logical_extents_member_index, slot));
}

/// Normalized coordinates of a texture bound as part of a larger image: clamped to the texel
/// centers at its logical edges (clamp-to-edge, so filtering never reaches past them), then
/// scaled to the image. Texel (x, y) is the image's texel (x, y).
/// The coordinate components of a logical texture's normalized coordinates: x and y, then the
/// array layer or z, kept as they are (LOD queries of arrays take x and y only).
u32 SurfaceLogicalComponents(const IR::TextureInstInfo& info, bool lod_query) {
    return info.type == TextureType::Color2D || (lod_query && info.type == TextureType::ColorArray2D)
               ? 2
               : 3;
}
/// The x and y of a vector of 2 or 3 components.
Id SurfaceXY(EmitContext& ctx, Id type, Id vector, u32 components) {
    return components == 2 ? vector : ctx.OpVectorShuffle(type, vector, vector, 0U, 1U);
}

/// A texel offset operand (constant or runtime, 2 or 3 components) as a float vector.
Id SurfaceOffsetVector(EmitContext& ctx, const IR::Value& offset, u32 components) {
    if (!offset.IsImmediate()) {
        IR::Inst* const inst{offset.InstRecursive()};
        if (inst->AreAllArgsImmediates() &&
            (inst->GetOpcode() == IR::Opcode::CompositeConstructU32x2 ||
             inst->GetOpcode() == IR::Opcode::CompositeConstructU32x3)) {
            const auto arg{[&](size_t i) {
                return ctx.Const(static_cast<f32>(static_cast<s32>(inst->Arg(i).U32())));
            }};
            return components == 2 ? ctx.ConstantComposite(ctx.F32[2], arg(0), arg(1))
                                   : ctx.ConstantComposite(ctx.F32[3], arg(0), arg(1), arg(2));
        }
    }
    return ctx.OpConvertSToF(ctx.F32[components],
                             ctx.OpBitcast(ctx.S32[components], ctx.Def(offset)));
}

/// Where a gather on a logical texture sampled, for SurfaceGatherEdges: its logical flag and the
/// position in its texels, offset included, before the edge clamp.
struct SurfaceGatherPosition {
    Id is_logical; ///< bool
    Id texel;      ///< vec2
    Id size;       ///< vec2, the logical size
};

/// `offset` (sample and single-offset gather operands), which the caller keeps as its operand:
/// an image of its own takes it as it is (the hardware offset applies in the selected mip's
/// texels). A texture bound as part of a larger image (one mip level only) has it added before
/// the logical clamp, so the clamp sees it (applied after the clamp, it could read past the
/// logical size), and subtracted after the scaling, where the hardware adds it back.
Id SurfaceLogicalCoords(EmitContext& ctx, const IR::TextureInstInfo& info, const IR::Value& index,
                        Id coords, bool lod_query = false, const IR::Value* offset = nullptr,
                        SurfaceGatherPosition* gather = nullptr) {
    const std::optional<SurfaceLogical> logical{SurfaceLogicalOf(ctx, info, index)};
    if (!logical) {
        return coords;
    }
    const u32 components{SurfaceLogicalComponents(info, lod_query)};
    const Id full_coords{coords};
    const Id own_coords{SurfaceXY(ctx, ctx.F32[2], coords, components)};
    coords = own_coords;
    const Id image{TextureImage(ctx, info, index, TexelAccess::QueryOnly)};
    const u32 query_components{info.type == TextureType::Color2D ? 2u : 3u};
    const Id full_size{
        ctx.OpImageQuerySizeLod(ctx.U32[query_components], image, ctx.u32_zero_value)};
    const Id physical{ctx.OpConvertUToF(
        ctx.F32[2], SurfaceXY(ctx, ctx.U32[2], full_size, query_components))};
    Id hardware_offset{};
    if (offset != nullptr && !offset->IsEmpty() && !offset->IsImmediate() && !lod_query) {
        const u32 offset_components{info.type == TextureType::Color3D ? 3u : 2u};
        const Id offset_xy{SurfaceXY(ctx, ctx.F32[2],
                                     SurfaceOffsetVector(ctx, *offset, offset_components),
                                     offset_components)};
        coords = ctx.OpFAdd(ctx.F32[2], coords, ctx.OpFDiv(ctx.F32[2], offset_xy, logical->size_f));
        hardware_offset = ctx.OpFDiv(ctx.F32[2], offset_xy, physical);
    }
    if (gather != nullptr) {
        *gather = SurfaceGatherPosition{
            .is_logical = logical->is_logical,
            .texel = ctx.OpFMul(ctx.F32[2], coords, logical->size_f),
            .size = logical->size_f,
        };
    }
    const Id half{ctx.Const(0.5f)};
    const Id one{ctx.Const(1.0f)};
    const Id half_texel{
        ctx.OpFDiv(ctx.F32[2], ctx.ConstantComposite(ctx.F32[2], half, half), logical->size_f)};
    // The right and bottom edges are inside the image: clamped a little before the last texel
    // center, so filtering and gathers (2x2 footprints, also at zero weight: 0 * NaN is NaN)
    // never read the larger image's texels past the size, which may hold anything. The left and
    // top edges are the image's own (clamp to edge as for the texture's own image).
    const Id inset{ctx.Const(0.5f + 1.0f / 128.0f)};
    const Id high_inset{
        ctx.OpFDiv(ctx.F32[2], ctx.ConstantComposite(ctx.F32[2], inset, inset), logical->size_f)};
    const Id high{ctx.OpFMax(
        ctx.F32[2], ctx.OpFSub(ctx.F32[2], ctx.ConstantComposite(ctx.F32[2], one, one), high_inset),
        half_texel)};
    const Id clamped{ctx.OpFClamp(ctx.F32[2], coords, half_texel, high)};
    Id scaled{
        ctx.OpFMul(ctx.F32[2], clamped, ctx.OpFDiv(ctx.F32[2], logical->size_f, physical))};
    if (Sirit::ValidId(hardware_offset)) {
        scaled = ctx.OpFSub(ctx.F32[2], scaled, hardware_offset);
    }
    const Id bvec2{ctx.TypeVector(ctx.U1, 2)};
    const Id select{ctx.OpCompositeConstruct(bvec2, logical->is_logical, logical->is_logical)};
    const Id xy{ctx.OpSelect(ctx.F32[2], select, scaled, own_coords)};
    // The layer or z as it was.
    return components == 2 ? xy : ctx.OpVectorShuffle(ctx.F32[3], xy, full_coords, 0U, 1U, 4U);
}

/// A gather's four texels at a logical texture's edges, as clamp to edge addresses them: past
/// the last texel center both columns (rows) are the last one, before the first both are the
/// first. The clamped coordinates keep the 2x2 footprint inside the logical size, one texel in
/// from where clamp to edge puts it; the taps are copied across instead.
/// Components: x (i0, j1), y (i1, j1), z (i1, j0), w (i0, j0).
Id SurfaceGatherEdges(EmitContext& ctx, bool is_integer, Id color,
                      const SurfaceGatherPosition& position) {
    const Id type{is_integer ? ctx.U32[4] : ctx.F32[4]};
    const Id component_type{is_integer ? ctx.U32[1] : ctx.F32[1]};
    const auto tap{[&](u32 i) { return ctx.OpCompositeExtract(component_type, color, i); }};
    Id x{tap(0)};
    Id y{tap(1)};
    Id z{tap(2)};
    Id w{tap(3)};
    const Id half{ctx.Const(0.5f)};
    const Id one{ctx.Const(1.0f)};
    const auto axis_of{[&](Id vector, u32 axis) {
        return ctx.OpCompositeExtract(ctx.F32[1], vector, axis);
    }};
    // Past the last texel center: only with two or more texels (the clamped footprint is then
    // the last two; with one it is that texel and the one after).
    const auto past_end{[&](u32 axis) {
        const Id texel{axis_of(position.texel, axis)};
        const Id size{axis_of(position.size, axis)};
        const Id past{ctx.OpFOrdGreaterThanEqual(ctx.U1, texel, ctx.OpFSub(ctx.F32[1], size, half))};
        return ctx.OpLogicalAnd(ctx.U1, position.is_logical,
                                ctx.OpLogicalAnd(ctx.U1, past,
                                                 ctx.OpFOrdGreaterThan(ctx.U1, size, one)));
    }};
    const auto before_start{[&](u32 axis) {
        return ctx.OpLogicalAnd(ctx.U1, position.is_logical,
                                ctx.OpFOrdLessThan(ctx.U1, axis_of(position.texel, axis), half));
    }};
    const auto pick{[&](Id condition, Id from, Id to) {
        return ctx.OpSelect(component_type, condition, from, to);
    }};
    // Columns: i1 takes i0 before the left edge, i0 takes i1 past the right.
    const Id left{before_start(0)};
    y = pick(left, x, y);
    z = pick(left, w, z);
    const Id right{past_end(0)};
    x = pick(right, y, x);
    w = pick(right, z, w);
    // Rows: j1 takes j0 before the top edge, j0 takes j1 past the bottom.
    const Id top{before_start(1)};
    x = pick(top, w, x);
    y = pick(top, z, y);
    const Id bottom{past_end(1)};
    w = pick(bottom, x, w);
    z = pick(bottom, y, z);
    return ctx.OpCompositeConstruct(type, x, y, z, w);
}

Id ImageGatherSubpixelOffset(EmitContext& ctx, const IR::TextureInstInfo& info, Id texture,
                             Id coords) {
    // Apply a subpixel offset of 1/512 the texel size of the texture to ensure same rounding on
    // AMD hardware as on Maxwell or other Nvidia architectures.
    const auto calculate_coords{[&](size_t dim) {
        const Id nudge{ctx.Const(0x1p-9f)};
        const Id image_size{ctx.OpImageQuerySizeLod(ctx.U32[dim], texture, ctx.u32_zero_value)};
        Id offset{dim == 2 ? ctx.ConstantComposite(ctx.F32[dim], nudge, nudge)
                           : ctx.ConstantComposite(ctx.F32[dim], nudge, nudge, ctx.f32_zero_value)};
        offset = ctx.OpFDiv(ctx.F32[dim], offset, ctx.OpConvertUToF(ctx.F32[dim], image_size));
        return ctx.OpFAdd(ctx.F32[dim], coords, offset);
    }};
    switch (info.type) {
    case TextureType::Color2D:
    case TextureType::Color2DRect:
        return calculate_coords(2);
    case TextureType::ColorArray2D:
    case TextureType::ColorCube:
        return calculate_coords(3);
    default:
        return coords;
    }
}

void AddOffsetToCoordinates(EmitContext& ctx, const IR::TextureInstInfo& info, Id& coords,
                            Id offset) {
    if (!Sirit::ValidId(offset)) {
        return;
    }

    Id result_type{};
    switch (info.type) {
    case TextureType::Buffer:
    case TextureType::Color1D: {
        result_type = ctx.U32[1];
        break;
    }
    case TextureType::ColorArray1D:
        offset = ctx.OpCompositeConstruct(ctx.U32[2], offset, ctx.u32_zero_value);
        [[fallthrough]];
    case TextureType::Color2D:
    case TextureType::Color2DRect: {
        result_type = ctx.U32[2];
        break;
    }
    case TextureType::ColorArray2D:
        offset = ctx.OpCompositeConstruct(ctx.U32[3], ctx.OpCompositeExtract(ctx.U32[1], offset, 0),
                                          ctx.OpCompositeExtract(ctx.U32[1], offset, 1),
                                          ctx.u32_zero_value);
        [[fallthrough]];
    case TextureType::Color3D: {
        result_type = ctx.U32[3];
        break;
    }
    case TextureType::ColorCube:
    case TextureType::ColorArrayCube:
        return;
    }
    coords = ctx.OpIAdd(result_type, coords, offset);
}
} // Anonymous namespace

Id EmitBindlessImageSampleImplicitLod(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBindlessImageSampleExplicitLod(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBindlessImageSampleDrefImplicitLod(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBindlessImageSampleDrefExplicitLod(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBindlessImageGather(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBindlessImageGatherDref(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBindlessImageFetch(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBindlessImageQueryDimensions(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBindlessImageQueryLod(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBindlessImageGradient(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBindlessImageRead(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBindlessImageWrite(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBoundImageSampleImplicitLod(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBoundImageSampleExplicitLod(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBoundImageSampleDrefImplicitLod(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBoundImageSampleDrefExplicitLod(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBoundImageGather(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBoundImageGatherDref(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBoundImageFetch(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBoundImageQueryDimensions(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBoundImageQueryLod(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBoundImageGradient(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBoundImageRead(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBoundImageWrite(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitImageSampleImplicitLod(EmitContext& ctx, IR::Inst* inst, const IR::Value& index, Id coords,
                              Id bias_lc, const IR::Value& offset) {
    const auto info{inst->Flags<IR::TextureInstInfo>()};
    coords = SurfaceLogicalCoords(ctx, info, index, coords, false, &offset);
    const IR::Value& operand_offset{offset};
    const bool is_integer{IsTextureInteger(ctx, info)};
    const Id result_type{is_integer ? ctx.U32[4] : ctx.F32[4]};
    Id color;
    if (ctx.stage == Stage::Fragment) {
        const ImageOperands operands(ctx, info.has_bias != 0, false, info.has_lod_clamp != 0,
                                     bias_lc, operand_offset);
        color = Emit(&EmitContext::OpImageSparseSampleImplicitLod,
                    &EmitContext::OpImageSampleImplicitLod, ctx, inst, result_type,
                    Texture(ctx, info, index), coords, operands.MaskOptional(), operands.Span());
    } else {
        // We can't use implicit lods on non-fragment stages on SPIR-V. Maxwell hardware behaves as
        // if the lod was explicitly zero.  This may change on Turing with implicit compute
        // derivatives
        const Id lod{ctx.Const(0.0f)};
        const ImageOperands operands(ctx, false, true, info.has_lod_clamp != 0, lod, operand_offset);
        color = Emit(&EmitContext::OpImageSparseSampleExplicitLod,
                    &EmitContext::OpImageSampleExplicitLod, ctx, inst, result_type,
                    Texture(ctx, info, index), coords, operands.Mask(), operands.Span());
    }
    return is_integer ? ctx.OpBitcast(ctx.F32[4], color) : color;
}

Id EmitImageSampleExplicitLod(EmitContext& ctx, IR::Inst* inst, const IR::Value& index, Id coords,
                              Id lod, const IR::Value& offset) {
    const auto info{inst->Flags<IR::TextureInstInfo>()};
    coords = SurfaceLogicalCoords(ctx, info, index, coords, false, &offset);
    const IR::Value& operand_offset{offset};
    const bool is_integer{IsTextureInteger(ctx, info)};
    const Id result_type{is_integer ? ctx.U32[4] : ctx.F32[4]};
    const ImageOperands operands(ctx, false, true, false, lod, operand_offset);

    Id result = Emit(&EmitContext::OpImageSparseSampleExplicitLod,
                     &EmitContext::OpImageSampleExplicitLod, ctx, inst, result_type,
                     Texture(ctx, info, index), coords, operands.Mask(), operands.Span());
    return is_integer ? ctx.OpBitcast(ctx.F32[4], result) : result;
}

Id EmitImageSampleDrefImplicitLod(EmitContext& ctx, IR::Inst* inst, const IR::Value& index,
                                  Id coords, Id dref, Id bias_lc, const IR::Value& offset) {
    const auto info{inst->Flags<IR::TextureInstInfo>()};
    coords = SurfaceLogicalCoords(ctx, info, index, coords, false, &offset);
    const IR::Value& operand_offset{offset};
    if (ctx.stage == Stage::Fragment) {
        const ImageOperands operands(ctx, info.has_bias != 0, false, info.has_lod_clamp != 0,
                                     bias_lc, operand_offset);
        return Emit(&EmitContext::OpImageSparseSampleDrefImplicitLod,
                    &EmitContext::OpImageSampleDrefImplicitLod, ctx, inst, ctx.F32[1],
                    Texture(ctx, info, index), coords, dref, operands.MaskOptional(),
                    operands.Span());
    } else {
        // Implicit lods in compute behave on hardware as if sampling from LOD 0.
        // This check is to ensure all drivers behave this way.
        const Id lod{ctx.Const(0.0f)};
        const ImageOperands operands(ctx, false, true, false, lod, operand_offset);
        return Emit(&EmitContext::OpImageSparseSampleDrefExplicitLod,
                    &EmitContext::OpImageSampleDrefExplicitLod, ctx, inst, ctx.F32[1],
                    Texture(ctx, info, index), coords, dref, operands.Mask(), operands.Span());
    }
}

Id EmitImageSampleDrefExplicitLod(EmitContext& ctx, IR::Inst* inst, const IR::Value& index,
                                  Id coords, Id dref, Id lod, const IR::Value& offset) {
    const auto info{inst->Flags<IR::TextureInstInfo>()};
    coords = SurfaceLogicalCoords(ctx, info, index, coords, false, &offset);
    const IR::Value& operand_offset{offset};
    const ImageOperands operands(ctx, false, true, false, lod, operand_offset);
    return Emit(&EmitContext::OpImageSparseSampleDrefExplicitLod,
                &EmitContext::OpImageSampleDrefExplicitLod, ctx, inst, ctx.F32[1],
                Texture(ctx, info, index), coords, dref, operands.Mask(), operands.Span());
}

Id EmitImageGather(EmitContext& ctx, IR::Inst* inst, const IR::Value& index, Id coords,
                   const IR::Value& offset, const IR::Value& offset2) {
    const auto info{inst->Flags<IR::TextureInstInfo>()};
    // A single offset is seen by the logical clamp; four (offset2) apply after it.
    SurfaceGatherPosition position{};
    coords = SurfaceLogicalCoords(ctx, info, index, coords, false,
                                  offset2.IsEmpty() ? &offset : nullptr,
                                  offset2.IsEmpty() ? &position : nullptr);
    const IR::Value& operand_offset{offset};
    const bool is_integer{IsTextureInteger(ctx, info)};
    const Id result_type{is_integer ? ctx.U32[4] : ctx.F32[4]};
    const ImageOperands operands(ctx, operand_offset, offset2);
    if (ctx.profile.need_gather_subpixel_offset) {
        coords = ImageGatherSubpixelOffset(ctx, info, TextureImage(ctx, info, index), coords);
    }
    Id color{Emit(&EmitContext::OpImageSparseGather, &EmitContext::OpImageGather, ctx, inst,
                        result_type, Texture(ctx, info, index), coords,
                        ctx.Const(info.gather_component), operands.MaskOptional(),
                        operands.Span())};
    if (Sirit::ValidId(position.is_logical)) {
        color = SurfaceGatherEdges(ctx, is_integer, color, position);
    }
    return is_integer ? ctx.OpBitcast(ctx.F32[4], color) : color;
}

Id EmitImageGatherDref(EmitContext& ctx, IR::Inst* inst, const IR::Value& index, Id coords,
                       const IR::Value& offset, const IR::Value& offset2, Id dref) {
    const auto info{inst->Flags<IR::TextureInstInfo>()};
    // A single offset is seen by the logical clamp; four (offset2) apply after it.
    SurfaceGatherPosition position{};
    coords = SurfaceLogicalCoords(ctx, info, index, coords, false,
                                  offset2.IsEmpty() ? &offset : nullptr,
                                  offset2.IsEmpty() ? &position : nullptr);
    const IR::Value& operand_offset{offset};
    const bool is_integer{IsTextureInteger(ctx, info)};
    const Id result_type{is_integer ? ctx.U32[4] : ctx.F32[4]};
    const ImageOperands operands(ctx, operand_offset, offset2);
    if (ctx.profile.need_gather_subpixel_offset) {
        coords = ImageGatherSubpixelOffset(ctx, info, TextureImage(ctx, info, index), coords);
    }
    Id color{Emit(&EmitContext::OpImageSparseDrefGather, &EmitContext::OpImageDrefGather,
                        ctx, inst, result_type, Texture(ctx, info, index), coords, dref,
                        operands.MaskOptional(), operands.Span())};
    if (Sirit::ValidId(position.is_logical)) {
        color = SurfaceGatherEdges(ctx, is_integer, color, position);
    }
    return is_integer ? ctx.OpBitcast(ctx.F32[4], color) : color;
}

Id EmitImageFetch(EmitContext& ctx, IR::Inst* inst, const IR::Value& index, Id coords, Id offset,
                  Id lod, Id ms) {
    const auto info{inst->Flags<IR::TextureInstInfo>()};
    const bool is_integer{IsTextureInteger(ctx, info)};
    const Id result_type{is_integer ? ctx.U32[4] : ctx.F32[4]};
    AddOffsetToCoordinates(ctx, info, coords, offset);
    if (info.type == TextureType::Buffer) {
        lod = Id{};
    }
    if (Sirit::ValidId(ms)) {
        // This image is multisampled, lod must be implicit
        lod = Id{};
    }
    const ImageOperands operands(lod, ms);
    Id color{Emit(&EmitContext::OpImageSparseFetch, &EmitContext::OpImageFetch, ctx, inst,
                  result_type, TextureImage(ctx, info, index), coords, operands.MaskOptional(),
                  operands.Span())};
    if (!Sirit::ValidId(ms)) {
        if (const std::optional<SurfaceLogical> logical{SurfaceLogicalOf(ctx, info, index)}) {
            // Texels past its size read zero, as from the texture's own image (robust access),
            // not the larger image's.
            const u32 components{SurfaceLogicalComponents(info, false)};
            const Id unsigned_coords{
                SurfaceXY(ctx, ctx.U32[2], ctx.OpBitcast(ctx.U32[components], coords), components)};
            const Id inside_xy{ctx.OpULessThan(ctx.TypeVector(ctx.U1, 2), unsigned_coords,
                                               logical->size_u)};
            const Id inside{ctx.OpAll(ctx.U1, inside_xy)};
            const Id keep{ctx.OpLogicalOr(ctx.U1, ctx.OpLogicalNot(ctx.U1, logical->is_logical),
                                          inside)};
            const Id bvec4{ctx.TypeVector(ctx.U1, 4)};
            const Id zero{is_integer ? ctx.ConstantNull(ctx.U32[4]) : ctx.ConstantNull(ctx.F32[4])};
            color = ctx.OpSelect(result_type, ctx.OpCompositeConstruct(bvec4, keep, keep, keep, keep),
                                 color, zero);
        }
    }
    return is_integer ? ctx.OpBitcast(ctx.F32[4], color) : color;
}

Id EmitImageQueryDimensions(EmitContext& ctx, IR::Inst* inst, const IR::Value& index, Id lod,
                            const IR::Value& skip_mips_val) {
    const auto info{inst->Flags<IR::TextureInstInfo>()};
    const Id image{TextureImage(ctx, info, index, TexelAccess::QueryOnly)};
    const Id zero{ctx.u32_zero_value};
    const bool skip_mips{skip_mips_val.U1()};
    const auto mips{[&] { return skip_mips ? zero : ctx.OpImageQueryLevels(ctx.U32[1], image); }};
    const bool is_msaa{IsTextureMsaa(ctx, info)};
    const bool uses_lod{!is_msaa && info.type != TextureType::Buffer};
    const auto query{[&](Id type) {
        return uses_lod ? ctx.OpImageQuerySizeLod(type, image, lod)
                        : ctx.OpImageQuerySize(type, image);
    }};
    if (const std::optional<SurfaceLogical> logical{SurfaceLogicalOf(ctx, info, index)}) {
        // Its own size, not the image's (layers or depth as they are).
        const Id bvec2{ctx.TypeVector(ctx.U1, 2)};
        const Id select{
            ctx.OpCompositeConstruct(bvec2, logical->is_logical, logical->is_logical)};
        if (info.type == TextureType::Color2D) {
            const Id size{ctx.OpSelect(ctx.U32[2], select, logical->size_u, query(ctx.U32[2]))};
            return ctx.OpCompositeConstruct(ctx.U32[4], size, zero, mips());
        }
        const Id full{query(ctx.U32[3])};
        const Id size{ctx.OpSelect(ctx.U32[2], select, logical->size_u,
                                   ctx.OpVectorShuffle(ctx.U32[2], full, full, 0U, 1U))};
        return ctx.OpCompositeConstruct(ctx.U32[4], size, ctx.OpCompositeExtract(ctx.U32[1], full, 2),
                                        mips());
    }
    switch (info.type) {
    case TextureType::Color1D:
        return ctx.OpCompositeConstruct(ctx.U32[4], query(ctx.U32[1]), zero, zero, mips());
    case TextureType::ColorArray1D:
    case TextureType::Color2D:
    case TextureType::ColorCube:
    case TextureType::Color2DRect:
        return ctx.OpCompositeConstruct(ctx.U32[4], query(ctx.U32[2]), zero, mips());
    case TextureType::ColorArray2D:
    case TextureType::Color3D:
    case TextureType::ColorArrayCube:
        return ctx.OpCompositeConstruct(ctx.U32[4], query(ctx.U32[3]), mips());
    case TextureType::Buffer:
        return ctx.OpCompositeConstruct(ctx.U32[4], query(ctx.U32[1]), zero, zero, mips());
    }
    throw LogicError("Unspecified image type {}", info.type.Value());
}

Id EmitImageQueryLod(EmitContext& ctx, IR::Inst* inst, const IR::Value& index, Id coords) {
    const auto info{inst->Flags<IR::TextureInstInfo>()};
    coords = SurfaceLogicalCoords(ctx, info, index, coords, true);
    const Id zero{ctx.f32_zero_value};
    const Id sampler{Texture(ctx, info, index, TexelAccess::QueryOnly)};
    return ctx.OpCompositeConstruct(ctx.F32[4], ctx.OpImageQueryLod(ctx.F32[2], sampler, coords),
                                    zero, zero);
}

Id EmitImageGradient(EmitContext& ctx, IR::Inst* inst, const IR::Value& index, Id coords,
                     Id derivatives, const IR::Value& offset, Id lod_clamp) {
    const auto info{inst->Flags<IR::TextureInstInfo>()};
    const bool two_derivatives{info.num_derivatives == 2};
    coords = SurfaceLogicalCoords(ctx, info, index, coords, false,
                                  two_derivatives ? &offset : nullptr);
    if (two_derivatives) {
        if (const std::optional<SurfaceLogical> logical{SurfaceLogicalOf(ctx, info, index)}) {
            // Derivatives of normalized coordinates scale with them (logical / physical size),
            // keeping their footprint in texels: (du/dx, du/dy, dv/dx, dv/dy).
            const Id image{TextureImage(ctx, info, index, TexelAccess::QueryOnly)};
            const u32 query_components{info.type == TextureType::Color2D ? 2u : 3u};
            const Id full_size{
                ctx.OpImageQuerySizeLod(ctx.U32[query_components], image, ctx.u32_zero_value)};
            const Id physical{ctx.OpConvertUToF(
                ctx.F32[2], SurfaceXY(ctx, ctx.U32[2], full_size, query_components))};
            const Id scale{ctx.OpFDiv(ctx.F32[2], logical->size_f, physical)};
            const Id sx{ctx.OpCompositeExtract(ctx.F32[1], scale, 0)};
            const Id sy{ctx.OpCompositeExtract(ctx.F32[1], scale, 1)};
            const Id one{ctx.Const(1.0f)};
            const Id factor{ctx.OpCompositeConstruct(ctx.F32[4], sx, sx, sy, sy)};
            const Id unit{ctx.ConstantComposite(ctx.F32[4], one, one, one, one)};
            const Id bvec4{ctx.TypeVector(ctx.U1, 4)};
            const Id select{ctx.OpCompositeConstruct(bvec4, logical->is_logical,
                                                     logical->is_logical, logical->is_logical,
                                                     logical->is_logical)};
            derivatives = ctx.OpFMul(ctx.F32[4], derivatives,
                                     ctx.OpSelect(ctx.F32[4], select, factor, unit));
        }
    }
    const IR::Value& operand_offset{offset};
    const bool is_integer{IsTextureInteger(ctx, info)};
    const Id result_type{is_integer ? ctx.U32[4] : ctx.F32[4]};
    const auto operands = info.num_derivatives == 3
                              ? ImageOperands(ctx, info.has_lod_clamp != 0, derivatives,
                                              ctx.Def(offset), {}, lod_clamp)
                              : ImageOperands(ctx, info.has_lod_clamp != 0, derivatives,
                                              info.num_derivatives, operand_offset, lod_clamp);
    const Id color{Emit(&EmitContext::OpImageSparseSampleExplicitLod,
                        &EmitContext::OpImageSampleExplicitLod, ctx, inst, result_type,
                        Texture(ctx, info, index), coords, operands.Mask(), operands.Span())};
    return is_integer ? ctx.OpBitcast(ctx.F32[4], color) : color;
}

/// Integer coordinates of a storage image bound as part of a larger image (surface model): those
/// past its logical size are made out of bounds of the image, so reads, writes and atomics get
/// the device's out-of-bounds behavior there, as for an image of its own size.
Id SurfaceLogicalImageCoords(EmitContext& ctx, IR::Inst* inst, Id coords) {
    const auto info{inst->Flags<IR::TextureInstInfo>()};
    if (!ctx.uses_surface_logical || !IsSurfaceLogicalType(info.type)) {
        return coords;
    }
    if (ctx.images.at(info.descriptor_index).count != 1) {
        return coords;
    }
    const u32 global{info.descriptor_index + ctx.image_rescaling_index};
    const u32 word{NUM_TEXTURE_SCALING_WORDS + global / 32};
    const u32 bit{global % 32};
    const Id push_u32{ctx.TypePointer(spv::StorageClass::PushConstant, ctx.U32[1])};
    const auto load_word{[&](u32 member, Id element) {
        return ctx.OpLoad(ctx.U32[1], ctx.OpAccessChain(push_u32, ctx.rescaling_push_constants,
                                                        ctx.Const(member), element));
    }};
    const Id bits{load_word(ctx.surface_logical_bits_member_index, ctx.Const(word))};
    const Id is_logical{ctx.OpINotEqual(
        ctx.U1, ctx.OpBitwiseAnd(ctx.U32[1], bits, ctx.Const(1u << bit)), ctx.u32_zero_value)};
    // Its size is the one after those of the logical textures and images before it.
    Id slot{ctx.OpBitCount(ctx.U32[1],
                           ctx.OpBitwiseAnd(ctx.U32[1], bits, ctx.Const((1u << bit) - 1u)))};
    for (u32 i = 0; i < word; ++i) {
        slot = ctx.OpIAdd(ctx.U32[1], slot,
                          ctx.OpBitCount(ctx.U32[1], load_word(ctx.surface_logical_bits_member_index,
                                                               ctx.Const(i))));
    }
    slot = ctx.OpUMin(ctx.U32[1], slot, ctx.Const(MAX_SURFACE_LOGICAL_TEXTURES - 1));
    const Id extent{load_word(ctx.surface_logical_extents_member_index, slot)};
    const Id size{ctx.OpCompositeConstruct(
        ctx.U32[2], ctx.OpBitwiseAnd(ctx.U32[1], extent, ctx.Const(0xffffu)),
        ctx.OpShiftRightLogical(ctx.U32[1], extent, ctx.Const(16u)))};
    // x and y checked; the layer or z kept (all made out of bounds when x or y is).
    const u32 components{info.type == TextureType::Color2D ? 2u : 3u};
    const Id bvec2{ctx.TypeVector(ctx.U1, 2)};
    const Id unsigned_coords{ctx.OpBitcast(ctx.U32[components], coords)};
    const Id inside{ctx.OpAll(
        ctx.U1, ctx.OpULessThan(bvec2, SurfaceXY(ctx, ctx.U32[2], unsigned_coords, components),
                                size))};
    const Id outside{ctx.OpLogicalAnd(ctx.U1, is_logical, ctx.OpLogicalNot(ctx.U1, inside))};
    const Id out_of_bounds{components == 2
                               ? ctx.Const(0xffffffffu, 0xffffffffu)
                               : ctx.Const(0xffffffffu, 0xffffffffu, 0xffffffffu)};
    const Id bvec{ctx.TypeVector(ctx.U1, components)};
    const Id select{components == 2 ? ctx.OpCompositeConstruct(bvec, outside, outside)
                                    : ctx.OpCompositeConstruct(bvec, outside, outside, outside)};
    return ctx.OpSelect(ctx.U32[components], select, out_of_bounds, unsigned_coords);
}

Id EmitImageRead(EmitContext& ctx, IR::Inst* inst, const IR::Value& index, Id coords) {
    const auto info{inst->Flags<IR::TextureInstInfo>()};
    if (info.image_format == ImageFormat::Typeless && !ctx.profile.support_typeless_image_loads) {
        LOG_WARNING(Shader_SPIRV, "Typeless image read not supported by host");
        return ctx.ConstantNull(ctx.U32[4]);
    }
    coords = SurfaceLogicalImageCoords(ctx, inst, coords);
    const auto [image, is_integer] = Image(ctx, index, info);
    const Id result_type{is_integer ? ctx.U32[4] : ctx.F32[4]};
    Id color{Emit(&EmitContext::OpImageSparseRead, &EmitContext::OpImageRead, ctx, inst,
                  result_type, image, coords, std::nullopt, std::span<const Id>{})};
    if (!is_integer) {
        color = ctx.OpBitcast(ctx.U32[4], color);
    }
    return color;
}

void EmitImageWrite(EmitContext& ctx, IR::Inst* inst, const IR::Value& index, Id coords, Id color) {
    const auto info{inst->Flags<IR::TextureInstInfo>()};
    coords = SurfaceLogicalImageCoords(ctx, inst, coords);
    const auto [image, is_integer] = Image(ctx, index, info);
    if (!is_integer) {
        color = ctx.OpBitcast(ctx.F32[4], color);
    }
    ctx.OpImageWrite(image, coords, color);
}

Id EmitIsTextureScaled(EmitContext& ctx, const IR::Value& index) {
    if (ctx.profile.unified_descriptor_binding) {
        const Id member_index{ctx.Const(ctx.rescaling_textures_member_index)};
        return IsScaled(ctx, index, member_index, ctx.texture_rescaling_index);
    } else {
        const Id composite{ctx.OpLoad(ctx.F32[4], ctx.rescaling_uniform_constant)};
        const Id mask_f32{ctx.OpCompositeExtract(ctx.F32[1], composite, 0u)};
        const Id mask{ctx.OpBitcast(ctx.U32[1], mask_f32)};
        return BitTest(ctx, mask, ctx.Def(index));
    }
}

Id EmitIsTextureElementScaled(EmitContext& ctx, const IR::Value& index,
                               const IR::Value& element) {
    const TextureDefinition& def{ctx.textures.at(index.U32())};
    if (!def.gpu_table) {
        return EmitIsTextureScaled(ctx, index);
    }
    const Id entry{LoadTableElement(ctx, def, TableArrayIndex(ctx, element), false).entry};
    return ctx.OpINotEqual(
        ctx.U1, ctx.OpBitwiseAnd(ctx.U32[1], entry, ctx.Const(TEXTURE_TABLE_ENTRY_RESCALED)),
        ctx.u32_zero_value);
}

Id EmitIsImageScaled(EmitContext& ctx, const IR::Value& index) {
    if (ctx.profile.unified_descriptor_binding) {
        const Id member_index{ctx.Const(ctx.rescaling_images_member_index)};
        return IsScaled(ctx, index, member_index, ctx.image_rescaling_index);
    } else {
        const Id composite{ctx.OpLoad(ctx.F32[4], ctx.rescaling_uniform_constant)};
        const Id mask_f32{ctx.OpCompositeExtract(ctx.F32[1], composite, 1u)};
        const Id mask{ctx.OpBitcast(ctx.U32[1], mask_f32)};
        return BitTest(ctx, mask, ctx.Def(index));
    }
}

} // namespace Shader::Backend::SPIRV
