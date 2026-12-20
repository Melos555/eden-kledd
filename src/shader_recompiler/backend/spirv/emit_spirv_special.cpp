// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/backend/spirv/emit_spirv_instructions.h"
#include "shader_recompiler/backend/spirv/spirv_emit_context.h"

namespace Shader::Backend::SPIRV {
namespace {
void ConvertDepthMode(EmitContext& ctx) {
    const Id type{ctx.F32[1]};
    const Id position{ctx.OpLoad(ctx.F32[4], ctx.output_position)};
    const Id z{ctx.OpCompositeExtract(type, position, 2u)};
    const Id w{ctx.OpCompositeExtract(type, position, 3u)};
    const Id screen_depth{ctx.OpFMul(type, ctx.OpFAdd(type, z, w), ctx.Constant(type, 0.5f))};
    const Id vector{ctx.OpCompositeInsert(ctx.F32[4], screen_depth, position, 2u)};
    ctx.OpStore(ctx.output_position, vector);
}

void KleddFlipY(EmitContext& ctx) {
    const Id type{ctx.F32[1]};
    const Id position{ctx.OpLoad(ctx.F32[4], ctx.output_position)};
    const Id y{ctx.OpCompositeExtract(type, position, 1u)};
    const Id vector{ctx.OpCompositeInsert(ctx.F32[4], ctx.OpFNegate(type, y), position, 1u)};
    ctx.OpStore(ctx.output_position, vector);
}

void SetFixedPipelinePointSize(EmitContext& ctx) {
    if (ctx.runtime_info.fixed_state_point_size) {
        const float point_size{*ctx.runtime_info.fixed_state_point_size};
        ctx.OpStore(ctx.output_point_size, ctx.Const(point_size));
    }
}

Id DefaultVarying(EmitContext& ctx, u32 num_components, u32 element, Id zero, Id one,
                  Id default_vector) {
    switch (num_components) {
    case 1:
        return element == 3 ? one : zero;
    case 2:
        return ctx.ConstantComposite(ctx.F32[2], zero, element + 1 == 3 ? one : zero);
    case 3:
        return ctx.ConstantComposite(ctx.F32[3], zero, zero, element + 2 == 3 ? one : zero);
    case 4:
        return default_vector;
    }
    throw InvalidArgument("Bad element");
}

Id ComparisonFunction(EmitContext& ctx, CompareFunction comparison, Id operand_1, Id operand_2) {
    switch (comparison) {
    case CompareFunction::Never:
        return ctx.false_value;
    case CompareFunction::Less:
        return ctx.OpFOrdLessThan(ctx.U1, operand_1, operand_2);
    case CompareFunction::Equal:
        return ctx.OpFOrdEqual(ctx.U1, operand_1, operand_2);
    case CompareFunction::LessThanEqual:
        return ctx.OpFOrdLessThanEqual(ctx.U1, operand_1, operand_2);
    case CompareFunction::Greater:
        return ctx.OpFOrdGreaterThan(ctx.U1, operand_1, operand_2);
    case CompareFunction::NotEqual:
        return ctx.OpFOrdNotEqual(ctx.U1, operand_1, operand_2);
    case CompareFunction::GreaterThanEqual:
        return ctx.OpFOrdGreaterThanEqual(ctx.U1, operand_1, operand_2);
    case CompareFunction::Always:
        return ctx.true_value;
    }
    throw InvalidArgument("Comparison function {}", comparison);
}

void AlphaTest(EmitContext& ctx) {
    if (!ctx.runtime_info.alpha_test_func) {
        return;
    }
    const auto comparison{*ctx.runtime_info.alpha_test_func};
    if (comparison == CompareFunction::Always) {
        return;
    }
    if (!Sirit::ValidId(ctx.frag_color[0])) {
        return;
    }

    const Id type{ctx.F32[1]};
    const Id rt0_color{ctx.OpLoad(ctx.F32[4], ctx.frag_color[0])};
    const Id alpha{ctx.OpCompositeExtract(type, rt0_color, 3u)};

    const Id true_label{ctx.OpLabel()};
    const Id discard_label{ctx.OpLabel()};
    const Id alpha_reference{ctx.Const(ctx.runtime_info.alpha_test_reference)};
    const Id condition{ComparisonFunction(ctx, comparison, alpha, alpha_reference)};

    ctx.OpSelectionMerge(true_label, spv::SelectionControlMask::MaskNone);
    ctx.OpBranchConditional(condition, true_label, discard_label);
    ctx.AddLabel(discard_label);
    ctx.OpKill();
    ctx.AddLabel(true_label);
}
} // Anonymous namespace

void EmitPrologue(EmitContext& ctx) {
    if (ctx.stage == Stage::Fragment && ctx.runtime_info.dual_source_blend) {
        // Initialize dual-source blending outputs - prevents MoltenVK crash.
        const Id zero{ctx.Const(0.0f)};
        const Id one{ctx.Const(1.0f)};
        const Id default_color{ctx.ConstantComposite(ctx.F32[4], zero, zero, zero, one)};
        for (u32 i = 0; i < 2; ++i) {
            if (Sirit::ValidId(ctx.frag_color[i])) {
                ctx.OpStore(ctx.frag_color[i], default_color);
            }
        }
    }
    if (ctx.stage == Stage::VertexB) {
        const Id zero{ctx.Const(0.0f)};
        const Id one{ctx.Const(1.0f)};
        const Id default_vector{ctx.ConstantComposite(ctx.F32[4], zero, zero, zero, one)};
        ctx.OpStore(ctx.output_position, default_vector);
        for (const auto& info : ctx.output_generics) {
            if (info[0].num_components == 0) {
                continue;
            }
            u32 element{0};
            while (element < 4) {
                const auto& element_info{info[element]};
                const u32 num{element_info.num_components};
                const Id value{DefaultVarying(ctx, num, element, zero, one, default_vector)};
                ctx.OpStore(element_info.id, value);
                element += num;
            }
        }

        if (Sirit::ValidId(ctx.clip_distances)) {
            for (u32 i = 0; i < ctx.profile.max_user_clip_distances; ++i) {
                if (!clip_distance_written.test(i)) {
                    const Id idx = ctx.Const(i);
                    const Id element = ctx.OpAccessChain(ctx.output_f32, ctx.clip_distances, idx);
                    ctx.OpStore(element, ctx.Const(0.0f));
                }
            }
        }
    }
    if (ctx.stage == Stage::VertexB || ctx.stage == Stage::Geometry) {
        SetFixedPipelinePointSize(ctx);
    }
}

// [Kledd] Corner probe. Fragment: paint the first float varying as (x, y, 0, 1).
// Vertex (probe 2): replace the first varying with a color per corner: VertexIndex & 3 ->
// 0 black, 1 red, 2 green, 3 yellow (the same colors a correct 0..1 uv gives).
static void KleddCornerProbe(EmitContext& ctx) {
    if (ctx.stage == Stage::Fragment) {
        if (!Sirit::ValidId(ctx.frag_color[0]) ||
            ctx.runtime_info.color_output_types[0] != AttributeType::Float) {
            return;
        }
        for (size_t index = 0; index < IR::NUM_GENERICS; ++index) {
            const InputGenericInfo& info{ctx.input_generics[index]};
            if (!Sirit::ValidId(info.id) || info.load_op != InputGenericLoadOp::None) {
                continue;
            }
            const Id value{ctx.OpLoad(ctx.F32[4], info.id)};
            const Id x{ctx.OpCompositeExtract(ctx.F32[1], value, 0u)};
            const Id y{ctx.OpCompositeExtract(ctx.F32[1], value, 1u)};
            ctx.OpStore(ctx.frag_color[0],
                        ctx.OpCompositeConstruct(ctx.F32[4], x, y, ctx.f32_zero_value,
                                                 ctx.Const(1.0f)));
            return;
        }
        return;
    }
    if (ctx.stage != Stage::VertexB || ctx.runtime_info.kledd_probe != 2 ||
        !Sirit::ValidId(ctx.vertex_index)) {
        return;
    }
    for (size_t index = 0; index < IR::NUM_GENERICS; ++index) {
        const GenericElementInfo& info{ctx.output_generics[index][0]};
        if (!Sirit::ValidId(info.id) || info.first_element != 0) {
            continue;
        }
        const Id corner{ctx.OpBitwiseAnd(ctx.U32[1], ctx.OpLoad(ctx.U32[1], ctx.vertex_index),
                                         ctx.Const(3u))};
        const Id one{ctx.Const(1.0f)};
        const Id is_right{ctx.OpINotEqual(ctx.U1, ctx.OpBitwiseAnd(ctx.U32[1], corner,
                                                                   ctx.Const(1u)),
                                          ctx.u32_zero_value)};
        const Id is_bottom{ctx.OpUGreaterThanEqual(ctx.U1, corner, ctx.Const(2u))};
        const Id r{ctx.OpSelect(ctx.F32[1], is_right, one, ctx.f32_zero_value)};
        const Id g{ctx.OpSelect(ctx.F32[1], is_bottom, one, ctx.f32_zero_value)};
        Id value{};
        switch (info.num_components) {
        case 1:
            value = r;
            break;
        case 2:
            value = ctx.OpCompositeConstruct(ctx.F32[2], r, g);
            break;
        case 3:
            value = ctx.OpCompositeConstruct(ctx.F32[3], r, g, ctx.f32_zero_value);
            break;
        default:
            value = ctx.OpCompositeConstruct(ctx.F32[4], r, g, ctx.f32_zero_value, one);
            break;
        }
        ctx.OpStore(info.id, value);
        return;
    }
}

void EmitEpilogue(EmitContext& ctx) {
    if (ctx.stage == Stage::VertexB && ctx.runtime_info.convert_depth_mode &&
        !ctx.profile.support_native_ndc) {
        ConvertDepthMode(ctx);
    }
    if (ctx.runtime_info.kledd_flip_y &&
        (ctx.stage == Stage::VertexB || ctx.stage == Stage::TessellationEval)) {
        KleddFlipY(ctx);
    }
    // [Kledd] Whole-vector output test: store each private copy to its real output once.
    for (const auto& shadow : ctx.kledd_shadows) {
        const Id value{ctx.OpLoad(shadow.type, shadow.shadow)};
        if (shadow.real_is_block) {
            const Id pointer{ctx.TypePointer(spv::StorageClass::Output, shadow.type)};
            ctx.OpStore(ctx.OpAccessChain(pointer, shadow.real, ctx.u32_zero_value), value);
        } else {
            ctx.OpStore(shadow.real, value);
        }
    }
    if (ctx.stage == Stage::Fragment) {
        AlphaTest(ctx);
    }
    if (ctx.runtime_info.kledd_probe != 0) {
        KleddCornerProbe(ctx);
    }
}

void EmitEmitVertex(EmitContext& ctx, const IR::Value& stream) {
    if (ctx.runtime_info.convert_depth_mode && !ctx.profile.support_native_ndc) {
        ConvertDepthMode(ctx);
    }
    if (ctx.runtime_info.kledd_flip_y) {
        KleddFlipY(ctx);
    }
    if (!ctx.profile.support_geometry_streams) {
        throw NotImplementedException("Geometry streams");
    } else if (stream.IsImmediate()) {
        ctx.OpEmitStreamVertex(ctx.Def(stream));
    } else {
        LOG_WARNING(Shader_SPIRV, "Stream is not immediate");
        ctx.OpEmitStreamVertex(ctx.u32_zero_value);
    }
    // Restore fixed pipeline point size after emitting the vertex
    SetFixedPipelinePointSize(ctx);
}

void EmitEndPrimitive(EmitContext& ctx, const IR::Value& stream) {
    if (!ctx.profile.support_geometry_streams) {
        throw NotImplementedException("Geometry streams");
    } else if (stream.IsImmediate()) {
        ctx.OpEndStreamPrimitive(ctx.Def(stream));
    } else {
        LOG_WARNING(Shader_SPIRV, "Stream is not immediate");
        ctx.OpEndStreamPrimitive(ctx.u32_zero_value);
    }
}

} // namespace Shader::Backend::SPIRV
