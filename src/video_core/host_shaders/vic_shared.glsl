// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
layout(local_size_x = 8, local_size_y = 8) in;
#ifdef VIC_TEXTURE_INPUT
layout(binding = 0) uniform usampler2D source_y;
layout(binding = 3) uniform usampler2D source_uv;
layout(binding = 4) uniform usampler2D source_v;
#else
layout(binding = 0, std430) readonly buffer Planes { uint words[]; };
#endif
layout(binding = 1) writeonly uniform image2DArray destination;
layout(binding = 2, std430) buffer Surface { uvec2 pixels[]; } surface;
layout(binding = 5, std430) buffer RawSlot { uvec2 pixels[]; } raw_slot;
layout(push_constant) uniform Params {
    uint width, height, y_stride, uv_stride;
    uint u_offset, v_offset, planar, alpha;
    ivec4 matrix0, matrix1, matrix2;
    uint shift, clamp_low, clamp_high, flags;
    uint src_x, src_y, dst_x, dst_y;
    uint work_width, work_height, input_width, input_height;
} p;
#ifndef VIC_TEXTURE_INPUT
uint byte_at(uint offset) {
    return (words[offset >> 2] >> ((offset & 3) * 8)) & 255u;
}
#endif
int channel(ivec4 row, ivec3 input_pixel) {
    int value = input_pixel.x * row.x + input_pixel.y * row.y + input_pixel.z * row.z;
    return ((value >> int(p.shift)) + row.w) >> 8;
}
void main() {
    uvec2 pos = gl_GlobalInvocationID.xy;
    if ((p.flags & 8) != 0) {
        if (pos.x >= p.work_width || pos.y >= p.work_height) return;
        uvec2 source = pos;
        if ((p.flags & 32) != 0)
            source = uvec2(pos.x * 2, min(pos.y * 2 + ((p.flags & 64) != 0 ? 1u : 0u), p.input_height - 1));
        uvec2 raw = surface.pixels[source.y * p.width + source.x];
        uvec4 pixel = (uvec4(raw.x, raw.x >> 16, raw.y, raw.y >> 16) & 65535u) >> 2;
        pixel &= 255u;
        if ((p.flags & 16) != 0) pixel = uvec4(pixel.r, 0, 0, 255);
        else if ((p.flags & 32) != 0) pixel = uvec4(pixel.g, pixel.b, 0, 255);
        else if (((p.flags >> 1) ^ (p.flags >> 2)) % 2 != 0) pixel.rb = pixel.br;
        imageStore(destination, ivec3(pos, 0), vec4(pixel) / 255.0);
        return;
    }
    if (pos.x >= p.work_width || pos.y >= p.work_height) return;
    if ((p.flags & 512) != 0) {
        surface.pixels[pos.y * p.width + pos.x] = uvec2(0);
        return;
    }
    uvec2 source = (p.flags & 128) != 0 ? pos : pos + uvec2(p.src_x, p.src_y);
    if ((p.flags & 128) != 0 && (p.planar & 2) != 0)
        source.y = pos.y * 2;
    uvec2 input_pos = source;
    if ((p.flags & 256) == 0 && (p.planar & 2) != 0) input_pos.y = (source.y & ~1u) | ((p.planar >> 2) & 1);
    uvec4 raw;
    if ((p.flags & 256) != 0 || ((p.flags & 128) != 0 && source.x >= p.y_stride)) {
        uvec2 stored = raw_slot.pixels[ input_pos.y * p.input_width + source.x];
        raw = uvec4(stored.x, stored.x >> 16, stored.y, stored.y >> 16) & 65535u;
    } else {
        source = input_pos;
#ifdef VIC_TEXTURE_INPUT
        uvec2 uv = texelFetch(source_uv, ivec2(source / 2), 0).rg;
        if ((p.planar & 1) != 0) uv.y = texelFetch(source_v, ivec2(source / 2), 0).r;
        ivec3 input_pixel = ivec3(texelFetch(source_y, ivec2(source), 0).r, uv) << 2;
#else
        uint chroma = (source.y / 2) * p.uv_stride;
        uint u = (p.planar & 1) != 0 ? byte_at(p.u_offset + chroma + source.x / 2)
        : byte_at(p.u_offset + chroma + (source.x & ~1u));
        uint v = (p.planar & 1) != 0 ? byte_at(p.v_offset + chroma + source.x / 2)
        : byte_at(p.u_offset + chroma + (source.x & ~1u) + 1);
        ivec3 input_pixel = ivec3(byte_at(source.y * p.y_stride + source.x), u, v) << 2;
#endif
        raw = uvec4(input_pixel, p.alpha);
    }
    if ((p.flags & 128) != 0) {
        if ((p.planar & 2) != 0) {
            uint base = pos.y * 2 * p.input_width + pos.x;
            raw_slot.pixels[base] = uvec2(raw.r | (raw.g << 16), raw.b | (raw.a << 16));
            raw_slot.pixels[base + p.input_width] = raw_slot.pixels[base];
        } else {
            raw_slot.pixels[ pos.y * p.input_width + pos.x] =
                uvec2(raw.r | (raw.g << 16), raw.b | (raw.a << 16));
        }
        return;
    }
    ivec4 pixel = ivec4(raw);
    ivec3 input_pixel = pixel.rgb;
    if ((p.flags & 1) != 0) {
        pixel.rgb = ivec3(channel(p.matrix0, input_pixel), channel(p.matrix1, input_pixel),
                          channel(p.matrix2, input_pixel));
        pixel = clamp(pixel, ivec4(p.clamp_low), ivec4(p.clamp_high));
    }
    raw = uvec4(pixel) & 65535u;
    uvec2 dest = pos + uvec2(p.dst_x, p.dst_y);
    surface.pixels[dest.y * p.width + dest.x] = uvec2(raw.r | (raw.g << 16), raw.b | (raw.a << 16));
}
