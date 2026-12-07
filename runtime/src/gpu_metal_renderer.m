/* gpu_metal_renderer.m — Metal GPU-surface backend (gpu_metal_renderer.h).
 *
 * VRAM MODEL (as gpu_gl_renderer.c's v2 model)
 *   s_hr   RGBA8Unorm texture, 1024*S x 512*S: the authoritative image.
 *          Each 5-bit channel c is stored as c << 3 (OpenGL's "accurate
 *          blending" basis), alpha 1.0 when bit 15 (the mask bit) is set.
 *   s_raw  1024 x 512 16-bit words (shared buffer): native VRAM as the GPU
 *          last wrote it, for texture sampling and CPU readback.
 *   gpu.c's array is the CPU mirror. CPU transfers write it at once
 *          (through the software renderer at 1x) and queue the same pixels
 *          to the GPU; GPU fills and copies mark it stale, and every guest
 *          readback first waits for the GPU and copies s_raw's stale rows.
 *
 * Commands encode into one open compute encoder (serial dispatch, so each
 * dispatch sees the previous one's writes) and are submitted at readbacks.
 * Fills and copies follow gpu_sw_renderer.c exactly: coordinates wrap at
 * 1024x512; fills ignore the mask; copies snapshot each source row before
 * writing it, skip masked destinations when checking, and set bit 15 when
 * setting. A copy whose source and destination overlap runs row by row, so
 * a row written earlier is read later just as the software loop reads it. */

#import <Metal/Metal.h>

#include "psx_metal_timing.h"
#include "gpu_metal_renderer.h"
#include "gpu.h"
#include "gpu_hd_textures.h"
#include "gpu_sw_renderer.h"
#include "crash_trace.h"
#include "gpu_vram_dirty.h"

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#import <CoreVideo/CoreVideo.h>
#include <string.h>

enum { VRAM_W = 1024, VRAM_H = 512, MAX_SCALE = 16, STAGING_BYTES = 8u << 20 };

typedef struct {
    int32_t x, y, w, h;       /* destination rect (native), x/y already wrapped */
    int32_t sx, sy;           /* copy source (native) */
    uint32_t color, scale;
    uint32_t flags;           /* 1 = check mask, 2 = set mask */
    uint32_t offset;          /* staging offset in 16-bit words */
    int32_t row0, rows;       /* copy rows handled by this dispatch */
} MetalOp;

static NSString *const k_source =
    @"#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct Op { int x, y, w, h, sx, sy; uint color, scale, flags, offset; int row0, rows; };\n"
    /* 5-bit channels in the c << 3 basis; alpha is the mask bit. */
    "static float4 rgba(uint c) {\n"
    "    return float4(float((c & 31u) << 3), float(((c >> 5) & 31u) << 3),\n"
    "                  float(((c >> 10) & 31u) << 3), (c & 0x8000u) ? 255.0 : 0.0) / 255.0;\n"
    "}\n"
    "static uint2 hr_at(constant Op &o, uint2 g, int ox, int oy) {\n"
    "    uint S = o.scale;\n"
    "    uint nx = uint(ox + int(g.x / S)) & 1023u, ny = uint(oy + int(g.y / S)) & 511u;\n"
    "    return uint2(nx * S + g.x % S, ny * S + g.y % S);\n"
    "}\n"
    "kernel void fill(texture2d<float, access::write> hr [[texture(0)]],\n"
    "                 device ushort *raw [[buffer(0)]], constant Op &o [[buffer(1)]],\n"
    "                 uint2 g [[thread_position_in_grid]]) {\n"
    "    uint S = o.scale;\n"
    "    if (g.x >= uint(o.w) * S || g.y >= uint(o.h) * S) return;\n"
    "    hr.write(rgba(o.color), hr_at(o, g, o.x, o.y));\n"
    "    if (g.x % S == 0u && g.y % S == 0u) {\n"
    "        uint nx = uint(o.x + int(g.x / S)) & 1023u, ny = uint(o.y + int(g.y / S)) & 511u;\n"
    "        raw[ny * 1024u + nx] = ushort(o.color);\n"
    "    }\n"
    "}\n"
    "kernel void upload(texture2d<float, access::write> hr [[texture(0)]],\n"
    "                   device ushort *raw [[buffer(0)]], constant Op &o [[buffer(1)]],\n"
    "                   device const ushort *src [[buffer(2)]],\n"
    "                   uint2 g [[thread_position_in_grid]]) {\n"
    "    uint S = o.scale;\n"
    "    if (g.x >= uint(o.w) * S || g.y >= uint(o.h) * S) return;\n"
    "    uint c = src[o.offset + (g.y / S) * uint(o.w) + g.x / S];\n"
    "    hr.write(rgba(c), hr_at(o, g, o.x, o.y));\n"
    "    if (g.x % S == 0u && g.y % S == 0u) {\n"
    "        uint nx = uint(o.x + int(g.x / S)) & 1023u, ny = uint(o.y + int(g.y / S)) & 511u;\n"
    "        raw[ny * 1024u + nx] = ushort(c);\n"
    "    }\n"
    "}\n"
    /* Copy, phase 1: snapshot source rows row0..row0+rows-1. */
    "kernel void copy_gather(texture2d<float, access::read> hr [[texture(0)]],\n"
    "                        texture2d<float, access::write> scratch [[texture(1)]],\n"
    "                        device const ushort *raw [[buffer(0)]], constant Op &o [[buffer(1)]],\n"
    "                        device ushort *raw_scratch [[buffer(2)]],\n"
    "                        uint2 g [[thread_position_in_grid]]) {\n"
    "    uint S = o.scale;\n"
    "    if (g.x >= uint(o.w) * S || g.y >= uint(o.rows) * S) return;\n"
    "    scratch.write(hr.read(hr_at(o, g, o.sx, o.sy + o.row0)), g);\n"
    "    if (g.x % S == 0u && g.y % S == 0u) {\n"
    "        uint nx = uint(o.sx + int(g.x / S)) & 1023u;\n"
    "        uint ny = uint(o.sy + o.row0 + int(g.y / S)) & 511u;\n"
    "        raw_scratch[(g.y / S) * 1024u + g.x / S] = raw[ny * 1024u + nx];\n"
    "    }\n"
    "}\n"
    /* Copy, phase 2: write the snapshot with the mask rules. */
    "kernel void copy_scatter(texture2d<float, access::read_write> hr [[texture(0)]],\n"
    "                         texture2d<float, access::read> scratch [[texture(1)]],\n"
    "                         device ushort *raw [[buffer(0)]], constant Op &o [[buffer(1)]],\n"
    "                         device const ushort *raw_scratch [[buffer(2)]],\n"
    "                         uint2 g [[thread_position_in_grid]]) {\n"
    "    uint S = o.scale;\n"
    "    if (g.x >= uint(o.w) * S || g.y >= uint(o.rows) * S) return;\n"
    "    uint2 d = hr_at(o, g, o.x, o.y + o.row0);\n"
    "    if (!((o.flags & 1u) && hr.read(d).a > 0.5)) {\n"
    "        float4 c = scratch.read(g);\n"
    "        if (o.flags & 2u) c.a = 1.0;\n"
    "        hr.write(c, d);\n"
    "    }\n"
    "    if (g.x % S == 0u && g.y % S == 0u) {\n"
    "        uint nx = uint(o.x + int(g.x / S)) & 1023u;\n"
    "        uint ny = uint(o.y + o.row0 + int(g.y / S)) & 511u;\n"
    "        uint back = raw[ny * 1024u + nx];\n"
    "        if (!((o.flags & 1u) && (back & 0x8000u))) {\n"
    "            uint p = raw_scratch[(g.y / S) * 1024u + g.x / S];\n"
    "            raw[ny * 1024u + nx] = ushort((o.flags & 2u) ? (p | 0x8000u) : p);\n"
    "        }\n"
    "    }\n"
    "}\n"
    /* Display decode at internal resolution, as sw_render_display_hires.
     * Coordinates wrap at the source: VRAM or a native-wide surface. */
    "kernel void export_hires(texture2d<float, access::read> hr [[texture(0)]],\n"
    "                         device uint *out [[buffer(0)]], constant Op &o [[buffer(1)]],\n"
    "                         uint2 g [[thread_position_in_grid]]) {\n"
    "    uint S = o.scale;\n"
    "    if (g.x >= uint(o.w) * S || g.y >= uint(o.h) * S) return;\n"
    "    uint2 p = uint2((uint(o.x) * S + g.x) % hr.get_width(), (uint(o.y) * S + g.y) % hr.get_height());\n"
    "    float4 c = hr.read(p);\n"
    "    if (o.flags & 2u) {\n"
    "        uint3 rgb = uint3(rint(c.rgb * 255.0));\n"
    "        out[g.y * uint(o.w) * S + g.x] = 0xFF000000u | (rgb.r << 16) | (rgb.g << 8) | rgb.b;\n"
    "        return;\n"
    "    }\n"    "    uint r = uint(rint(c.r * 255.0)) >> 3, gg = uint(rint(c.g * 255.0)) >> 3;\n"
    "    uint b = uint(rint(c.b * 255.0)) >> 3;\n"
    "    r = (r << 3) | (r >> 2); gg = (gg << 3) | (gg >> 2); b = (b << 3) | (b >> 2);\n"
    "    out[g.y * uint(o.w) * S + g.x] = 0xFF000000u | (r << 16) | (gg << 8) | b;\n"
    "}\n"
    /* The same display decode into the window's present texture: no CPU
     * copy. flags 1: also clear the row under the image (linear filtering
     * at the bottom edge then blends with black, as the CPU path pads). */
    "kernel void export_present(texture2d<float, access::read> hr [[texture(0)]],\n"
    "                           texture2d<float, access::write> out [[texture(1)]],\n"
    "                           constant Op &o [[buffer(1)]], uint2 g [[thread_position_in_grid]]) {\n"
    "    uint S = o.scale;\n"
    "    if (g.x >= uint(o.w) * S || g.y >= out.get_height() || g.x >= out.get_width()) return;\n"
    "    if (g.y >= uint(o.h) * S) {\n"
    "        if ((o.flags & 1u) && g.y == uint(o.h) * S) out.write(float4(0.0, 0.0, 0.0, 1.0), g);\n"
    "        return;\n"
    "    }\n"
    "    uint2 p = uint2((uint(o.x) * S + g.x) % hr.get_width(), (uint(o.y) * S + g.y) % hr.get_height());\n"
    "    float4 c = hr.read(p);\n"
    "    if (o.flags & 2u) { out.write(float4(c.rgb, 1.0), g); return; }\n"    "    uint r = uint(rint(c.r * 255.0)) >> 3, gg = uint(rint(c.g * 255.0)) >> 3;\n"
    "    uint b = uint(rint(c.b * 255.0)) >> 3;\n"
    "    r = (r << 3) | (r >> 2); gg = (gg << 3) | (gg >> 2); b = (b << 3) | (b >> 2);\n"
    "    out.write(float4(float(r), float(gg), float(b), 255.0) / 255.0, g);\n"
    "}\n"
    /* Window-size present, as gpu_gl_renderer.c presents a supersampled
     * image: above 1.25 source texels per output pixel each output pixel
     * averages its whole footprint (area resolve) with bilinear taps
     * clamped to the display rect; below it, one bilinear tap. The c << 3
     * basis is widened to 8 bits as the display decode does. flags 1: clear
     * the row under the image, 4: use nearest for a single tap. */
    "struct Present { float2 origin, size; uint2 out; uint flags, pad; };\n"
    "kernel void resolve_present(texture2d<float> hr [[texture(0)]],\n"
    "                            texture2d<float, access::write> out [[texture(1)]],\n"
    "                            constant Present &p [[buffer(0)]], uint2 g [[thread_position_in_grid]]) {\n"
    "    if (g.x >= p.out.x || g.x >= out.get_width() || g.y >= out.get_height()) return;\n"
    "    if (g.y >= p.out.y) {\n"
    "        if ((p.flags & 1u) && g.y == p.out.y) out.write(float4(0.0, 0.0, 0.0, 1.0), g);\n"
    "        return;\n"
    "    }\n"
    "    constexpr sampler sm(coord::normalized, filter::linear, address::repeat);\n"
    "    constexpr sampler nearest(coord::normalized, filter::nearest, address::repeat);\n"
    "    float2 rcp = 1.0 / float2(hr.get_width(), hr.get_height());\n"
    "    float2 fp = p.size / float2(p.out);\n"
    "    float2 lo = p.origin + 0.5, hi = p.origin + p.size - 0.5;\n"
    "    float4 c;\n"
    "    if ((p.flags & 8u) != 0u) {\n"
    "        float2 nf = clamp(ceil(fp * 0.5), float2(1.0), float2(8.0));\n"
    "        int2 n = int2(nf);\n"
    "        float2 st = fp / nf;\n"
    "        float2 base = p.origin + float2(g) * fp + 0.5 * st;\n"
    "        float4 acc = float4(0.0);\n"
    "        for (int j = 0; j < n.y; j++)\n"
    "            for (int i = 0; i < n.x; i++)\n"
    "                acc += hr.sample(sm, clamp(base + float2(i, j) * st, lo, hi) * rcp, level(0.0));\n"
    "        c = acc / float(n.x * n.y);\n"
    "    } else {\n"
    "        float2 uv = clamp(p.origin + (float2(g) + 0.5) * fp, lo, hi) * rcp;\n"
    "        c = (p.flags & 4u) ? hr.sample(nearest, uv, level(0.0)) : hr.sample(sm, uv, level(0.0));\n"
    "    }\n"
    "    out.write(float4((p.flags & 2u) ? c.rgb : min(c.rgb * (255.0 / 248.0), 1.0), 1.0), g);\n"
    "}\n"
    /* FXAA ([video] antialiasing_mode) on the presented image, ported from
     * postfx_chain.c's FXAA_FS; quality 1 is fxaa_hq. */
    "static float fx_l(float3 c) { return dot(c, float3(0.299, 0.587, 0.114)); }\n"
    "kernel void fxaa_present(texture2d<float> src [[texture(0)]],\n"
    "                         texture2d<float, access::write> out [[texture(1)]],\n"
    "                         constant Present &p [[buffer(0)]], uint2 g [[thread_position_in_grid]]) {\n"
    "    if (g.x >= p.out.x || g.x >= out.get_width() || g.y >= out.get_height()) return;\n"
    "    if (g.y >= p.out.y) {   /* the black row under the image */\n"
    "        if (g.y == p.out.y) out.write(float4(0.0, 0.0, 0.0, 1.0), g);\n"
    "        return;\n"
    "    }\n"
    "    constexpr sampler sm(coord::normalized, filter::linear, address::clamp_to_edge);\n"
    "    float2 rcp = 1.0 / float2(src.get_width(), src.get_height());\n"
    "    float2 lim = float2(p.out) * rcp;\n"
    "    float2 v = (float2(g) + 0.5) * rcp;\n"
    "    #define SAMPLE(q) src.sample(sm, clamp(q, 0.5 * rcp, lim - 0.5 * rcp), level(0.0)).rgb\n"
    "    #define LS(q) fx_l(SAMPLE(q))\n"
    "    float3 cM = src.sample(sm, v, level(0.0)).rgb; float lM = fx_l(cM);\n"
    "    float lN = LS(v - float2(0.0, rcp.y)), lS = LS(v + float2(0.0, rcp.y));\n"
    "    float lE = LS(v + float2(rcp.x, 0.0)), lW = LS(v - float2(rcp.x, 0.0));\n"
    "    float mx = max(lM, max(max(lN, lS), max(lE, lW)));\n"
    "    float mn = min(lM, min(min(lN, lS), min(lE, lW)));\n"
    "    float range = mx - mn;\n"
    "    bool hq = (p.flags & 2u) != 0u;\n"
    "    float thr = hq ? 0.0417 : 0.0625;\n"
    "    if (range < max(thr, mx * 0.125)) { out.write(float4(cM, 1.0), g); return; }\n"
    "    float lNE = LS(v + float2(rcp.x, -rcp.y)), lSW = LS(v + float2(-rcp.x, rcp.y));\n"
    "    float lNW = LS(v - rcp), lSE = LS(v + rcp);\n"
    "    float eH = abs(lNW + lNE - 2.0 * lN) + 2.0 * abs(lW + lE - 2.0 * lM) + abs(lSW + lSE - 2.0 * lS);\n"
    "    float eV = abs(lNW + lSW - 2.0 * lW) + 2.0 * abs(lN + lS - 2.0 * lM) + abs(lNE + lSE - 2.0 * lE);\n"
    "    bool horz = eH >= eV;\n"
    "    float l1 = horz ? lS : lW, l2 = horz ? lN : lE;\n"
    "    float g1 = abs(l1 - lM), g2 = abs(l2 - lM);\n"
    "    bool neg = g1 >= g2;\n"
    "    float grad = 0.25 * max(g1, g2);\n"
    "    float stp = horz ? -rcp.y : rcp.x;\n"
    "    float lLocal; if (neg) { stp = -stp; lLocal = 0.5 * (l1 + lM); } else lLocal = 0.5 * (l2 + lM);\n"
    "    float2 q0 = v; if (horz) q0.y += 0.5 * stp; else q0.x += 0.5 * stp;\n"
    "    float2 off = horz ? float2(rcp.x, 0.0) : float2(0.0, -rcp.y);\n"
    "    float2 p1 = q0 - off, p2 = q0 + off;\n"
    "    float e1 = LS(p1) - lLocal, e2 = LS(p2) - lLocal;\n"
    "    bool d1 = abs(e1) >= grad, d2 = abs(e2) >= grad;\n"
    "    int steps = hq ? 12 : 8;\n"
    "    for (int i = 1; i < steps && !(d1 && d2); i++) {\n"
    "        float k = i < 2 ? 1.0 : (i < 5 ? 1.5 : (i < 8 ? 2.0 : 4.0));\n"
    "        if (!d1) { p1 -= off * k; e1 = LS(p1) - lLocal; d1 = abs(e1) >= grad; }\n"
    "        if (!d2) { p2 += off * k; e2 = LS(p2) - lLocal; d2 = abs(e2) >= grad; }\n"
    "    }\n"
    "    float dist1 = horz ? v.x - p1.x : p1.y - v.y;\n"
    "    float dist2 = horz ? p2.x - v.x : v.y - p2.y;\n"
    "    bool near1 = dist1 < dist2; float dmin = min(dist1, dist2);\n"
    "    float len = dist1 + dist2;\n"
    "    bool mLess = (lM - lLocal) < 0.0;\n"
    "    bool good = ((near1 ? e1 : e2) < 0.0) != mLess;\n"
    "    float eo = good ? (0.5 - dmin / len) : 0.0;\n"
    "    float avg = (2.0 * (lN + lS + lE + lW) + lNE + lNW + lSE + lSW) / 12.0;\n"
    "    float sp = clamp(abs(avg - lM) / range, 0.0, 1.0);\n"
    "    sp = (-2.0 * sp + 3.0) * sp * sp; sp = sp * sp * 0.75;\n"
    "    float fz = max(eo, sp);\n"
    "    float2 q = v; if (horz) q.y += fz * stp; else q.x += fz * stp;\n"
    "    out.write(float4(SAMPLE(q), 1.0), g);\n"
    "    #undef LS\n"
    "    #undef SAMPLE\n"
    "}\n"
    /* Native VRAM from the image, as OpenGL's pack pass: each native pixel
     * is the top-left sample of its S x S block. */
    "kernel void pack(texture2d<float, access::read> hr [[texture(0)]],\n"
    "                 device ushort *raw [[buffer(0)]], constant Op &o [[buffer(1)]],\n"
    "                 uint2 g [[thread_position_in_grid]]) {\n"
    "    if (g.x >= uint(o.w) || g.y >= uint(o.h)) return;\n"
    "    uint nx = uint(o.x) + g.x, ny = uint(o.y) + g.y;\n"
    "    float4 c = hr.read(uint2(nx, ny) * o.scale);\n"
    "    uint r = uint(c.r * 255.0 + 0.5) >> 3, gg = uint(c.g * 255.0 + 0.5) >> 3;\n"
    "    uint b = uint(c.b * 255.0 + 0.5) >> 3;\n"
    "    raw[ny * 1024u + nx] = ushort(r | (gg << 5) | (b << 10) | (c.a >= 0.5 ? 0x8000u : 0u));\n"
    "}\n"
    /* Native-wide surfaces (gpu_sw_renderer.c g_wide_*): a rect fill in
     * surface pixels, for gr_wide_clear and gr_wide_clear_margins. */
    "kernel void wide_fill(texture2d<float, access::write> t [[texture(0)]],\n"
    "                      constant Op &o [[buffer(1)]], uint2 g [[thread_position_in_grid]]) {\n"
    "    if (g.x >= uint(o.w) || g.y >= uint(o.h)) return;\n"
    "    t.write(rgba(o.color), uint2(uint(o.x) + g.x, uint(o.y) + g.y));\n"
    "}\n"
    /* The fast path's centre: canonical image columns into a wide surface
     * (surface pixels: sx source x, x destination x). */
    "kernel void wide_center(texture2d<float, access::read> hr [[texture(0)]],\n"
    "                        texture2d<float, access::write> t [[texture(1)]],\n"
    "                        constant Op &o [[buffer(1)]], uint2 g [[thread_position_in_grid]]) {\n"
    "    if (g.x >= uint(o.w) || g.y >= uint(o.h)) return;\n"
    "    t.write(hr.read(uint2(uint(o.sx) + g.x, g.y)), uint2(uint(o.x) + g.x, g.y));\n"
    "}\n"
    /* gr_wide_feedback_rect, as gpu_gl_renderer.c's FB_FS: copy another
     * buffer's wide surface (surface pixels; sx, sy may leave it) into this
     * one. Texel 0x0000 is transparent and the rest count as bit 15 set.
     * Colour truncates to 5 bits, modulates unless flags 1 (raw) and blends
     * with semi mode (flags >> 4) - 1. */
    "kernel void wide_feedback(texture2d<float, access::read_write> dst [[texture(0)]],\n"
    "                          texture2d<float, access::read> src [[texture(1)]],\n"
    "                          constant Op &o [[buffer(1)]], uint2 g [[thread_position_in_grid]]) {\n"
    "    if (g.x >= uint(o.w) || g.y >= uint(o.h)) return;\n"
    "    int2 sp = int2(o.sx + int(g.x), o.sy + int(g.y));\n"
    "    if (sp.x < 0 || sp.y < 0 || sp.x >= int(src.get_width()) || sp.y >= int(src.get_height())) return;\n"
    "    float4 c = src.read(uint2(sp));\n"
    "    if (c.a < 0.5 && all(c.rgb == float3(0.0))) return;\n"
    "    float3 rgb = floor(floor(c.rgb * 255.0 + 0.5) / 8.0) * (8.0 / 255.0);\n"
    "    if (!(o.flags & 1u)) {\n"
    "        float3 m = float3(float(o.color & 255u), float((o.color >> 8) & 255u), float((o.color >> 16) & 255u));\n"
    "        rgb = clamp(rgb * m / 255.0 * 2.0, 0.0, 1.0);\n"
    "    }\n"
    "    uint2 d = uint2(uint(o.x) + g.x, uint(o.y) + g.y);\n"
    "    uint semi = (o.flags >> 4) & 7u;\n"
    "    if (semi != 0u) {\n"
    "        float3 b = dst.read(d).rgb;\n"
    "        const float half_ = 128.0 / 255.0, quarter = 64.0 / 255.0;\n"
    "        if (semi == 1u) rgb = b * half_ + rgb * half_;\n"
    "        else if (semi == 2u) rgb = b + rgb;\n"
    "        else if (semi == 3u) rgb = b - rgb;\n"
    "        else rgb = b + rgb * quarter;\n"
    "        rgb = clamp(rgb, 0.0, 1.0);\n"
    "    }\n"
    "    dst.write(float4(rgb, 1.0), d);\n"
    "}\n"
    /* gr_wide_resample: rows of one wide surface redrawn as an affine
     * resample of other rows of it (surface pixels). Source rect sx0..sx1,
     * sy0..sy1; texels and blending as wide_feedback, with no transparent
     * texel (the source is a framebuffer image). A source position outside
     * the source rect takes its nearest edge pixel, so destination corners a
     * rotated map leaves uncovered smear the edge instead of keeping stale
     * pixels. Use the same nested fused operations as the OpenGL shader:
     * flooring a coordinate rounded on the other side of an integer picks
     * a different texel, and the next frame feeds that difference back. */
    "struct RsOp { float a, b, c, d, e, f; int x, y, w, h, sx0, sy0, sx1, sy1; uint color, flags; };\n"
    "kernel void wide_resample(texture2d<float, access::read_write> t [[texture(0)]],\n"
    "                          constant RsOp &o [[buffer(1)]], uint2 g [[thread_position_in_grid]]) {\n"
    "    if (g.x >= uint(o.w) || g.y >= uint(o.h)) return;\n"
    "    uint2 d = uint2(uint(o.x) + g.x, uint(o.y) + g.y);\n"
    "    float px = float(d.x) + 0.5, py = float(d.y) + 0.5;\n"
    "    int sx = int(floor(fma(o.a, px, fma(o.b, py, o.c))));\n"
    "    int sy = int(floor(fma(o.d, px, fma(o.e, py, o.f))));\n"
    "    sx = clamp(sx, o.sx0, o.sx1 - 1);\n"
    "    sy = clamp(sy, o.sy0, o.sy1 - 1);\n"
    "    float3 rgb = t.read(uint2(uint(sx), uint(sy))).rgb;\n"
    "    rgb = floor(floor(rgb * 255.0 + 0.5) / 8.0) * (8.0 / 255.0);\n"
    "    if (!(o.flags & 1u)) {\n"
    "        float3 m = float3(float(o.color & 255u), float((o.color >> 8) & 255u), float((o.color >> 16) & 255u));\n"
    "        rgb = clamp(rgb * m / 255.0 * 2.0, 0.0, 1.0);\n"
    "    }\n"
    "    uint semi = (o.flags >> 4) & 7u;\n"
    "    if (semi != 0u) {\n"
    "        float3 b = t.read(d).rgb;\n"
    "        const float half_ = 128.0 / 255.0, quarter = 64.0 / 255.0;\n"
    "        if (semi == 1u) rgb = b * half_ + rgb * half_;\n"
    "        else if (semi == 2u) rgb = b + rgb;\n"
    "        else if (semi == 3u) rgb = b - rgb;\n"
    "        else rgb = b + rgb * quarter;\n"
    "        rgb = clamp(rgb, 0.0, 1.0);\n"
    "    }\n"
    "    t.write(float4(rgb, 1.0), d);\n"
    "}\n"
    /* Primitives, as gpu_gl_renderer.c's GEO and TEX programs. Blending and
     * the mask check read the destination in the shader (Apple GPUs keep
     * per-pixel submission order), so every mode is one pass. */
    "struct Vtx { float2 pos, uv; float4 col; uint flags, page, clut, twin; int4 lim; float sz; };\n"
    "struct U { float shift; uint scale, dither, depth_only; float zbias, xoff, xhalf, xscale, xcenter; int hd_mode; float hd_u, hd_v, hd_w, hd_h; };\n"
    "struct VOut {\n"
    "    float4 position [[position]];\n"
    "    float2 uv [[center_no_perspective]];\n"
    "    float2 uv_perspective [[center_perspective]];\n"
    "    float3 col [[center_no_perspective]];\n"
    "    float3 col_perspective [[center_perspective]];\n"
    "    float2 npos [[center_no_perspective]];\n"
    "    uint flags [[flat]]; uint page [[flat]]; uint clut [[flat]]; uint twin [[flat]];\n"
    "    int4 lim [[flat]];\n"
    "};\n"
    "vertex VOut draw_vs(uint vid [[vertex_id]], constant Vtx *v [[buffer(0)]],\n"
    "                    constant U &u [[buffer(1)]]) {\n"
    "    Vtx x = v[vid]; VOut o;\n"
    "    float w = (x.flags & 4096u) ? 1.0 / x.col.a : ((x.flags & 8192u) ? x.sz / 1024.0 : 1.0);\n"
    "    float sz = max(x.sz * (1.0 - u.zbias) - (u.zbias > 0.0 ? 48.0 : 0.0), 1.0);\n"
    "    float z = x.sz > 0.0 ? 1.0 - 256.0 / (sz + 256.0) : 0.0;\n"
    /* Native-wide mirror (gpu_gl_renderer.c GEO_VS): translate by xoff into a
     * surface 2 * xhalf wide, stretching 2D backdrops about xcenter by xscale
     * (negative: only beyond the canonical edges). Canonical: 0, 512, 1, 0. */
    "    float xb = x.pos.x;\n"
    "    if (u.xscale < 0.0) {\n"
    "        float s = -u.xscale, h = u.xhalf / s, l = u.xcenter - h, r = u.xcenter + h;\n"
    "        if (xb < l) xb = l + (xb - l) * s; else if (xb > r) xb = r + (xb - r) * s;\n"
    "    } else xb = (xb - u.xcenter) * u.xscale + u.xcenter;\n"
    "    o.position = float4((xb + u.shift + u.xoff) / u.xhalf - 1.0, 1.0 - (x.pos.y + u.shift) / 256.0, z, 1.0) * w;\n"
    "    o.uv = x.uv; o.uv_perspective = x.uv; o.col = x.col.rgb; o.col_perspective = x.col.rgb; o.npos = x.pos;\n"
    "    o.flags = x.flags; o.page = x.page; o.clut = x.clut; o.twin = x.twin; o.lim = x.lim;\n"
    "    return o;\n"
    "}\n"
    "static int vram_at(const device ushort *raw, int x, int y) {\n"
    "    return int(raw[uint(y & 511) * 1024u + uint(x & 1023)]);\n"
    "}\n"
    "static int fetch_texel(const device ushort *raw, VOut in, int u, int v) {\n"
    "    u &= 255; v &= 255;\n"
    "    int4 tw = int4(in.twin & 31u, (in.twin >> 5) & 31u, (in.twin >> 10) & 31u, (in.twin >> 15) & 31u);\n"
    "    if ((tw.x | tw.y) != 0) {\n"
    "        u = (u & ~(tw.x * 8)) | ((tw.z & tw.x) * 8);\n"
    "        v = (v & ~(tw.y * 8)) | ((tw.w & tw.y) * 8);\n"
    "    } else {\n"
    "        u = clamp(u, in.lim.x, in.lim.z);\n"
    "        v = clamp(v, in.lim.y, in.lim.w);\n"
    "    }\n"
    "    int px = int(in.page & 0xFFFFu), py = int(in.page >> 16);\n"
    "    int cx = int(in.clut & 0xFFFFu), cy = int(in.clut >> 16);\n"
    "    uint depth = (in.flags >> 2) & 3u;\n"
    "    if (depth == 0u) return vram_at(raw, cx + ((vram_at(raw, px + (u >> 2), py + v) >> ((u & 3) * 4)) & 0xF), cy);\n"
    "    if (depth == 1u) return vram_at(raw, cx + ((vram_at(raw, px + (u >> 1), py + v) >> ((u & 1) * 8)) & 0xFF), cy);\n"
    "    return vram_at(raw, px + u, py + v);\n"
    "}\n"
    "static float3 col5(int c) {\n"
    "    return float3(float(c & 31), float((c >> 5) & 31), float((c >> 10) & 31)) * (8.0 / 255.0);\n"
    "}\n"
    /* Texture filters, as gpu_gl_renderer.c's TEX program: neighbours clamp
     * to the primitive's uv bounds (no atlas bleed) unless a texture window
     * repeats the page. */
    "static int stable_texel(const device ushort *raw, VOut in, int2 p) {\n"
    "    if ((in.twin & 1023u) == 0u) p = clamp(p, in.lim.xy, in.lim.zw);\n"
    "    return fetch_texel(raw, in, p.x, p.y);\n"
    "}\n"
    "static float4 stable_bilinear(const device ushort *raw, VOut in, float2 uv, uint stp) {\n"
    "    float2 p = uv - 0.5, f = fract(p); int2 b = int2(floor(p));\n"
    "    float4 sum = float4(0.0);\n"
    "    for (int y = 0; y < 2; ++y) for (int x = 0; x < 2; ++x) {\n"
    "        int t = stable_texel(raw, in, b + int2(x, y));\n"
    "        float weight = (x == 0 ? 1.0 - f.x : f.x) * (y == 0 ? 1.0 - f.y : f.y);\n"
    "        if (t != 0 && (uint(t >> 15) & 1u) == stp) sum += float4(col5(t), 1.0) * weight;\n"
    "    }\n"
    "    return sum;\n"
    "}\n"
    "static int neighbour_texel(const device ushort *raw, VOut in, int2 b, int2 p) {\n"
    "    if ((in.twin & 1023u) == 0u) { int2 pg = b & int2(~255); p = clamp(p, pg + in.lim.xy, pg + in.lim.zw); }\n"
    "    return fetch_texel(raw, in, p.x, p.y);\n"
    "}\n"
    /* xBR after Hyllian (MIT; THIRD_PARTY_ATTRIBUTION.md), as OpenGL's. */
    "static float xbr_d(int a, int b) {\n"
    "    float3 dv = col5(a) - col5(b);\n"
    "    float yy = dot(dv, float3(0.299, 0.587, 0.114));\n"
    "    float uu = dot(dv, float3(-0.169, -0.331, 0.5)), vv = dot(dv, float3(0.5, -0.419, -0.081));\n"
    "    return 48.0 * abs(yy) + 7.0 * abs(uu) + 6.0 * abs(vv) + (((a == 0) != (b == 0)) ? 64.0 : 0.0);\n"
    "}\n"
    "static int xbr_at(const device ushort *raw, VOut in, int2 e, int2 s, int x, int y) {\n"
    "    return stable_texel(raw, in, e + int2(x * s.x, y * s.y));\n"
    "}\n"
    "static float3 xbr_sample(const device ushort *raw, VOut in, float2 uv, int E, float2 fw) {\n"
    "    int2 e = int2(floor(uv)); float2 f = fract(uv);\n"
    "    int2 s = int2(f.x < 0.5 ? -1 : 1, f.y < 0.5 ? -1 : 1);\n"
    "    float2 l = float2(s.x > 0 ? f.x : 1.0 - f.x, s.y > 0 ? f.y : 1.0 - f.y);\n"
    "    if (max(fw.x, fw.y) >= 0.5) return col5(E);\n"
    "    int F = xbr_at(raw, in, e, s, 1, 0), H = xbr_at(raw, in, e, s, 0, 1);\n"
    "    if (E == F || E == H) return col5(E);\n"
    "    int I = xbr_at(raw, in, e, s, 1, 1);\n"
    "    int B = xbr_at(raw, in, e, s, 0, -1), C = xbr_at(raw, in, e, s, 1, -1);\n"
    "    int D = xbr_at(raw, in, e, s, -1, 0), G = xbr_at(raw, in, e, s, -1, 1);\n"
    "    int F4 = xbr_at(raw, in, e, s, 2, 0), I4 = xbr_at(raw, in, e, s, 2, 1);\n"
    "    int H5 = xbr_at(raw, in, e, s, 0, 2), I5 = xbr_at(raw, in, e, s, 1, 2);\n"
    "    float we = xbr_d(E, C) + xbr_d(E, G) + xbr_d(I, H5) + xbr_d(I, F4) + 4.0 * xbr_d(H, F);\n"
    "    float wi = xbr_d(H, D) + xbr_d(H, I5) + xbr_d(F, I4) + xbr_d(F, B) + 4.0 * xbr_d(E, I);\n"
    "    if (!(we < wi)) return col5(E);\n"
    "    int px = xbr_d(E, F) <= xbr_d(E, H) ? F : H;\n"
    "    if (px == 0) return col5(E);\n"
    "    float w = max(fw.x + fw.y, 1e-3);\n"
    "    float a = clamp((l.x + l.y - 1.5) / w + 0.5, 0.0, 1.0);\n"
    "    return mix(col5(E), col5(px), a);\n"
    "}\n"
    /* Flags: 1 textured, 2 skip modulation, 4..8 depth, 16 dithered, 32..128
     * semi mode + 1 (0 = opaque), 256 set mask, 512 check mask, 4096 perspective UVs. */
    "fragment float4 draw_fs(VOut in [[stage_in]], float4 dst [[color(0)]],\n"
    "                        const device ushort *raw [[buffer(0)]], constant U &u [[buffer(1)]],\n"
    "                        texture2d<float> replacement [[texture(0)]]) {\n"
    "    uint f = in.flags;\n"
    "    float2 uv = (f & 4096u) ? in.uv_perspective : in.uv;\n"
    "    float2 ddx = dfdx(uv), ddy = -dfdy(uv);\n"
    "    if (!u.depth_only && (f & 512u) && dst.a >= 0.5) discard_fragment();\n"
    "    float3 colour = (f & 8192u) ? in.col_perspective : in.col;\n"
    "    float3 rgb = colour; uint stp = 0u;\n"
    "    if (f & 1u) {\n"
    "        uint fm = (f >> 10) & 3u;   /* 0 nearest, 1 bilinear, 2 stable, 3 xBR */\n"
    "        if (u.hd_mode != 0) {\n"
    "            float2 sz = float2(replacement.get_width(), replacement.get_height());\n"
    "            float2 footprint = float2(u.hd_w, u.hd_h), origin = float2(u.hd_u, u.hd_v);\n"
    "            int2 page = int2(floor(uv)) & 255; float2 fraction = fract(uv);\n"
    "            int4 tw = int4(in.twin & 31u, (in.twin >> 5) & 31u, (in.twin >> 10) & 31u, (in.twin >> 15) & 31u);\n"
    "            if ((tw.x | tw.y) != 0) page = (page & ~(tw.xy * 8)) | ((tw.zw & tw.xy) * 8);\n"
    "            else {\n"
    "                int2 q = clamp(page, in.lim.xy, in.lim.zw);\n"
    "                fraction = select(select(fraction, float2(0.999), q < page), float2(0.0), q > page);\n"
    "                page = q;\n"
    "            }\n"
    "            float2 t = (float2(page) + fraction - origin) / footprint;\n"
    "            float4 hd;\n"
    "            if (fm != 0u && (tw.x | tw.y) == 0 && all(uv >= 0.0) && all(uv < 256.0)) {\n"
    "                constexpr sampler linear(coord::normalized, filter::linear, mip_filter::linear, address::clamp_to_edge);\n"
    "                float2 lo = (float2(in.lim.xy) - origin) / footprint + 0.5 / sz;\n"
    "                float2 hi = (float2(in.lim.zw + 1) - origin) / footprint - 0.5 / sz;\n"
    "                float2 at = clamp((uv - origin) / footprint, lo, max(lo, hi));\n"
    "                hd = replacement.sample(linear, at, gradient2d(ddx / footprint, ddy / footprint));\n"
    "            } else {\n"
    "                hd = replacement.read(uint2(clamp(floor(t * sz), 0.0, sz - 1.0)));\n"
    "            }\n"
    "            rgb = hd.rgb;\n"
    "            if (u.hd_mode == 2) { if (hd.a < 128.0 / 255.0) discard_fragment(); }\n"
    "            else if (u.hd_mode == 4) { if (hd.a == 0.0) discard_fragment(); stp = hd.a < 1.0; }\n"
    "            else {\n"
    "                stp = hd.a <= 242.0 / 255.0;\n"
    "                if (all(hd == 0.0) || (!stp && all(hd.rgb == 0.0))) discard_fragment();\n"
    "            }\n"
    "        } else if (fm == 3u) {\n"
    "            int t = stable_texel(raw, in, int2(floor(uv)));\n"
    "            if (t == 0) discard_fragment();\n"
    "            stp = uint(t >> 15) & 1u;\n"
    "            rgb = xbr_sample(raw, in, uv, t, abs(ddx) + abs(ddy));\n"
    "        } else if (fm == 2u) {\n"
    "            uv += u.shift;\n"
    "            int t = stable_texel(raw, in, int2(floor(uv)));\n"
    "            if (t == 0) discard_fragment();\n"
    "            stp = uint(t >> 15) & 1u;\n"
    "            float lx = length(ddx), ly = length(ddy);\n"
    "            ddx *= min(1.0, 8.0 / max(lx, 0.001)); ddy *= min(1.0, 8.0 / max(ly, 0.001));\n"
    "            int nx = clamp(int(ceil(lx)), 1, 4), ny = clamp(int(ceil(ly)), 1, 4);\n"
    "            float4 sum = float4(0.0);\n"
    "            for (int y = 0; y < ny; ++y) for (int x = 0; x < nx; ++x) {\n"
    "                float2 offset = ddx * ((float(x) + 0.5) / float(nx) - 0.5)\n"
    "                              + ddy * ((float(y) + 0.5) / float(ny) - 0.5);\n"
    "                sum += stable_bilinear(raw, in, uv + offset, stp);\n"
    "            }\n"
    "            rgb = sum.a > 0.00001 ? sum.rgb / sum.a : col5(t);\n"
    "        } else if (fm == 1u) {\n"
    "            float2 q = uv + float2(u.shift);\n"
    "            int iu = int(floor(q.x)), iv = int(floor(q.y));\n"
    "            float fx = q.x - float(iu) - 0.5, fy = q.y - float(iv) - 0.5;\n"
    "            int sx = fx < 0.0 ? -1 : 1, sy = fy < 0.0 ? -1 : 1;\n"
    "            fx = abs(fx); fy = abs(fy);\n"
    "            int c00 = fetch_texel(raw, in, iu, iv);\n"
    "            if (c00 == 0) discard_fragment();\n"
    "            int2 b = int2(iu, iv);\n"
    "            int c10 = neighbour_texel(raw, in, b, int2(iu + sx, iv));\n"
    "            int c01 = neighbour_texel(raw, in, b, int2(iu, iv + sy));\n"
    "            int c11 = neighbour_texel(raw, in, b, int2(iu + sx, iv + sy));\n"
    "            float w00 = (1.0 - fx) * (1.0 - fy);\n"
    "            float w10 = (c10 == 0 ? 0.0 : 1.0) * fx * (1.0 - fy);\n"
    "            float w01 = (c01 == 0 ? 0.0 : 1.0) * (1.0 - fx) * fy;\n"
    "            float w11 = (c11 == 0 ? 0.0 : 1.0) * fx * fy;\n"
    "            float opac = w00 + w10 + w01 + w11;\n"
    "            rgb = (col5(c00) * w00 + col5(c10) * w10 + col5(c01) * w01 + col5(c11) * w11) / opac;\n"
    "            float stpf = (float((c00 >> 15) & 1) * w00 + float((c10 >> 15) & 1) * w10\n"
    "                        + float((c01 >> 15) & 1) * w01 + float((c11 >> 15) & 1) * w11) / opac;\n"
    "            stp = stpf >= 0.5 ? 1u : 0u;\n"
    "        } else {\n"
    "            int t = fetch_texel(raw, in, int(floor(uv.x)), int(floor(uv.y)));\n"
    "            if (t == 0) discard_fragment();\n"
    "            rgb = col5(t); stp = uint(t >> 15) & 1u;\n"
    "        }\n"
    "        if (!(f & 2u)) rgb = clamp(rgb * colour * (255.0 / 128.0), 0.0, 1.0);\n"
    "    }\n"
    /* Match OpenGL's sub-byte tolerance at exact 5-bit dither thresholds. */
    "    if ((f & 16u) && u.dither != 0u) {\n"
    "        const float m[16] = {-4.0,0.0,-3.0,1.0, 2.0,-2.0,3.0,-1.0, -3.0,1.0,-4.0,0.0, 3.0,-1.0,2.0,-2.0};\n"
    "        int2 p = (u.dither == 2u ? int2(in.position.xy) : int2(floor(in.npos))) & 3;\n"
    "        rgb = clamp(floor((rgb * 255.0 + m[p.y * 4 + p.x] + 1.0 / 4096.0) / 8.0), 0.0, 31.0) * (8.0 / 255.0);\n"
    "    }\n"
    "    uint semi = (f >> 5) & 7u;\n"
    "    if (semi != 0u && (!(f & 1u) || stp != 0u)) {\n"
    "        const float half_ = 128.0 / 255.0, quarter = 64.0 / 255.0;\n"
    "        if (semi == 1u) rgb = dst.rgb * half_ + rgb * half_;\n"
    "        else if (semi == 2u) rgb = dst.rgb + rgb;\n"
    "        else if (semi == 3u) rgb = dst.rgb - rgb;\n"
    "        else rgb = dst.rgb + rgb * quarter;\n"
    "        rgb = clamp(rgb, 0.0, 1.0);\n"
    "    }\n"
    "    return float4(rgb, (stp != 0u || (f & 256u)) ? 1.0 : 0.0);\n"
    "}\n"
    "vertex float4 msaa_seed_vs(uint vid [[vertex_id]]) {\n"
    "    float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? -3.0 : 1.0);\n"
    "    return float4(p, 0.0, 1.0);\n"
    "}\n"
    "fragment float4 msaa_seed_fs(float4 pos [[position]], texture2d<float> src [[texture(0)]]) {\n"
    "    return src.read(uint2(pos.xy));\n"
    "}\n";

static id<MTLDevice> s_device;
static id<MTLCommandQueue> s_queue;
static id<MTLComputePipelineState> s_fill, s_upload, s_gather, s_scatter, s_export, s_pack,
    s_export_present, s_resolve_present, s_fxaa_present, s_wide_fill, s_wide_feedback, s_wide_center,
    s_wide_resample;
static id<MTLRenderPipelineState> s_draw, s_draw_depth, s_write_depth;
static id<MTLRenderPipelineState> s_draw_msaa, s_draw_depth_msaa, s_write_depth_msaa,
    s_msaa_seed, s_msaa_seed_depth;
static id<MTLTexture> s_hr_msaa;
static int s_msaa_requested = 1, s_msaa_dirty;
static id<MTLDepthStencilState> s_no_depth_test, s_test_depth, s_store_depth;
static id<MTLRenderCommandEncoder> s_render;
static int s_render_has_depth;
static id<MTLTexture> s_hr, s_scratch, s_depth;
static id<MTLBuffer> s_raw, s_raw_scratch, s_staging, s_export_buf;
static id<MTLCommandBuffer> s_command;
static id<MTLCommandBuffer> s_submitted;
static int s_upload_after_draws, s_upload_open;
/* RGB888 bytes are visible to the CPU scanout during a movie. At the
 * transition to 15-bit, reconstruct the movie band from native uploads
 * made during the movie, using black where only movie bytes remain. */
static int s_depth24;
static int s_movie_x0, s_movie_y0, s_movie_x1, s_movie_y1;
static uint8_t s_native_upload[VRAM_W * VRAM_H];

static void reset_movie_band(void) {
    s_movie_x0 = VRAM_W;
    s_movie_y0 = VRAM_H;
    s_movie_x1 = s_movie_y1 = 0;
}

static void note_movie_band(const GpuDisplayInfo *di) {
    const int x = (int)(di->display_x & 1023u);
    const int y = (int)(di->display_y & 511u);
    int w = (int)((di->width * 3u + 1u) / 2u);
    int h = (int)di->height;
    if (w < 8) w = 8;
    if (h < 1) h = 1;
    if (x < s_movie_x0) s_movie_x0 = x;
    if (y < s_movie_y0) s_movie_y0 = y;
    if (x + w > s_movie_x1) s_movie_x1 = x + w < VRAM_W ? x + w : VRAM_W;
    if (y + h > s_movie_y1) s_movie_y1 = y + h < VRAM_H ? y + h : VRAM_H;
}

static void note_native_upload(int x, int y, int w, int h, int native) {
    if (w > VRAM_W) w = VRAM_W;
    if (h > VRAM_H) h = VRAM_H;
    x &= VRAM_W - 1;
    const int first = w < VRAM_W - x ? w : VRAM_W - x;
    for (int row = 0; row < h; ++row) {
        uint8_t *marked = s_native_upload + ((y + row) & (VRAM_H - 1)) * VRAM_W;
        memset(marked + x, native, (size_t)first);
        if (w > first) memset(marked, native, (size_t)(w - first));
    }
}
static id<MTLComputeCommandEncoder> s_encoder;
static uint32_t s_staging_used;   /* bytes of s_staging reserved until completion */
/* Offline field packs keep native VRAM on the CPU, as OpenGL does.
 * Replacement colours belong to the host surfaces only. */
static int s_field_pack;
static id<MTLTexture> s_hd_empty;
static uint16_t *s_vram;          /* gpu.c's array: the CPU mirror */
static int s_scale = 1, s_ready;
static int s_mask_set, s_mask_check;
static int s_clip[4] = {0, 0, VRAM_W - 1, VRAM_H - 1};
static int s_cpu_stale;           /* GPU wrote VRAM the CPU mirror lacks */
static int s_stale_y0 = VRAM_H, s_stale_y1 = -1;   /* stale native rows */
/* Native rect drawn since the last pack: s_raw lacks it until packed. */
static int s_drawn, s_drawn_x0, s_drawn_y0, s_drawn_x1, s_drawn_y1;
static int s_semi_en, s_semi_mode, s_mod_r = 128, s_mod_g = 128, s_mod_b = 128, s_mod_raw;
static uint32_t s_twin;
static int s_precise_valid, s_perspective_valid, s_depth_valid;
static float s_sz[3];
static int s_pgxp_depth, s_pgxp_colour, s_pgxp_seam;
static float s_depth_threshold = 4096.0f, s_depth_last_avg;
static float s_depth_near = 1024.0f, s_depth_tolerance = 0.02f;
enum { DCLR_CONFIG, DCLR_AREA, DCLR_FILL, DCLR_THRESHOLD, DCLR_PRESENT, DCLR_N };
static int s_depth_needs_clear = 1, s_depth_clear_reason, s_depth_used, s_depth_alloc_failed;
static uint64_t s_depth_triangles, s_depth_clears[DCLR_N], s_seam_triangles;

int metal_renderer_pgxp_render_wanted(void) {
    return s_pgxp_depth || s_pgxp_colour || s_pgxp_seam;
}

void metal_renderer_configure_pgxp(int depth, int colour, int seam, float threshold) {
    if (s_pgxp_depth != (depth != 0)) {
        metal_renderer_finish();
        s_depth_needs_clear = 1;
        s_depth_clear_reason = DCLR_CONFIG;
        s_depth_used = 0;
    }
    s_pgxp_depth = depth != 0;
    s_pgxp_colour = colour != 0;
    s_pgxp_seam = seam < 0 ? 0 : seam > 2 ? 2 : seam;
    s_depth_threshold = threshold;
    const char *near = getenv("PSX_PGXP_DEPTH_NEAR");
    const char *tol = getenv("PSX_PGXP_DEPTH_TOL");
    s_depth_near = near && *near ? (float)atof(near) : 1024.0f;
    s_depth_tolerance = tol && *tol ? fminf(fmaxf((float)atof(tol), 0.0f), 0.5f) : 0.02f;
}

int metal_renderer_pgxp_stats(uint64_t *tested, uint64_t *expanded, uint64_t clears[5]) {
    *tested = s_depth_triangles;
    *expanded = s_seam_triangles;
    memcpy(clears, s_depth_clears, sizeof s_depth_clears);
    return s_pgxp_depth && !s_depth_alloc_failed;
}

static void depth_request_clear(int reason) {
    if (s_depth_used) {
        s_depth_needs_clear = 1;
        s_depth_clear_reason = reason;
    }
}

void metal_renderer_pgxp_present(void) { depth_request_clear(DCLR_PRESENT); }
static float s_precise[3][2], s_perspective_q[3];
static int s_tex_filter;   /* [video] texture_filtering: 0 nearest, 1 bilinear, 2 stable, 3 xBR */
static int s_dither_bit, s_dither_mode = 1;   /* as gpu_gl_renderer.c: native-grid dithering */
static int msaa_samples(void) {
    return (s_msaa_requested > 1 && s_scale > 1 && s_hr_msaa != nil) ? s_msaa_requested : 1;
}

void metal_renderer_set_dithering(int mode) {
    s_dither_mode = mode < 0 ? 0 : mode > 2 ? 2 : mode;
}

static id<MTLComputePipelineState> pipeline(id<MTLLibrary> library, NSString *name) {
    NSError *error = nil;
    id<MTLFunction> function = [library newFunctionWithName:name];
    return function ? [s_device newComputePipelineStateWithFunction:function error:&error] : nil;
}

static int device_ready(void) {
    static int attempted, ok;
    if (attempted) return ok;
    attempted = 1;
    s_device = MTLCreateSystemDefaultDevice();
    /* RGBA8 read-write textures need tier 2 (every Apple-silicon GPU). */
    if (!s_device || s_device.readWriteTextureSupport < MTLReadWriteTextureTier2) return 0;
    /* Drawing reads the destination pixel in the fragment shader. */
    if (![s_device supportsFamily:MTLGPUFamilyApple1]) return 0;
    /* Fast math reorders the shaders' float arithmetic: a modulated texel
     * that lands on a half-step rounding tie then quantizes one step away
     * from OpenGL and the software renderer. */
    MTLCompileOptions *options = [MTLCompileOptions new];
    if (@available(macOS 15.0, *)) {
        options.mathMode = MTLMathModeSafe;
        options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        options.fastMathEnabled = NO;   /* the pre-macOS 15 equivalent */
#pragma clang diagnostic pop
    }
    NSError *error = nil;
    id<MTLLibrary> library = [s_device newLibraryWithSource:k_source options:options error:&error];
    if (!library) {
        fprintf(stderr, "psxrecomp: Metal renderer shaders failed: %s\n",
                error.localizedDescription.UTF8String);
        return 0;
    }
    s_fill = pipeline(library, @"fill");
    s_upload = pipeline(library, @"upload");
    s_gather = pipeline(library, @"copy_gather");
    s_scatter = pipeline(library, @"copy_scatter");
    s_export = pipeline(library, @"export_hires");
    s_pack = pipeline(library, @"pack");
    s_export_present = pipeline(library, @"export_present");
    s_resolve_present = pipeline(library, @"resolve_present");
    s_fxaa_present = pipeline(library, @"fxaa_present");
    s_wide_fill = pipeline(library, @"wide_fill");
    s_wide_feedback = pipeline(library, @"wide_feedback");
    s_wide_center = pipeline(library, @"wide_center");
    s_wide_resample = pipeline(library, @"wide_resample");
    MTLRenderPipelineDescriptor *rd = [MTLRenderPipelineDescriptor new];
    rd.vertexFunction = [library newFunctionWithName:@"draw_vs"];
    rd.fragmentFunction = [library newFunctionWithName:@"draw_fs"];
    rd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    s_draw = [s_device newRenderPipelineStateWithDescriptor:rd error:&error];
    rd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    s_draw_depth = [s_device newRenderPipelineStateWithDescriptor:rd error:&error];
    rd.colorAttachments[0].writeMask = MTLColorWriteMaskNone;
    s_write_depth = [s_device newRenderPipelineStateWithDescriptor:rd error:&error];
    const char *dither_env = getenv("PSX_DITHERING");
    if (dither_env) metal_renderer_set_dithering(atoi(dither_env));
    const char *msaa_env = getenv("PSX_METAL_MSAA");
    if (msaa_env) {
        const int req = atoi(msaa_env);
        if (req >= 4 && [s_device supportsTextureSampleCount:4])
            s_msaa_requested = 4;
        else if (req >= 2 && [s_device supportsTextureSampleCount:2])
            s_msaa_requested = 2;
    }
    if (s_msaa_requested > 1) {
        MTLRenderPipelineDescriptor *md = [MTLRenderPipelineDescriptor new];
        md.vertexFunction = [library newFunctionWithName:@"draw_vs"];
        md.fragmentFunction = [library newFunctionWithName:@"draw_fs"];
        md.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        md.rasterSampleCount = (NSUInteger)s_msaa_requested;
        s_draw_msaa = [s_device newRenderPipelineStateWithDescriptor:md error:&error];
        md.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        s_draw_depth_msaa = [s_device newRenderPipelineStateWithDescriptor:md error:&error];
        md.colorAttachments[0].writeMask = MTLColorWriteMaskNone;
        s_write_depth_msaa = [s_device newRenderPipelineStateWithDescriptor:md error:&error];
        MTLRenderPipelineDescriptor *sd = [MTLRenderPipelineDescriptor new];
        sd.vertexFunction = [library newFunctionWithName:@"msaa_seed_vs"];
        sd.fragmentFunction = [library newFunctionWithName:@"msaa_seed_fs"];
        sd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        sd.rasterSampleCount = (NSUInteger)s_msaa_requested;
        s_msaa_seed = [s_device newRenderPipelineStateWithDescriptor:sd error:&error];
        sd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        s_msaa_seed_depth = [s_device newRenderPipelineStateWithDescriptor:sd error:&error];
        if (!s_draw_msaa || !s_draw_depth_msaa || !s_write_depth_msaa ||
            !s_msaa_seed || !s_msaa_seed_depth) {
            fprintf(stderr, "psxrecomp: Metal %dx MSAA unavailable; falling back to 1x\n",
                    s_msaa_requested);
            s_msaa_requested = 1;
        }
    }
    MTLDepthStencilDescriptor *ds = [MTLDepthStencilDescriptor new];
    ds.depthCompareFunction = MTLCompareFunctionAlways;
    s_no_depth_test = [s_device newDepthStencilStateWithDescriptor:ds];
    ds.depthCompareFunction = MTLCompareFunctionLessEqual;
    s_test_depth = [s_device newDepthStencilStateWithDescriptor:ds];
    ds.depthWriteEnabled = YES;
    s_store_depth = [s_device newDepthStencilStateWithDescriptor:ds];
    s_queue = [s_device newCommandQueue];
    s_hd_empty = [s_device newTextureWithDescriptor:
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                            width:1 height:1 mipmapped:NO]];
    ok = s_fill && s_upload && s_gather && s_scatter && s_export && s_pack && s_export_present &&
         s_resolve_present && s_fxaa_present && s_wide_fill && s_wide_feedback && s_wide_center &&
         s_wide_resample && s_draw && s_draw_depth && s_write_depth && s_no_depth_test && s_test_depth &&
         s_store_depth && s_queue && s_hd_empty;
    return ok;
}

static id<MTLTexture> image(int scale, MTLTextureUsage usage) {
    MTLTextureDescriptor *d =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:(NSUInteger)VRAM_W * scale
                                                          height:(NSUInteger)VRAM_H * scale
                                                       mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.usage = usage;
    return [s_device newTextureWithDescriptor:d];
}

/* (Re)allocates the surfaces at s_scale and loads them from the CPU mirror. */
static int allocate(void) {
    const MTLTextureUsage rw = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite |
                               MTLTextureUsageRenderTarget;
    s_hr = image(s_scale, rw);
    s_scratch = image(s_scale, rw);
    s_hr_msaa = nil;
    s_msaa_dirty = 0;
    if (s_msaa_requested > 1 && s_scale > 1) {
        MTLTextureDescriptor *md =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:(NSUInteger)VRAM_W * s_scale
                                                              height:(NSUInteger)VRAM_H * s_scale
                                                           mipmapped:NO];
        md.textureType = MTLTextureType2DMultisample;
        md.sampleCount = (NSUInteger)s_msaa_requested;
        md.storageMode = MTLStorageModePrivate;
        md.usage = MTLTextureUsageRenderTarget;
        s_hr_msaa = [s_device newTextureWithDescriptor:md];
        s_msaa_dirty = s_hr_msaa != nil;
    }
    s_depth = nil;
    s_depth_alloc_failed = s_depth_used = 0;
    s_depth_needs_clear = 1;
    s_depth_clear_reason = DCLR_CONFIG;
    const NSUInteger words = (NSUInteger)VRAM_W * VRAM_H * sizeof(uint16_t);
    s_raw = [s_device newBufferWithLength:words options:MTLResourceStorageModeShared];
    s_raw_scratch = [s_device newBufferWithLength:words options:MTLResourceStorageModeShared];
    s_staging = [s_device newBufferWithLength:STAGING_BYTES options:MTLResourceStorageModeShared];
    s_ready = s_hr && s_scratch && s_raw && s_raw_scratch && s_staging;
    return s_ready;
}

static id<MTLCommandBuffer> command(void) {
    if (!s_command) s_command = [s_queue commandBuffer];
    return s_command;
}

static void wide_flush(void);
static void wide_free_all(void);

static id<MTLComputeCommandEncoder> compute(void) {
    if (s_render) {
        [s_render endEncoding];
        s_render = nil;
    }
    wide_flush();   /* queued mirrors sample s_raw as it was when they were drawn */
    if (!s_encoder)
        s_encoder = [command() computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
    return s_encoder;
}

static void mark_stale(int y, int h);
static void upload_native_rows(int y, int h);
static void dispatch_on(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p,
                        const MetalOp *op, NSUInteger w, NSUInteger h);

/* Brings s_raw up to date with what primitives drew. */
static void pack_drawn(void) {
    if (!s_drawn) return;
    s_drawn = 0;
    if (s_field_pack) {
        upload_native_rows(s_drawn_y0, s_drawn_y1 - s_drawn_y0 + 1);
        return;
    }
    MetalOp op = {0};
    op.x = s_drawn_x0;
    op.y = s_drawn_y0;
    op.w = s_drawn_x1 - s_drawn_x0 + 1;
    op.h = s_drawn_y1 - s_drawn_y0 + 1;
    op.scale = (uint32_t)s_scale;
    id<MTLComputeCommandEncoder> e = compute();
    [e setTexture:s_hr atIndex:0];
    [e setBuffer:s_raw offset:0 atIndex:0];
    dispatch_on(e, s_pack, &op, (NSUInteger)op.w, (NSUInteger)op.h);
    mark_stale(op.y, op.h);
}

/* The compute encoder, with native VRAM current. */
static id<MTLComputeCommandEncoder> encoder(void) {
    pack_drawn();
    return compute();
}

static void depth_before_triangle(void) {
    const float avg = (s_sz[0] + s_sz[1] + s_sz[2]) * (1.0f / 3.0f);
    if (s_depth_used && s_depth_threshold > 0.0f && avg - s_depth_last_avg >= s_depth_threshold)
        depth_request_clear(DCLR_THRESHOLD);
    s_depth_last_avg = avg;
    if (s_depth_needs_clear && s_render) {
        [s_render endEncoding];
        s_render = nil;
    }
    s_depth_used = 1;
}

static int depth_for_triangle(int semi, int projected) {
    if (!s_pgxp_depth || !projected || semi >= 0 ||
        fminf(s_sz[0], fminf(s_sz[1], s_sz[2])) < s_depth_near)
        return 0;
    if (!s_depth && !s_depth_alloc_failed) {
        MTLTextureDescriptor *d = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
            width:s_hr.width height:s_hr.height mipmapped:NO];
        if (msaa_samples() > 1) {
            d.textureType = MTLTextureType2DMultisample;
            d.sampleCount = (NSUInteger)msaa_samples();
        }
        d.storageMode = MTLStorageModePrivate;
        d.usage = MTLTextureUsageRenderTarget;
        s_depth = [s_device newTextureWithDescriptor:d];
        if (!s_depth) {
            s_depth_alloc_failed = 1;
            fprintf(stderr, "psxrecomp: Metal PGXP depth unavailable at %dx\n", s_scale);
        }
    }
    return s_depth != nil;
}

static id<MTLRenderCommandEncoder> render(int depth_tested) {
    if (!s_render) {
        if (s_encoder) {
            [s_encoder endEncoding];
            s_encoder = nil;
        }
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        const int use_msaa = msaa_samples() > 1;
        const int need_seed = use_msaa && s_msaa_dirty;
        if (use_msaa) {
            pass.colorAttachments[0].texture = s_hr_msaa;
            pass.colorAttachments[0].resolveTexture = s_hr;
            pass.colorAttachments[0].loadAction = need_seed ? MTLLoadActionDontCare : MTLLoadActionLoad;
            pass.colorAttachments[0].storeAction = MTLStoreActionStoreAndMultisampleResolve;
        } else {
            pass.colorAttachments[0].texture = s_hr;
            pass.colorAttachments[0].loadAction = MTLLoadActionLoad;
            pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        }
        s_render_has_depth = s_pgxp_depth && s_depth && (depth_tested || !s_depth_needs_clear);
        if (s_render_has_depth) {
            pass.depthAttachment.texture = s_depth;
            pass.depthAttachment.loadAction = depth_tested && s_depth_needs_clear
                ? MTLLoadActionClear : MTLLoadActionLoad;
            pass.depthAttachment.clearDepth = 1.0;
            pass.depthAttachment.storeAction = MTLStoreActionStore;
            if (depth_tested && s_depth_needs_clear) {
                s_depth_needs_clear = 0;
                s_depth_clears[s_depth_clear_reason]++;
            }
        }
        s_render = [command() renderCommandEncoderWithDescriptor:pass];
        if (need_seed) {
            [s_render setViewport:(MTLViewport){0, 0, s_hr.width, s_hr.height, 0, 1}];
            [s_render setScissorRect:(MTLScissorRect){0, 0, s_hr.width, s_hr.height}];
            [s_render setRenderPipelineState:s_render_has_depth ? s_msaa_seed_depth : s_msaa_seed];
            if (s_render_has_depth) [s_render setDepthStencilState:s_no_depth_test];
            [s_render setFragmentTexture:s_hr atIndex:0];
            [s_render drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            s_msaa_dirty = 0;
        }
        [s_render setFragmentBuffer:s_raw offset:0 atIndex:0];
    }
    return s_render;
}

typedef enum {
    MetalFinishExplicit, MetalFinishReadPixel, MetalFinishReadTransfer,
    MetalFinishWritePixel, MetalFinishWriteTransfer, MetalFinishResize,
    MetalFinishStaging, MetalFinishCpuDisplay, MetalFinishDirectDisplay,
    MetalFinishExportDisplay,
} MetalFinishReason;

static id<MTLCommandBuffer> close_command(void) {
    pack_drawn();
    if (s_render) {
        [s_render endEncoding];
        s_render = nil;
    }
    if (s_encoder) {
        [s_encoder endEncoding];
        s_encoder = nil;
    }
    wide_flush();
    id<MTLCommandBuffer> closed = s_command;
    s_command = nil;
    s_upload_after_draws = 0;
    return closed;
}

/* Start work that an upload would previously have waited on. The staging
 * allocation remains reserved until finish_for waits for the ordered queue. */
void metal_renderer_submit_uploads(void) {
    if (!s_upload_after_draws || s_submitted) return;
    s_submitted = close_command();
    [s_submitted commit];
}

/* Submits queued work and waits for it. */
static void finish_for(MetalFinishReason reason) {
    id<MTLCommandBuffer> pending = close_command();
    id<MTLCommandBuffer> last = pending ?: s_submitted;
    if (!last) return;
    static PsxMetalTimingStream wait_stream;
    const uint64_t wait_begin = psx_metal_timing_begin(&wait_stream, "renderer-command-wait");
    [pending commit];
    [last waitUntilCompleted];
    if (wait_begin) {
        const uint64_t wait_end = psx_metal_timing_now();
        const uint64_t gpu_start = (uint64_t)(last.GPUStartTime * 1e9);
        const uint64_t gpu_end = (uint64_t)(last.GPUEndTime * 1e9);
        psx_metal_timing_record(&wait_stream, wait_begin, wait_end, gpu_start, gpu_end);
        static PsxMetalTimingStream reason_stream;
        const uint64_t reason_stamp = psx_metal_timing_begin(&reason_stream, "renderer-wait-reason");
        psx_metal_timing_record(&reason_stream, reason_stamp, reason_stamp, reason, wait_begin);
    }
    if (last.status != MTLCommandBufferStatusCompleted ||
        (s_submitted && s_submitted.status != MTLCommandBufferStatusCompleted))
        psx_fatal_halt("Metal renderer: a command buffer failed");
    s_submitted = nil;
    s_staging_used = 0;
}

void metal_renderer_finish(void) { finish_for(MetalFinishExplicit); }

static void dispatch_on(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p,
                        const MetalOp *op, NSUInteger w, NSUInteger h) {
    if (!w || !h) return;
    [e setComputePipelineState:p];
    [e setBytes:op length:sizeof *op atIndex:1];
    const NSUInteger tw = p.threadExecutionWidth;
    const NSUInteger th = p.maxTotalThreadsPerThreadgroup / tw;
    [e dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(tw, th, 1)];
}

/* Dispatches on the compute encoder the caller just took with encoder(). */
static void dispatch(id<MTLComputePipelineState> p, const MetalOp *op, NSUInteger w, NSUInteger h) {
    dispatch_on(s_encoder, p, op, w, h);
}

/* GPU wrote native rows y .. y+h-1 (wrapping); the CPU mirror lacks them. */
static void mark_stale(int y, int h) {
    if (s_field_pack) return;
    s_cpu_stale = 1;
    if (h >= VRAM_H) { s_stale_y0 = 0; s_stale_y1 = VRAM_H - 1; return; }
    y &= VRAM_H - 1;
    if (y + h > VRAM_H) { s_stale_y0 = 0; s_stale_y1 = VRAM_H - 1; return; }
    if (y < s_stale_y0) s_stale_y0 = y;
    if (y + h - 1 > s_stale_y1) s_stale_y1 = y + h - 1;
}

/* Brings the CPU mirror up to date with the GPU's native VRAM. */
static void ensure_cpu(MetalFinishReason reason) {
    if (!s_ready || s_field_pack) return;
    finish_for(reason);
    if (!s_cpu_stale) return;
    const uint16_t *raw = s_raw.contents;
    memcpy(s_vram + (size_t)s_stale_y0 * VRAM_W, raw + (size_t)s_stale_y0 * VRAM_W,
           (size_t)(s_stale_y1 - s_stale_y0 + 1) * VRAM_W * sizeof(uint16_t));
    s_cpu_stale = 0;
    s_stale_y0 = VRAM_H;
    s_stale_y1 = -1;
}

/* Stage the CPU-authoritative draw results before a GPU texture read.
 * Pending wide draws still see the previous ordered native buffer. */
static void upload_native_rows(int y, int h) {
    const NSUInteger offset = (NSUInteger)y * VRAM_W * sizeof(uint16_t);
    const NSUInteger size = (NSUInteger)h * VRAM_W * sizeof(uint16_t);
    if (s_staging_used + size > STAGING_BYTES) finish_for(MetalFinishStaging);
    memcpy((uint8_t *)s_staging.contents + s_staging_used, s_vram + y * VRAM_W, size);
    id<MTLComputeCommandEncoder> pending = compute();
    [pending endEncoding];
    s_encoder = nil;
    id<MTLBlitCommandEncoder> e = [command() blitCommandEncoder];
    [e copyFromBuffer:s_staging sourceOffset:s_staging_used
             toBuffer:s_raw destinationOffset:offset size:size];
    [e endEncoding];
    s_staging_used += (uint32_t)size;
}

/* Queues w x h pixels for the GPU at (x, y), wrapping. */
static void queue_upload(int x, int y, int w, int h, const uint16_t *data) {
    if (!s_ready || w <= 0 || h <= 0) return;
    const size_t bytes = (size_t)w * h * sizeof(uint16_t);
    if (bytes > STAGING_BYTES) psx_fatal_halt("Metal renderer: upload larger than staging");
    pack_drawn();
    if (s_staging_used + bytes > STAGING_BYTES) finish_for(MetalFinishStaging);
    memcpy((uint8_t *)s_staging.contents + s_staging_used, data, bytes);
    MetalOp op = {0};
    op.x = x & (VRAM_W - 1);
    op.y = y & (VRAM_H - 1);
    op.w = w;
    op.h = h;
    op.scale = (uint32_t)s_scale;
    op.offset = s_staging_used / sizeof(uint16_t);
    s_staging_used += (uint32_t)((bytes + 3u) & ~3u);
    id<MTLComputeCommandEncoder> e = encoder();
    [e setTexture:s_hr atIndex:0];
    [e setBuffer:s_raw offset:0 atIndex:0];
    [e setBuffer:s_staging offset:0 atIndex:2];
    dispatch(s_upload, &op, (NSUInteger)w * s_scale, (NSUInteger)h * s_scale);
    s_msaa_dirty = 1;
}

/* ---- GpuRenderBackend --------------------------------------------------- */

static void mb_set_scale(int scale) {
    if (scale < 1) scale = 1;
    if (scale > MAX_SCALE) scale = MAX_SCALE;
    if (scale == s_scale && s_ready) return;
    s_scale = scale;
    if (s_vram && device_ready()) {
        if (s_field_pack) finish_for(MetalFinishResize);
        else ensure_cpu(MetalFinishResize);
        wide_free_all();   /* gpu.c targets them again at the new scale */
        if (!allocate()) psx_fatal_halt("Metal renderer: surfaces did not allocate");
        queue_upload(0, 0, VRAM_W, VRAM_H, s_vram);
        memcpy(s_raw.contents, s_vram, (size_t)VRAM_W * VRAM_H * sizeof(uint16_t));
    }
}

static void mb_init(uint16_t *vram) {
    if (s_ready) metal_renderer_finish();
    s_vram = vram;
    sw_renderer_init(vram);   /* the CPU mirror's transfers and reads, at 1x */
    const char *fields = getenv("FF7_SYW_FIELD_PACK");
    static int field_pack_logged;
    s_field_pack = fields && *fields && gpu_hd_textures_replacements_enabled();
    if (s_field_pack && !field_pack_logged) {
        fprintf(stdout, "psxrecomp: Metal SYW field backgrounds active\n");
        field_pack_logged = 1;
    }
    sw_set_faithful_authority(s_field_pack);
    /* Draw state starts as sw_renderer_init leaves it. */
    s_mask_set = s_mask_check = 0;
    s_semi_en = s_semi_mode = 0;
    s_mod_r = s_mod_g = s_mod_b = 128;
    s_mod_raw = 0;
    s_twin = 0;
    s_dither_bit = 0;
    /* GP1 reset resets draw state, but filtering is a host preference. */
    sw_set_texture_filter(s_tex_filter != 0);
    s_precise_valid = s_perspective_valid = s_depth_valid = 0;
    s_drawn = s_upload_open = 0;
    s_depth24 = 0;
    reset_movie_band();
    s_cpu_stale = 0;
    s_stale_y0 = VRAM_H;
    s_stale_y1 = -1;
    sw_get_draw_area(&s_clip[0], &s_clip[1], &s_clip[2], &s_clip[3]);
    s_ready = 0;
    wide_free_all();
    if (!device_ready() || !allocate()) psx_fatal_halt("Metal renderer: initialization failed");
    memcpy(s_raw.contents, vram, (size_t)VRAM_W * VRAM_H * sizeof(uint16_t));
    queue_upload(0, 0, VRAM_W, VRAM_H, vram);
}

static int mb_scale(void) { return s_scale; }

/* [video] texture_filtering, as the OpenGL backend keeps it: 0 nearest,
 * 1 bilinear, 2 stable world, 3 xBR (s_tex_filter). */
static void mb_set_texture_filter(int filter) {
    s_tex_filter = filter >= 0 && filter <= 3 ? filter : 0;
    sw_set_texture_filter(filter != 0);
}
static int mb_texture_filter(void) { return s_tex_filter; }
static void mb_set_semi(int enabled, int mode) {
    s_semi_en = enabled ? 1 : 0;
    s_semi_mode = mode & 3;
    sw_set_semi_transparency(enabled, mode);
}
static void mb_set_mask_bits(int set_bit, int check_bit) {
    s_mask_set = set_bit;
    s_mask_check = check_bit;
    sw_set_mask_bits(set_bit, check_bit);
}
static void mb_set_texture_window(uint32_t raw) {
    s_twin = raw & 0xFFFFFu;
    sw_set_texture_window(raw);
}
static void mb_set_precise_triangle(int enabled, int32_t x0, int32_t y0,
                                    int32_t x1, int32_t y1, int32_t x2, int32_t y2) {
    s_precise_valid = enabled != 0;
    if (!s_precise_valid) return;
    const int32_t x[] = {x0, x1, x2}, y[] = {y0, y1, y2};
    for (int i = 0; i < 3; i++) {
        s_precise[i][0] = (float)x[i] / 65536.0f;
        s_precise[i][1] = (float)y[i] / 65536.0f;
    }
}

static void mb_set_perspective_triangle(int enabled, float q0, float q1, float q2) {
    s_perspective_valid = enabled && q0 > 0.0f && q1 > 0.0f && q2 > 0.0f;
    s_perspective_q[0] = q0;
    s_perspective_q[1] = q1;
    s_perspective_q[2] = q2;
}

static void mb_set_depth_triangle(int enabled, float z0, float z1, float z2) {
    s_depth_valid = enabled && z0 > 0.0f && z1 > 0.0f && z2 > 0.0f;
    s_sz[0] = z0;
    s_sz[1] = z1;
    s_sz[2] = z2;
}

static void consume_triangle(void) {
    s_precise_valid = s_perspective_valid = s_depth_valid = 0;
}

static void mb_set_dither(int enabled) { s_dither_bit = enabled ? 1 : 0; }
static void mb_set_color_modulation(int r, int g, int b, int raw) {
    s_mod_r = r;
    s_mod_g = g;
    s_mod_b = b;
    s_mod_raw = raw ? 1 : 0;
    sw_set_color_modulation(r, g, b, raw);
}

static void mb_fill_rect(int x, int y, int w, int h, uint16_t color) {
    depth_request_clear(DCLR_FILL);
    if (!s_ready || w <= 0 || h <= 0) return;
    MetalOp op = {0};
    op.x = x & (VRAM_W - 1);
    op.y = y & (VRAM_H - 1);
    op.w = w;
    op.h = h;
    op.color = color;
    op.scale = (uint32_t)s_scale;
    id<MTLComputeCommandEncoder> e = encoder();
    [e setTexture:s_hr atIndex:0];
    [e setBuffer:s_raw offset:0 atIndex:0];
    dispatch(s_fill, &op, (NSUInteger)w * s_scale, (NSUInteger)h * s_scale);
    s_msaa_dirty = 1;
    if (s_field_pack) sw_fill_rect(x, y, w, h, color);
    mark_stale(op.y, h);
    gpu_vram_dirty_mark_rect(op.x, op.y, w, h);
}

/* Whether wrapped intervals [a, a+n) and [b, b+m) of a size-mod axis meet. */
static int spans_meet(int a, int n, int b, int m, int mod) {
    if (n >= mod || m >= mod) return 1;
    a &= mod - 1;
    b &= mod - 1;
    for (int k = -1; k <= 1; ++k) {
        const int bb = b + k * mod;
        if (a < bb + m && bb < a + n) return 1;
    }
    return 0;
}

static void copy_rows(const MetalOp *base, int row0, int rows) {
    MetalOp op = *base;
    op.row0 = row0;
    op.rows = rows;
    id<MTLComputeCommandEncoder> e = encoder();
    [e setBuffer:s_raw offset:0 atIndex:0];
    [e setBuffer:s_raw_scratch offset:0 atIndex:2];
    [e setTexture:s_hr atIndex:0];
    [e setTexture:s_scratch atIndex:1];
    dispatch(s_gather, &op, (NSUInteger)op.w * s_scale, (NSUInteger)rows * s_scale);
    dispatch(s_scatter, &op, (NSUInteger)op.w * s_scale, (NSUInteger)rows * s_scale);
    s_msaa_dirty = 1;
}

static void mb_copy_rect(int src_x, int src_y, int dst_x, int dst_y, int w, int h) {
    if (!s_ready || w <= 0 || h <= 0) return;
    if (w > VRAM_W) w = VRAM_W;   /* sw_copy_rect's row buffer holds one VRAM row */
    MetalOp op = {0};
    op.sx = src_x & (VRAM_W - 1);
    op.sy = src_y & (VRAM_H - 1);
    op.x = dst_x & (VRAM_W - 1);
    op.y = dst_y & (VRAM_H - 1);
    op.w = w;
    op.h = h;
    op.scale = (uint32_t)s_scale;
    op.flags = (s_mask_check ? 1u : 0u) | (s_mask_set ? 2u : 0u);
    if (spans_meet(op.sx, w, op.x, w, VRAM_W) && spans_meet(op.sy, h, op.y, h, VRAM_H)) {
        for (int row = 0; row < h; ++row) copy_rows(&op, row, 1);
    } else {
        for (int row = 0; row < h; row += VRAM_H) copy_rows(&op, row, h - row < VRAM_H ? h - row : VRAM_H);
    }
    if (s_field_pack) sw_copy_rect(src_x, src_y, dst_x, dst_y, w, h);
    mark_stale(op.y, h);
    for (int row = 0; row < h && row < VRAM_H; ++row)
        gpu_vram_dirty_mark_row((uint32_t)((op.y + row) & (VRAM_H - 1)));
}

/* ---- Primitives ----------------------------------------------------------
 * As gpu_gl_renderer.c draws them: triangles in native VRAM coordinates,
 * shifted by half an internal pixel less 1/64 (see its u_shift comment),
 * colours in the k*8/255 basis, textures sampled from native VRAM with the
 * shared gpu_uv.h centre-sampling model. Blending, the mask check and the
 * mask bit happen in the fragment shader against the destination pixel. */

#include "gpu_uv.h"
#include "pgxp_seam.h"

typedef struct {
    float pos[2], uv[2];
    float col[4];
    uint32_t flags, page, clut, twin;
    int32_t lim[4];
    float sz;
    uint32_t padding[3];
} MetalVtx;
_Static_assert(sizeof(MetalVtx) == 80, "Metal vertex array stride");

typedef struct {
    float shift;
    uint32_t scale, dither, depth_only;
    float zbias;
    float xoff, xhalf, xscale, xcenter;   /* native-wide mirror; canonical 0, 512, 1, 0 */
    int32_t hd_mode;
    float hd_u, hd_v, hd_w, hd_h;
} MetalU;
_Static_assert(sizeof(MetalU) == 56, "Metal draw uniforms");

enum {
    VF_TEXTURED = 1u, VF_SKIP_MODULATION = 2u, VF_DITHER = 16u, VF_SET_MASK = 256u, VF_CHECK_MASK = 512u,
    VF_PERSPECTIVE = 4096u, VF_PERSPECTIVE_COLOUR = 8192u
};

static int semi_code(void) { return s_semi_en ? s_semi_mode : -1; }

/* Flags shared by every vertex of a primitive. */
static uint32_t prim_flags(int semi, int dither) {
    uint32_t f = 0;
    if (semi >= 0) f |= (uint32_t)((semi & 3) + 1) << 5;
    if (dither && s_dither_mode && s_dither_bit) f |= VF_DITHER;
    if (s_mask_set) f |= VF_SET_MASK;
    if (s_mask_check) f |= VF_CHECK_MASK;
    return f;
}

static int rects_meet(int ax0, int ay0, int ax1, int ay1, int bx0, int by0, int bx1, int by1) {
    return ax0 <= bx1 && bx0 <= ax1 && ay0 <= by1 && by0 <= ay1;
}

/* Native VRAM a textured primitive reads must include what earlier
 * primitives drew there: pack first when the page or CLUT row meets it. */
static void pack_if_sampling(int base_x, int base_y, int depth, int cx, int cy) {
    if (!s_drawn) return;
    const int width = depth == 0 ? 64 : depth == 1 ? 128 : 256;
    const int x0 = s_drawn_x0, y0 = s_drawn_y0, x1 = s_drawn_x1, y1 = s_drawn_y1;
    int hit = rects_meet(base_x, base_y, base_x + width - 1, base_y + 255, x0, y0, x1, y1);
    if (base_x + width > VRAM_W)   /* the page wraps past column 1023 */
        hit |= rects_meet(0, base_y, base_x + width - VRAM_W - 1, base_y + 255, x0, y0, x1, y1);
    if (depth < 2) {
        const int entries = depth == 0 ? 16 : 256;
        hit |= rects_meet(cx, cy, cx + entries - 1, cy, x0, y0, x1, y1);
        if (cx + entries > VRAM_W)
            hit |= rects_meet(0, cy, cx + entries - VRAM_W - 1, cy, x0, y0, x1, y1);
    }
    if (hit) pack_drawn();
}

static void color5(uint16_t c, float *out) {
    out[0] = (float)((c & 0x1F) << 3) / 255.0f;
    out[1] = (float)(((c >> 5) & 0x1F) << 3) / 255.0f;
    out[2] = (float)(((c >> 10) & 0x1F) << 3) / 255.0f;
    out[3] = 1.0f;
}

/* ---- Native-wide compositor ----------------------------------------------
 * As gpu_sw_renderer.c and gpu_gl_renderer.c: canonical VRAM (s_hr) stays
 * faithful, and each primitive drawn into a display buffer is drawn again into
 * that buffer's wide surface, keyed by its VRAM x origin, at local x =
 * vram_x - base_x + offset + view shift. A surface is g_wide_w * S by 512 * S
 * with rows unshifted. Rows clip to the draw area; columns clip only to the
 * surface less the view padding, so geometry the widened projection places
 * outside the 4:3 frame reaches the margins. As OpenGL's fast path does, a
 * primitive entirely inside the 4:3 frame is not mirrored while the centre is
 * canonical, and presenting copies the canonical frame into the centre.
 *
 * Mirrors are queued and drawn in one render pass per surface before the next
 * compute work (which may write the s_raw they sample), a surface operation
 * or a submit. Primitives keep their order without switching render targets
 * for each one. Mirrors take no PGXP depth test; with the fast path the
 * centre comes from the depth-tested canonical frame. */
enum { WIDE_MAX_SURF = 4, WIDE_MAX_DIM = 16384 };
static id<MTLTexture> s_wide_tex[WIDE_MAX_SURF];
static int s_wide_base[WIDE_MAX_SURF] = {-1, -1, -1, -1};
static int s_wide_w, s_wide_off;           /* native px; s_wide_w 0 = off */
static int s_wide_cur = -1, s_wide_cur_base;
static int s_view_enabled, s_view_shift, s_view_pad_left, s_view_pad_right;
static int s_wide_clip_on, s_wide_clip_x0, s_wide_clip_x1;   /* VRAM columns */
static int s_wide_suppress;                /* a full-frame overlay draws its own pass */
static int s_wide_refused_logged;

typedef struct {
    int surf, n, line;
    MTLScissorRect sc;
    MetalU u;
    __unsafe_unretained id<MTLTexture> replacement;
    MetalVtx v[6];
} WideDraw;
static WideDraw *s_wq;
static int s_wq_n, s_wq_cap;

/* Immutable image uploads. Eviction drains queued wide draws that borrow
 * the cache reference. Encoded command buffers retain their own textures. */
enum { HD_CACHE_COUNT = 48, HD_CACHE_BYTES = 96 * 1024 * 1024 };
static id<MTLTexture> s_hd_texture[HD_CACHE_COUNT];
static uint64_t s_hd_key[HD_CACHE_COUNT], s_hd_age[HD_CACHE_COUNT], s_hd_clock, s_hd_generation;
static NSUInteger s_hd_bytes;
static NSUInteger s_hd_size[HD_CACHE_COUNT];
static id<MTLTexture> s_hd_draw;
static GpuHdTextureImage s_hd_image;

static void bind_hd(id<MTLRenderCommandEncoder> e, const MetalU *u, id<MTLTexture> replacement) {
    [e setFragmentTexture:replacement ?: s_hd_empty atIndex:0];
    [e setFragmentBytes:u length:sizeof *u atIndex:1];
}

static void set_hd_uniforms(MetalU *u) {
    if (!s_hd_draw) return;
    u->hd_mode = s_hd_image.alpha_mode;
    u->hd_u = (float)s_hd_image.origin_u;
    u->hd_v = (float)s_hd_image.origin_v;
    u->hd_w = (float)s_hd_image.source_width;
    u->hd_h = (float)s_hd_image.source_height;
}

static id<MTLTexture> hd_texture(const GpuHdTextureImage *image) {
    if (!image->rgba || !image->width || !image->height ||
        image->width > 16384 || image->height > 16384) return nil;
    NSUInteger bytes = 0;
    for (NSUInteger w = image->width, h = image->height;; w = MAX(1, w / 2), h = MAX(1, h / 2)) {
        bytes += w * h * 4;
        if (w == 1 && h == 1) break;
    }
    if (bytes > HD_CACHE_BYTES) return nil;
    if (s_hd_generation != image->generation) {
        wide_flush();
        for (int i = 0; i < HD_CACHE_COUNT; ++i) s_hd_texture[i] = nil;
        s_hd_bytes = 0;
        s_hd_generation = image->generation;
    }
    for (int i = 0; i < HD_CACHE_COUNT; ++i) {
        if (s_hd_texture[i] && s_hd_key[i] == image->cache_key) {
            s_hd_age[i] = ++s_hd_clock;
            return s_hd_texture[i];
        }
    }
    int slot = -1;
    while (slot < 0) {
        int oldest = -1;
        for (int i = 0; i < HD_CACHE_COUNT; ++i) {
            if (!s_hd_texture[i]) {
                if (s_hd_bytes + bytes <= HD_CACHE_BYTES) { slot = i; break; }
            } else if (oldest < 0 || s_hd_age[i] < s_hd_age[oldest]) {
                oldest = i;
            }
        }
        if (slot >= 0) break;
        wide_flush();
        s_hd_bytes -= s_hd_size[oldest];
        s_hd_texture[oldest] = nil;
    }
    id<MTLTexture> texture = [s_device newTextureWithDescriptor:
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                            width:image->width height:image->height mipmapped:YES]];
    if (!texture) return nil;
    [texture replaceRegion:MTLRegionMake2D(0, 0, image->width, image->height)
               mipmapLevel:0 withBytes:image->rgba bytesPerRow:image->stride];
    if (texture.mipmapLevelCount > 1) {
        // The new texture is independent of commands in the current frame.
        // Submit its mip chain first so every draw on the queue sees it ready.
        id<MTLCommandBuffer> upload = [s_queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [upload blitCommandEncoder];
        [blit generateMipmapsForTexture:texture];
        [blit endEncoding];
        [upload commit];
    }
    s_hd_texture[slot] = texture;
    s_hd_size[slot] = bytes;
    s_hd_bytes += bytes;
    s_hd_key[slot] = image->cache_key;
    s_hd_age[slot] = ++s_hd_clock;
    return texture;
}

extern int g_ws_bd_stretch_on, g_ws_bd_stretch_pct, g_ws_bd_phase_mode, g_ws_bd_phase_thresh;
extern int g_ws_tex_edge_pct;
extern int psx_ws_prim_in_backdrop(void);
extern int psx_ws_prim_is_tagged(void);
extern int gpu_ws_nw_flat_backdrop_enabled(void);
extern int gpu_ws_netplay_local_viewport_width(void);
extern int gpu_ws_background_requires_full_composite(void);
extern int gpu_ws_full_height_rows(int x0, int y0, int x1, int y1, int *row0, int *row1);

static void wide_flush(void) {
    if (!s_wq_n) return;
    if (s_render) {
        [s_render endEncoding];
        s_render = nil;
    }
    if (s_encoder) {
        [s_encoder endEncoding];
        s_encoder = nil;
    }
    for (int i = 0; i < s_wq_n;) {
        const int surf = s_wq[i].surf;
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = s_wide_tex[surf];
        pass.colorAttachments[0].loadAction = MTLLoadActionLoad;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> e = [command() renderCommandEncoderWithDescriptor:pass];
        [e setRenderPipelineState:s_draw];
        [e setFragmentBuffer:s_raw offset:0 atIndex:0];
        for (; i < s_wq_n && s_wq[i].surf == surf; ++i) {
            const WideDraw *d = &s_wq[i];
            [e setScissorRect:d->sc];
            [e setVertexBytes:d->v length:(NSUInteger)d->n * sizeof d->v[0] atIndex:0];
            [e setVertexBytes:&d->u length:sizeof d->u atIndex:1];
            bind_hd(e, &d->u, d->replacement);
            [e drawPrimitives:d->line ? MTLPrimitiveTypeLine : MTLPrimitiveTypeTriangle
                  vertexStart:0 vertexCount:(NSUInteger)d->n];
        }
        [e endEncoding];
    }
    s_wq_n = 0;
}

static void wide_free_all(void) {
    s_wq_n = 0;   /* their surfaces go too */
    for (int i = 0; i < WIDE_MAX_SURF; ++i) {
        s_wide_tex[i] = nil;
        s_wide_base[i] = -1;
    }
    s_wide_cur = -1;
}

/* Fills a rect of surface pixels, in order with queued work. */
static void wide_fill(int surf, int x, int y, int w, int h, uint16_t color) {
    if (w <= 0 || h <= 0) return;
    MetalOp op = {0};
    op.x = x;
    op.y = y;
    op.w = w;
    op.h = h;
    op.color = color;
    id<MTLComputeCommandEncoder> e = compute();
    [e setTexture:s_wide_tex[surf] atIndex:0];
    dispatch_on(e, s_wide_fill, &op, (NSUInteger)w, (NSUInteger)h);
}

/* The surface for base_x, allocating it (cleared to black) when allowed. */
static int wide_surface(int base_x, int allocate) {
    if (!s_ready || s_wide_w <= 0) return -1;
    for (int i = 0; i < WIDE_MAX_SURF; ++i)
        if (s_wide_tex[i] && s_wide_base[i] == base_x) return i;
    if (!allocate) return -1;
    const int W = s_wide_w * s_scale, H = VRAM_H * s_scale;
    if (W > WIDE_MAX_DIM || H > WIDE_MAX_DIM) {
        if (!s_wide_refused_logged) {
            fprintf(stdout, "psxrecomp: Metal native-wide surface %dx%d at %dx exceeds the "
                    "GPU limit %d; presenting 4:3\n", W, H, s_scale, WIDE_MAX_DIM);
            s_wide_refused_logged = 1;
        }
        return -1;
    }
    for (int i = 0; i < WIDE_MAX_SURF; ++i) {
        if (s_wide_tex[i]) continue;
        MTLTextureDescriptor *d =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:(NSUInteger)W
                                                              height:(NSUInteger)H
                                                           mipmapped:NO];
        d.storageMode = MTLStorageModePrivate;
        d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite |
                  MTLTextureUsageRenderTarget;
        s_wide_tex[i] = [s_device newTextureWithDescriptor:d];
        if (!s_wide_tex[i]) return -1;
        s_wide_base[i] = base_x;
        wide_fill(i, 0, 0, W, H, 0);
        return i;
    }
    return -1;   /* more display buffers than WIDE_MAX_SURF */
}

static int wide_dx(void) { return s_wide_off + s_view_shift - s_wide_cur_base; }

/* Whether the centre columns [off, off + native_w) are the canonical frame,
 * unshifted (gpu_gl_renderer.c wide_center_is_canonical). */
static int wide_center_is_canonical(void) {
    static int fast = -1;
    if (fast < 0) {
        const char *e = getenv("PSX_METAL_WIDE_FAST");
        fast = !(e && strcmp(e, "0") == 0);
    }
    return fast && gpu_ws_netplay_local_viewport_width() <= 0 &&
           !gpu_ws_background_requires_full_composite() && !s_view_enabled;
}

/* gpu_gl_renderer.c bd_prim_gate: whether the 2D backdrop stretch applies.
 * kind: 0 flat or Gouraud triangle, 1 textured, 2 line. b: native bounds. */
static int wide_gate(int kind, const int b[4]) {
    if (s_wide_cur < 0 || s_wide_w <= 0 || !g_ws_bd_stretch_on) return 0;
    if (kind == 2) return 0;
    if (kind == 0 && gpu_ws_nw_flat_backdrop_enabled()) return 1;
    if (g_ws_bd_phase_mode != 0) return psx_ws_prim_in_backdrop();
    const int native_w = s_wide_w - 2 * s_wide_off;
    if (native_w <= 0 || psx_ws_prim_is_tagged()) return 0;
    if (b[0] < s_wide_cur_base - g_ws_bd_phase_thresh) return 0;
    if (b[2] > s_wide_cur_base + native_w + g_ws_bd_phase_thresh) return 0;
    return 1;
}

/* gpu_gl_renderer.c wide_bd_scale. */
static void wide_bd_scale(int gate, float *out_scale, float *out_center) {
    float scale = 1.0f, center = 0.0f;
    const int native_w = s_wide_w - 2 * s_wide_off;
    if (gate && g_ws_bd_stretch_on && native_w > 0) {
        scale = g_ws_bd_stretch_pct > 0 ? (float)g_ws_bd_stretch_pct / 100.0f
                                        : (float)s_wide_w / (float)native_w;
        if (gate == 2)
            scale = -(g_ws_tex_edge_pct > 0 ? (float)g_ws_tex_edge_pct / 100.0f : scale);
        center = (float)s_wide_cur_base + (float)native_w / 2.0f;
    }
    *out_scale = scale;
    *out_center = center;
}

/* Draw-area rows clipped to VRAM, or 0 when empty. */
static int wide_rows(int *y0, int *y1) {
    *y0 = s_clip[1] < 0 ? 0 : s_clip[1];
    *y1 = s_clip[3] > VRAM_H - 1 ? VRAM_H - 1 : s_clip[3];
    /* A registered full-height viewport fills its whole display band. */
    int b0, b1;
    if (gpu_ws_full_height_rows(s_clip[0], s_clip[1], s_clip[2], s_clip[3], &b0, &b1)) {
        *y0 = b0;
        *y1 = b1 > VRAM_H - 1 ? VRAM_H - 1 : b1;
    }
    return *y0 <= *y1;
}

static WideDraw *wide_push(void) {
    if (s_wq_n == s_wq_cap) {
        const int cap = s_wq_cap ? s_wq_cap * 2 : 1024;
        WideDraw *grown = realloc(s_wq, (size_t)cap * sizeof *grown);
        if (!grown) return NULL;
        s_wq = grown;
        s_wq_cap = cap;
    }
    WideDraw *d = &s_wq[s_wq_n++];
    d->surf = s_wide_cur;
    return d;
}

/* Narrows surface columns [*x0, *x1) to a sub-rectangle draw area. */
static void wide_clip_columns(int *x0, int *x1) {
    if (!s_wide_clip_on) return;
    const int dx = wide_dx();
    if (*x0 < s_wide_clip_x0 + dx) *x0 = s_wide_clip_x0 + dx;
    if (*x1 > s_wide_clip_x1 + 1 + dx) *x1 = s_wide_clip_x1 + 1 + dx;
}

/* Queues the primitive's mirror into the current wide surface. */
static void wide_mirror(const MetalVtx *v, int n, int line, const int b[4], int kind) {
    if (s_wide_cur < 0 || s_wide_suppress || n > 6) return;
    const int W = s_wide_w, S = s_scale;
    const int gate = wide_gate(kind, b);
    if (gate == 0 && wide_center_is_canonical()) {
        const int native_w = W - 2 * s_wide_off;
        if (native_w > 0 && b[0] >= s_wide_cur_base && b[2] < s_wide_cur_base + native_w)
            return;   /* adds nothing to the margins */
    }
    int y0, y1;
    if (!wide_rows(&y0, &y1) || b[1] > y1 || b[3] < y0) return;
    int x0 = s_view_pad_left, x1 = W - s_view_pad_right;
    wide_clip_columns(&x0, &x1);
    if (x1 <= x0) return;
    float scale, center;
    wide_bd_scale(gate, &scale, &center);
    WideDraw *d = wide_push();
    if (!d) return;
    d->n = n;
    d->line = line;
    d->sc = (MTLScissorRect){(NSUInteger)x0 * S, (NSUInteger)y0 * S,
                             (NSUInteger)(x1 - x0) * S, (NSUInteger)(y1 - y0 + 1) * S};
    d->u = (MetalU){0.5f / (float)S - 1.0f / 64.0f, (uint32_t)S, (uint32_t)s_dither_mode, 0,
                    0.0f, (float)wide_dx(), (float)W / 2.0f, scale, center};
    d->replacement = s_hd_draw;
    set_hd_uniforms(&d->u);
    memcpy(d->v, v, (size_t)n * sizeof *v);
}

/* A flat rect already in wide-surface coordinates: full width, draw-area
 * rows (gpu_gl_renderer.c wide_flat_rect_direct). */
static void wide_flat_rect(int wx, int y, int ww, int h, uint16_t c) {
    int y0, y1;
    if (s_wide_cur < 0 || ww <= 0 || h <= 0 || !wide_rows(&y0, &y1)) return;
    WideDraw *d = wide_push();
    if (!d) return;
    const int S = s_scale, W = s_wide_w;
    d->replacement = nil;
    memset(d->v, 0, sizeof d->v);
    const float x0 = (float)wx, fy0 = (float)y, x1 = (float)(wx + ww), fy1 = (float)(y + h);
    const float xs[6] = {x0, x1, x0, x1, x0, x1}, ys[6] = {fy0, fy0, fy1, fy0, fy1, fy1};
    const uint32_t f = prim_flags(semi_code(), 0);
    for (int i = 0; i < 6; ++i) {
        d->v[i].pos[0] = xs[i];
        d->v[i].pos[1] = ys[i];
        color5(c, d->v[i].col);
        d->v[i].flags = f;
    }
    d->n = 6;
    d->line = 0;
    int cx0 = 0, cx1 = W;
    wide_clip_columns(&cx0, &cx1);
    if (cx1 <= cx0) { s_wq_n--; return; }
    d->sc = (MTLScissorRect){(NSUInteger)cx0 * S, (NSUInteger)y0 * S, (NSUInteger)(cx1 - cx0) * S,
                             (NSUInteger)(y1 - y0 + 1) * S};
    d->u = (MetalU){0.5f / (float)S - 1.0f / 64.0f, (uint32_t)S, (uint32_t)s_dither_mode, 0,
                    0.0f, 0.0f, (float)W / 2.0f, 1.0f, 0.0f};
}

/* Draws n vertices (triangles, or one line when line != 0) clipped to the
 * draw area, and queues their native-wide mirror. b: the primitive's native
 * bounding box. kind: as wide_gate. */
static void draw(const MetalVtx *v, int n, int line, const int b[4], int depth, int kind) {
    if (!s_ready || n <= 0) return;
    wide_mirror(v, n, line, b, kind);
    int x0 = s_clip[0], y0 = s_clip[1], x1 = s_clip[2], y1 = s_clip[3];
    if (x1 > VRAM_W - 1) x1 = VRAM_W - 1;
    if (y1 > VRAM_H - 1) y1 = VRAM_H - 1;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (b[0] > x0) x0 = b[0];
    if (b[1] > y0) y0 = b[1];
    if (b[2] < x1) x1 = b[2];
    if (b[3] < y1) y1 = b[3];
    if (x0 > x1 || y0 > y1) return;
    const int S = s_scale;
    if (depth) depth_before_triangle();
    id<MTLRenderCommandEncoder> e = render(depth);
    const int use_msaa = msaa_samples() > 1;
    [e setRenderPipelineState:use_msaa ? (s_render_has_depth ? s_draw_depth_msaa : s_draw_msaa)
                                       : (s_render_has_depth ? s_draw_depth : s_draw)];
    [e setDepthStencilState:depth ? s_test_depth : s_no_depth_test];
    MTLScissorRect sc = {
        (NSUInteger)(s_clip[0] < 0 ? 0 : s_clip[0]) * S,
        (NSUInteger)(s_clip[1] < 0 ? 0 : s_clip[1]) * S, 0, 0
    };
    const int cw = (s_clip[2] > VRAM_W - 1 ? VRAM_W - 1 : s_clip[2]) - (int)(sc.x / S) + 1;
    const int ch = (s_clip[3] > VRAM_H - 1 ? VRAM_H - 1 : s_clip[3]) - (int)(sc.y / S) + 1;
    if (cw <= 0 || ch <= 0) return;
    sc.width = (NSUInteger)cw * S;
    sc.height = (NSUInteger)ch * S;
    [e setScissorRect:sc];
    MetalU u = {0.5f / (float)S - 1.0f / 64.0f, (uint32_t)S, (uint32_t)s_dither_mode,
                0, depth ? s_depth_tolerance : 0.0f, 0.0f, 512.0f, 1.0f, 0.0f};
    set_hd_uniforms(&u);
    [e setVertexBytes:v length:(NSUInteger)n * sizeof *v atIndex:0];
    [e setVertexBytes:&u length:sizeof u atIndex:1];
    bind_hd(e, &u, s_hd_draw);
    [e drawPrimitives:line ? MTLPrimitiveTypeLine : MTLPrimitiveTypeTriangle
          vertexStart:0 vertexCount:(NSUInteger)n];
    if (depth) {
        /* Biased colour test, then store the true nearest depth. Texture
         * cutouts participate in both passes. The PS1 mask gates colour only,
         * matching OpenGL's depth restore pass. */
        u.zbias = 0.0f;
        u.depth_only = 1;
        [e setRenderPipelineState:use_msaa ? s_write_depth_msaa : s_write_depth];
        [e setDepthStencilState:s_store_depth];
        [e setVertexBytes:&u length:sizeof u atIndex:1];
        [e setFragmentBytes:&u length:sizeof u atIndex:1];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        s_depth_triangles++;
    }
    if (!s_drawn) {
        s_drawn = 1;
        s_drawn_x0 = x0; s_drawn_y0 = y0; s_drawn_x1 = x1; s_drawn_y1 = y1;
    } else {
        if (x0 < s_drawn_x0) s_drawn_x0 = x0;
        if (y0 < s_drawn_y0) s_drawn_y0 = y0;
        if (x1 > s_drawn_x1) s_drawn_x1 = x1;
        if (y1 > s_drawn_y1) s_drawn_y1 = y1;
    }
    gpu_vram_dirty_mark_rect(x0, y0, x1 - x0 + 1, y1 - y0 + 1);
}

static void bounds(const int *xs, const int *ys, int n, int *b) {
    b[0] = b[2] = xs[0];
    b[1] = b[3] = ys[0];
    for (int i = 1; i < n; ++i) {
        if (xs[i] < b[0]) b[0] = xs[i];
        if (xs[i] > b[2]) b[2] = xs[i];
        if (ys[i] < b[1]) b[1] = ys[i];
        if (ys[i] > b[3]) b[3] = ys[i];
    }
}

/* Fractional positions can cross the integer bounding box used by the
 * dirty-VRAM pack pass and subsequent texture/CLUT overlap checks. */
static void triangle_positions(MetalVtx *v, const int *xs, const int *ys,
                               int precise, int *b) {
    bounds(xs, ys, 3, b);
    for (int i = 0; i < 3; ++i) {
        const float x = precise ? s_precise[i][0] : (float)xs[i];
        const float y = precise ? s_precise[i][1] : (float)ys[i];
        v[i].pos[0] = x;
        v[i].pos[1] = y;
        if (x < b[0]) b[0] = (int)floorf(x);
        if (x > b[2]) b[2] = (int)ceilf(x);
        if (y < b[1]) b[1] = (int)floorf(y);
        if (y > b[3]) b[3] = (int)ceilf(y);
    }
}

static void pgxp_triangle(MetalVtx v[3], int b[4], int depth, int textured,
                          int perspective) {
    float z[3] = {s_sz[0], s_sz[1], s_sz[2]};
    if (depth && s_pgxp_seam) {
        float x[3], y[3], weights[3][3];
        for (int i = 0; i < 3; i++) { x[i] = v[i].pos[0]; y[i] = v[i].pos[1]; }
        if (seam_expand(x, y, pgxp_seam_width(s_pgxp_seam, s_scale), weights)) {
            float q[3] = {v[0].col[3], v[1].col[3], v[2].col[3]};
            float qc[3] = {1.0f / z[0], 1.0f / z[1], 1.0f / z[2]};
            float attrs[15];
            for (int i = 0; i < 3; i++) {
                memcpy(&attrs[i * 5], v[i].uv, sizeof v[i].uv);
                memcpy(&attrs[i * 5 + 2], v[i].col, 3 * sizeof(float));
            }
            if (textured) seam_attr(weights, attrs, 5, 2, perspective ? q : NULL);
            seam_attr(weights, attrs + 2, 5, 3, s_pgxp_colour ? (perspective ? q : qc) : NULL);
            if (perspective) seam_q(weights, q);
            seam_sz(weights, z);
            for (int i = 0; i < 3; i++) {
                memcpy(v[i].uv, &attrs[i * 5], sizeof v[i].uv);
                memcpy(v[i].col, &attrs[i * 5 + 2], 3 * sizeof(float));
                v[i].col[3] = q[i];
                v[i].pos[0] = x[i]; v[i].pos[1] = y[i];
                if (x[i] < b[0]) b[0] = (int)floorf(x[i]);
                if (x[i] > b[2]) b[2] = (int)ceilf(x[i]);
                if (y[i] < b[1]) b[1] = (int)floorf(y[i]);
                if (y[i] > b[3]) b[3] = (int)ceilf(y[i]);
            }
            s_seam_triangles++;
        }
    }
    for (int i = 0; i < 3; i++) {
        v[i].sz = z[i];
        if (s_pgxp_colour) v[i].flags |= VF_PERSPECTIVE_COLOUR;
    }
}

/* Flat or Gouraud geometry: triangles (n = 3) or a line (n = 2). */
static void geometry(const int *xs, const int *ys, const uint16_t *cs,
                     int n, int dither, int precise) {
    MetalVtx v[6];
    memset(v, 0, sizeof v);
    const uint32_t f = prim_flags(semi_code(), dither);
    int b[4];
    if (n == 3) {
        triangle_positions(v, xs, ys, precise, b);
        for (int i = 0; i < 3; ++i) {
            color5(cs[i], v[i].col);
            v[i].flags = f;
        }
        const int projected = precise && s_depth_valid;
        const int depth = depth_for_triangle(semi_code(), projected);
        if (projected) pgxp_triangle(v, b, depth, 0, 0);
        draw(v, 3, 0, b, depth, 0);
        return;
    }
    bounds(xs, ys, n, b);
    if (s_scale == 1) {   /* native: a line, as OpenGL's GL_LINES */
        for (int i = 0; i < 2; ++i) {
            v[i].pos[0] = (float)xs[i];
            v[i].pos[1] = (float)ys[i];
            color5(cs[i], v[i].col);
            v[i].flags = f;
        }
        draw(v, 2, 1, b, 0, 2);
        return;
    }
    /* A quad one native pixel thick (gpu_gl_renderer.c line_to_quad). */
    const float x0 = (float)xs[0] + 0.5f, y0 = (float)ys[0] + 0.5f;
    const float x1 = (float)xs[1] + 0.5f, y1 = (float)ys[1] + 0.5f;
    const float dx = x1 - x0, dy = y1 - y0, ax = fabsf(dx), ay = fabsf(dy);
    float ex, ey, nx, ny;
    if (ax >= ay) {
        const float sx = dx < 0.0f ? -1.0f : 1.0f;
        ex = 0.5f * sx;
        ey = ax > 0.0f ? 0.5f * sx * dy / dx : 0.0f;
        nx = 0.0f;
        ny = 0.5f;
    } else {
        const float sy = dy < 0.0f ? -1.0f : 1.0f;
        ey = 0.5f * sy;
        ex = 0.5f * sy * dx / dy;
        nx = 0.5f;
        ny = 0.0f;
    }
    const float a[2] = {x0 - ex, y0 - ey}, bb[2] = {x1 + ex, y1 + ey};
    const float qx[6] = {a[0] - nx, bb[0] - nx, a[0] + nx, bb[0] - nx, a[0] + nx, bb[0] + nx};
    const float qy[6] = {a[1] - ny, bb[1] - ny, a[1] + ny, bb[1] - ny, a[1] + ny, bb[1] + ny};
    for (int i = 0; i < 6; ++i) {
        v[i].pos[0] = qx[i];
        v[i].pos[1] = qy[i];
        color5(cs[i & 1], v[i].col);
        v[i].flags = f;
    }
    draw(v, 6, 0, b, 0, 2);
}

/* A textured triangle (gpu_gl_renderer.c gpu_textured_triangle, nearest
 * sampling). col: three rgb modulation colours in 0..1; lim: uv bounds, or
 * NULL to compute them with the centre-sampling compensation. */
static void textured(const int *xs, const int *ys, const int *us_in, const int *vs_in,
                     const float *col, uint16_t tp, uint16_t cx, uint16_t cy, int raw,
                     int semi, int dither, const int *lim) {
    int us[3] = {us_in[0], us_in[1], us_in[2]}, vs[3] = {vs_in[0], vs_in[1], vs_in[2]};
    const int triangle = lim == NULL;
    const int precise = triangle && s_precise_valid;
    const int perspective = triangle && s_perspective_valid;
    int lim_buf[4];
    if (triangle) {
        psx_uv_tri_center_sample(xs, ys, us, vs, perspective, lim_buf);
        lim = lim_buf;
    }
    const int base_x = (tp & 0xF) * 64, base_y = ((tp >> 4) & 1) * 256;
    int depth = (tp >> 7) & 3;
    if (depth > 2) depth = 2;
    pack_if_sampling(base_x, base_y, depth, cx, cy);
    /* Stable World keeps sprite, HUD and untracked packet texels exact. */
    const uint32_t filter = s_tex_filter == 2 && !precise && !perspective
        ? 0u : (uint32_t)s_tex_filter;
    uint32_t f = prim_flags(semi, dither && !raw) | VF_TEXTURED | ((uint32_t)depth << 2) |
                 (filter << 10);
    if (raw || ((f & VF_DITHER) && gr_texture_modulation_is_neutral(col)))
        f |= VF_SKIP_MODULATION;
    if (perspective) f |= VF_PERSPECTIVE;
    MetalVtx v[3] = {0};
    int b[4];
    triangle_positions(v, xs, ys, precise, b);
    for (int i = 0; i < 3; ++i) {
        v[i].uv[0] = (float)us[i];
        v[i].uv[1] = (float)vs[i];
        v[i].col[0] = col[i * 3];
        v[i].col[1] = col[i * 3 + 1];
        v[i].col[2] = col[i * 3 + 2];
        /* Alpha is unused for modulation. Carry the normalized 1/Z weight. */
        v[i].col[3] = perspective ? s_perspective_q[i] : 1.0f;
        v[i].flags = f;
        v[i].page = (uint32_t)base_x | ((uint32_t)base_y << 16);
        v[i].clut = (uint32_t)cx | ((uint32_t)cy << 16);
        v[i].twin = s_twin;
        for (int k = 0; k < 4; ++k) v[i].lim[k] = lim[k];
    }
    const int projected = precise && s_depth_valid;
    const int depth_tested = depth_for_triangle(semi, projected);
    if (projected) pgxp_triangle(v, b, depth_tested, 1, perspective);
    if (s_field_pack && gpu_hd_textures_acquire_draw(tp, cx, cy, lim, s_twin, semi >= 0, &s_hd_image)) {
        if (s_hd_image.alpha_mode >= 2 && s_hd_image.alpha_mode <= 4)
            s_hd_draw = hd_texture(&s_hd_image);
        if (s_hd_draw) {
            gpu_hd_textures_note_applied();
#ifdef PSX_FIELD_PARITY_TRACE
            gpu_hd_textures_trace_applied(s_hd_image.cache_key);
#endif
        }
    }
    draw(v, 3, 0, b, depth_tested, 1);
    s_hd_draw = nil;
    if (s_field_pack) gpu_hd_textures_release_image(&s_hd_image);
    if (triangle) consume_triangle();
}

static void modulation(float *col) {
    for (int i = 0; i < 3; ++i) {
        col[i * 3] = (float)s_mod_r / 255.0f;
        col[i * 3 + 1] = (float)s_mod_g / 255.0f;
        col[i * 3 + 2] = (float)s_mod_b / 255.0f;
    }
}

static void textured_rect(int x, int y, int w, int h, int u0, int v0, int u1, int v1,
                          uint16_t cx, uint16_t cy, uint16_t tp) {
    if (w <= 0 || h <= 0) return;
    float col[9];
    modulation(col);
    int lim[4];
    psx_uv_rect_limits(u0, v0, u1, v1, lim);
    psx_uv_rect_mirror_offset(&u0, &v0, &u1, &v1);
    const int semi = semi_code();
    const int xs1[3] = {x, x + w, x}, ys1[3] = {y, y, y + h};
    const int us1[3] = {u0, u1, u0}, vs1[3] = {v0, v0, v1};
    textured(xs1, ys1, us1, vs1, col, tp, cx, cy, s_mod_raw, semi, 0, lim);
    const int xs2[3] = {x + w, x, x + w}, ys2[3] = {y, y + h, y + h};
    const int us2[3] = {u1, u0, u1}, vs2[3] = {v0, v1, v1};
    textured(xs2, ys2, us2, vs2, col, tp, cx, cy, s_mod_raw, semi, 0, lim);
}

static void mb_draw_flat_triangle(int x0, int y0, int x1, int y1, int x2, int y2, uint16_t c) {
    const int xs[3] = {x0, x1, x2}, ys[3] = {y0, y1, y2};
    const uint16_t cs[3] = {c, c, c};
    geometry(xs, ys, cs, 3, 0, s_precise_valid);
    consume_triangle();
    if (s_field_pack) sw_draw_flat_triangle(x0, y0, x1, y1, x2, y2, c);
}
static void mb_draw_gouraud_triangle(int x0, int y0, uint16_t c0, int x1, int y1, uint16_t c1,
                                     int x2, int y2, uint16_t c2) {
    const int xs[3] = {x0, x1, x2}, ys[3] = {y0, y1, y2};
    const uint16_t cs[3] = {c0, c1, c2};
    geometry(xs, ys, cs, 3, 1, s_precise_valid);
    consume_triangle();
    if (s_field_pack) sw_draw_gouraud_triangle(x0, y0, c0, x1, y1, c1, x2, y2, c2);
}
static void mb_draw_textured_triangle(int x0, int y0, int u0, int v0, int x1, int y1, int u1,
                                      int v1, int x2, int y2, int u2, int v2, uint16_t cx,
                                      uint16_t cy, uint16_t tp) {
    const int xs[3] = {x0, x1, x2}, ys[3] = {y0, y1, y2};
    const int us[3] = {u0, u1, u2}, vs[3] = {v0, v1, v2};
    float col[9];
    modulation(col);
    textured(xs, ys, us, vs, col, tp, cx, cy, s_mod_raw, semi_code(), 1, NULL);
    if (s_field_pack) sw_draw_textured_triangle(x0, y0, u0, v0, x1, y1, u1, v1, x2, y2, u2, v2, cx, cy, tp);
}
static void mb_draw_shaded_textured_triangle(int x0, int y0, int u0, int v0, uint32_t c0,
                                             int x1, int y1, int u1, int v1, uint32_t c1,
                                             int x2, int y2, int u2, int v2, uint32_t c2,
                                             uint16_t cx, uint16_t cy, uint16_t tp, int raw) {
    const int xs[3] = {x0, x1, x2}, ys[3] = {y0, y1, y2};
    const int us[3] = {u0, u1, u2}, vs[3] = {v0, v1, v2};
    const uint32_t cc[3] = {c0, c1, c2};
    float col[9];
    for (int i = 0; i < 3; ++i) {
        col[i * 3] = (float)(cc[i] & 0xFF) / 255.0f;
        col[i * 3 + 1] = (float)((cc[i] >> 8) & 0xFF) / 255.0f;
        col[i * 3 + 2] = (float)((cc[i] >> 16) & 0xFF) / 255.0f;
    }
    textured(xs, ys, us, vs, col, tp, cx, cy, raw, semi_code(), 1, NULL);
    if (s_field_pack) sw_draw_shaded_textured_triangle(x0, y0, u0, v0, c0, x1, y1, u1, v1, c1, x2, y2, u2, v2, c2, cx, cy, tp, raw);
}
static void mb_draw_flat_rect(int x, int y, int w, int h, uint16_t c) {
    if (w <= 0 || h <= 0) return;
    /* A rect over the whole 4:3 frame (a pause dim or load fade) covers the
     * whole wide surface too, as sw_draw_flat_rect does. */
    const int native_w = s_wide_w - 2 * s_wide_off;
    const int overlay = s_wide_cur >= 0 && native_w > 0 && x - s_wide_cur_base <= 0 &&
                        x + w - s_wide_cur_base >= native_w;
    if (overlay) {
        wide_flat_rect(0, y, s_wide_w, h, c);
        s_wide_suppress = 1;
    }
    const uint16_t cs[3] = {c, c, c};
    const int xs1[3] = {x, x + w, x}, ys1[3] = {y, y, y + h};
    geometry(xs1, ys1, cs, 3, 0, 0);
    const int xs2[3] = {x + w, x, x + w}, ys2[3] = {y, y + h, y + h};
    geometry(xs2, ys2, cs, 3, 0, 0);
    s_wide_suppress = 0;
    if (s_field_pack) sw_draw_flat_rect(x, y, w, h, c);
}
static void mb_draw_textured_rect(int x, int y, int w, int h, int u, int v, uint16_t cx,
                                  uint16_t cy, uint16_t tp) {
    textured_rect(x, y, w, h, u, v, u + w, v + h, cx, cy, tp);
    if (s_field_pack) sw_draw_textured_rect(x, y, w, h, u, v, cx, cy, tp);
}
static void mb_draw_textured_rect_scaled(int x, int y, int w, int h, int u0, int v0, int u1,
                                         int v1, uint16_t cx, uint16_t cy, uint16_t tp) {
    textured_rect(x, y, w, h, u0, v0, u1, v1, cx, cy, tp);
    if (s_field_pack) sw_draw_textured_rect_scaled(x, y, w, h, u0, v0, u1, v1, cx, cy, tp);
}
static void mb_draw_line(int x0, int y0, int x1, int y1, uint16_t c) {
    const int xs[2] = {x0, x1}, ys[2] = {y0, y1};
    const uint16_t cs[2] = {c, c};
    geometry(xs, ys, cs, 2, 0, 0);
    if (s_field_pack) sw_draw_line(x0, y0, x1, y1, c);
}
static void mb_draw_shaded_line(int x0, int y0, uint16_t c0, int x1, int y1, uint16_t c1) {
    const int xs[2] = {x0, x1}, ys[2] = {y0, y1};
    const uint16_t cs[2] = {c0, c1};
    geometry(xs, ys, cs, 2, 1, 0);
    if (s_field_pack) sw_draw_shaded_line(x0, y0, c0, x1, y1, c1);
}

void metal_renderer_sync_cpu_scanout(void) {
    /* An open GP0 upload has partial writes only in the CPU mirror. */
    if (!s_upload_open && (s_cpu_stale || s_drawn)) ensure_cpu(MetalFinishCpuDisplay);
}

static int mb_render_display(uint32_t *out, int pitch, int dx, int dy, int dw, int dh) {
    ensure_cpu(MetalFinishCpuDisplay);
    return sw_render_display(out, pitch, dx, dy, dw, dh);
}

/* Reads native rect (dx, dy, dw, dh) of src at internal resolution, wrapping
 * at src's size, as ARGB rows of out. */
static int export_rect(id<MTLTexture> src, uint32_t *out, int pitch, int dx, int dy, int dw, int dh,
                       int raw_rgb) {
    if (!s_ready || dw <= 0 || dh <= 0) return 0;
    const int S = s_scale, w = dw * S, h = dh * S;
    const NSUInteger bytes = (NSUInteger)w * h * 4;
    if (s_export_buf.length < bytes)
        s_export_buf = [s_device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    MetalOp op = {0};
    op.x = dx;
    op.y = dy & (VRAM_H - 1);
    op.w = dw;
    op.h = dh;
    op.scale = (uint32_t)S;
    id<MTLComputeCommandEncoder> e = encoder();
    [e setTexture:src atIndex:0];
    [e setBuffer:s_export_buf offset:0 atIndex:0];
    op.flags = raw_rgb ? 2u : 0u;
    dispatch(s_export, &op, (NSUInteger)w, (NSUInteger)h);
    finish_for(MetalFinishExportDisplay);
    const uint32_t *rows = s_export_buf.contents;
    for (int row = 0; row < h; ++row)
        memcpy((uint8_t *)out + (size_t)row * pitch, rows + (size_t)row * w, (size_t)w * 4);
    return w * h;
}

static int mb_render_display_hires(uint32_t *out, int pitch, int dx, int dy, int dw, int dh) {
    return export_rect(s_hr, out, pitch, dx & (VRAM_W - 1), dy, dw, dh, s_field_pack);
}

int metal_renderer_capture_display_hires(uint32_t *out, int pitch,
                                         int dx, int dy, int dw, int dh) {
    if (!out || (int64_t)pitch < (int64_t)dw * s_scale * 4) return 0;
    return export_rect(s_hr, out, pitch, dx & (VRAM_W - 1), dy, dw, dh, 1);
}

/* ---- Direct present ------------------------------------------------------
 * The window's present textures are two IOSurfaces the backend also wraps
 * as Metal textures. Each frame the GPU writes one while SDL may still be
 * sampling the other, then SDL's Metal renderer draws it: no frame crosses
 * to the CPU. */

static CVPixelBufferRef s_present_pb[2];
static id<MTLTexture> s_present_tex[2];
static id<MTLTexture> s_present_mid;   /* FXAA's input */

typedef struct {
    float origin[2], size[2];
    uint32_t out[2];
    uint32_t flags, pad;
} MetalPresent;

void *metal_renderer_present_pixel_buffer(int index, int width, int height) {
    if (index < 0 || index > 1 || !device_ready() || width <= 0 || height <= 0) return NULL;
    CVPixelBufferRef cur = s_present_pb[index];
    if (cur && (int)CVPixelBufferGetWidth(cur) >= width &&
        (int)CVPixelBufferGetHeight(cur) >= height)
        return cur;
    if (s_ready) metal_renderer_finish();
    NSDictionary *attrs = @{
        (NSString *)kCVPixelBufferIOSurfacePropertiesKey: @{},
        (NSString *)kCVPixelBufferMetalCompatibilityKey: @YES,
    };
    CVPixelBufferRef pb = NULL;
    if (CVPixelBufferCreate(kCFAllocatorDefault, (size_t)width, (size_t)height,
                            kCVPixelFormatType_32BGRA, (__bridge CFDictionaryRef)attrs,
                            &pb) != kCVReturnSuccess || !pb)
        return NULL;
    IOSurfaceRef surface = CVPixelBufferGetIOSurface(pb);
    MTLTextureDescriptor *d =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                           width:(NSUInteger)width
                                                          height:(NSUInteger)height
                                                       mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    id<MTLTexture> tex = surface ? [s_device newTextureWithDescriptor:d iosurface:surface plane:0]
                                 : nil;
    if (!tex) {
        CVPixelBufferRelease(pb);
        return NULL;
    }
    if (cur) CVPixelBufferRelease(cur);
    s_present_pb[index] = pb;
    s_present_tex[index] = tex;
    return pb;
}

/* A private texture of at least w x h for FXAA's input. */
static id<MTLTexture> present_mid(NSUInteger w, NSUInteger h) {
    if (s_present_mid && s_present_mid.width >= w && s_present_mid.height >= h) return s_present_mid;
    MTLTextureDescriptor *d =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:w height:h mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    s_present_mid = [s_device newTextureWithDescriptor:d];
    return s_present_mid;
}

/* Presents native rect (dx, dy, dw, dh) of src, wrapped to src's size. */
static int present_from(id<MTLTexture> src, int index, int dx, int dy, int dw, int dh,
                        int out_w, int out_h, int aa, int linear, int *img_w, int *img_h) {
    if (index < 0 || index > 1 || !s_ready || !s_present_tex[index] || dw <= 0 || dh <= 0)
        return 0;
    id<MTLTexture> target = s_present_tex[index];
    const int S = s_scale;
    const int iw = dw * S, ih = dh * S;
    /* OpenGL resolves the area of a source more than 1.25x the output. */
    const int has_output = out_w > 0 && out_h > 0;
    const int area = S > 1 && has_output &&
        ((float)iw > 1.25f * (float)out_w || (float)ih > 1.25f * (float)out_h);
    const int w = has_output && (area || aa) ? out_w : iw;
    const int h = has_output && (area || aa) ? out_h : ih;
    if ((NSUInteger)w > target.width || (NSUInteger)h > target.height) return 0;
    id<MTLTexture> first = target;
    if (aa) {
        first = present_mid((NSUInteger)w, (NSUInteger)h + 1);
        if (!first) return 0;
    }
    id<MTLComputeCommandEncoder> e = encoder();
    if (w != iw || h != ih) {
        const uint32_t flags = 1u | (s_field_pack ? 2u : 0u) | (linear ? 0u : 4u) | (area ? 8u : 0u);
        MetalPresent p = {{(float)(dx * S), (float)((dy & (VRAM_H - 1)) * S)},
                          {(float)iw, (float)ih}, {(uint32_t)w, (uint32_t)h}, flags, 0u};
        [e setComputePipelineState:s_resolve_present];
        [e setTexture:src atIndex:0];
        [e setTexture:first atIndex:1];
        [e setBytes:&p length:sizeof p atIndex:0];
        const NSUInteger tw = s_resolve_present.threadExecutionWidth;
        const NSUInteger th = s_resolve_present.maxTotalThreadsPerThreadgroup / tw;
        [e dispatchThreads:MTLSizeMake((NSUInteger)w, (NSUInteger)h + 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tw, th, 1)];
    } else {
        MetalOp op = {0};
        op.x = dx;
        op.y = dy & (VRAM_H - 1);
        op.w = dw;
        op.h = dh;
        op.scale = (uint32_t)S;
        op.flags = 1u | (s_field_pack ? 2u : 0u);
        [e setTexture:src atIndex:0];
        [e setTexture:first atIndex:1];
        dispatch(s_export_present, &op, (NSUInteger)iw, (NSUInteger)ih + 1u);
    }
    if (aa) {
        MetalPresent p = {{0, 0}, {0, 0}, {(uint32_t)w, (uint32_t)h}, aa == 2 ? 2u : 0u, 0u};
        [e setComputePipelineState:s_fxaa_present];
        [e setTexture:first atIndex:0];
        [e setTexture:target atIndex:1];
        [e setBytes:&p length:sizeof p atIndex:0];
        const NSUInteger tw = s_fxaa_present.threadExecutionWidth;
        const NSUInteger th = s_fxaa_present.maxTotalThreadsPerThreadgroup / tw;
        [e dispatchThreads:MTLSizeMake((NSUInteger)w, (NSUInteger)h + 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tw, th, 1)];
    }
    /* SDL samples the surface on its own queue: the image must be complete. */
    finish_for(MetalFinishDirectDisplay);
    if (img_w) *img_w = w;
    if (img_h) *img_h = h;
    return 1;
}

int metal_renderer_present_direct(int index, int dx, int dy, int dw, int dh,
                                  int out_w, int out_h, int aa, int linear,
                                  int *img_w, int *img_h) {
    return present_from(s_hr, index, dx & (VRAM_W - 1), dy, dw, dh, out_w, out_h, aa, linear,
                        img_w, img_h);
}

/* ---- Native-wide compositor: backend operations ------------------------- */

/* The fast path's centre: the canonical frame's columns, all rows (both
 * vertical buffer bands), as gpu_gl_renderer.c wide_blit_center. */
static void wide_blit_center(int surf) {
    const int native_w = s_wide_w - 2 * s_wide_off;
    if (!wide_center_is_canonical() || native_w <= 0) return;
    const int S = s_scale, base = s_wide_base[surf];
    int cw = native_w;
    if (base + cw > VRAM_W) cw = VRAM_W - base;
    if (base < 0 || cw <= 0) return;
    MetalOp op = {0};
    op.sx = base * S;
    op.x = s_wide_off * S;
    op.w = cw * S;
    op.h = VRAM_H * S;
    id<MTLComputeCommandEncoder> e = compute();
    [e setTexture:s_hr atIndex:0];
    [e setTexture:s_wide_tex[surf] atIndex:1];
    dispatch_on(e, s_wide_center, &op, (NSUInteger)op.w, (NSUInteger)op.h);
}

int metal_renderer_present_wide_direct(int index, int base_x, int dy, int dh,
                                       int out_w, int out_h, int aa, int linear,
                                       int *img_w, int *img_h) {
    const int surf = wide_surface(base_x, 0);
    if (surf < 0) return 0;
    wide_blit_center(surf);
    return present_from(s_wide_tex[surf], index, 0, dy, s_wide_w, dh, out_w, out_h, aa, linear,
                        img_w, img_h);
}

static void mb_wide_configure(int wide_w, int offset) {
    if (wide_w <= 0) {
        wide_free_all();
        s_wide_w = s_wide_off = 0;
        return;
    }
    if (wide_w != s_wide_w) {
        wide_free_all();
        s_wide_refused_logged = 0;
    }
    s_wide_w = wide_w;
    s_wide_off = offset;
}

/* Queued mirrors carry their own translation, so no flush is needed. */
static void mb_wide_set_view(int enabled, int shift, int pad_left, int pad_right) {
    if (!enabled) shift = pad_left = pad_right = 0;
    s_view_enabled = enabled;
    s_view_shift = shift;
    s_view_pad_left = pad_left;
    s_view_pad_right = pad_right;
}

static void mb_wide_set_target(int base_x) {
    s_wide_cur = wide_surface(base_x, 1);
    s_wide_cur_base = base_x;
}

static void mb_wide_disable_target(void) { s_wide_cur = -1; }

/* Queued mirrors carry their own scissor, so no flush is needed. */
static void mb_wide_set_clip_x(int x0, int x1) {
    s_wide_clip_on = x0 <= x1;
    s_wide_clip_x0 = x0;
    s_wide_clip_x1 = x1;
}

/* Clamps native rows [y, y + h) to surface rows [*y0, *y1). */
static int wide_surface_rows(int y, int h, int *y0, int *y1) {
    const int S = s_scale, H = VRAM_H * S;
    *y0 = y * S;
    *y1 = (y + h) * S;
    if (*y0 < 0) *y0 = 0;
    if (*y1 > H) *y1 = H;
    return *y1 > *y0;
}

static void mb_wide_clear(int base_x, int y, int h, uint16_t color) {
    const int surf = wide_surface(base_x, 1);
    int y0, y1;
    if (surf < 0 || !wide_surface_rows(y, h, &y0, &y1)) return;
    wide_fill(surf, 0, y0, s_wide_w * s_scale, y1 - y0, color);
}

static void mb_wide_clear_margins(int base_x, int y, int h, uint16_t color, int sides) {
    const int surf = wide_surface(base_x, 1);
    const int W = s_wide_w * s_scale, margin = s_wide_off * s_scale;
    int y0, y1;
    if (surf < 0 || margin <= 0 || margin * 2 >= W || !wide_surface_rows(y, h, &y0, &y1)) return;
    if (sides & 1) wide_fill(surf, 0, y0, margin, y1 - y0, color);
    if (sides & 2) wide_fill(surf, W - margin, y0, margin, y1 - y0, color);
}

static void mb_wide_feedback_rect(int src_base, int src_x, int src_y, int dst_x, int dst_y,
                                  int w, int h, int r, int g, int b, int raw, int semi) {
    if (s_wide_cur < 0 || w <= 0 || h <= 0) return;
    const int src = wide_surface(src_base, 0);
    if (src < 0 || src == s_wide_cur) return;
    const int S = s_scale, W = s_wide_w;
    const int dl = dst_x + wide_dx();
    const int sl = src_x - src_base + s_wide_off + s_view_shift;
    int x0 = dl * S, x1 = (dl + w) * S, y0 = dst_y * S, y1 = (dst_y + h) * S;
    int ry0, ry1;
    if (!wide_rows(&ry0, &ry1)) return;
    if (x0 < s_view_pad_left * S) x0 = s_view_pad_left * S;
    if (x1 > (W - s_view_pad_right) * S) x1 = (W - s_view_pad_right) * S;
    if (y0 < ry0 * S) y0 = ry0 * S;
    if (y1 > (ry1 + 1) * S) y1 = (ry1 + 1) * S;
    if (x1 <= x0 || y1 <= y0) return;
    MetalOp op = {0};
    op.x = x0;
    op.y = y0;
    op.w = x1 - x0;
    op.h = y1 - y0;
    op.sx = x0 + (sl - dl) * S;
    op.sy = y0 + (src_y - dst_y) * S;
    op.color = (uint32_t)(r & 255) | ((uint32_t)(g & 255) << 8) | ((uint32_t)(b & 255) << 16);
    op.flags = (raw ? 1u : 0u) | (semi >= 0 ? (uint32_t)((semi & 3) + 1) << 4 : 0u);
    id<MTLComputeCommandEncoder> e = compute();
    [e setTexture:s_wide_tex[s_wide_cur] atIndex:0];
    [e setTexture:s_wide_tex[src] atIndex:1];
    dispatch_on(e, s_wide_feedback, &op, (NSUInteger)op.w, (NSUInteger)op.h);
}

typedef struct {
    float a, b, c, d, e, f;
    int32_t x, y, w, h, sx0, sy0, sx1, sy1;
    uint32_t color, flags;
} MetalResampleOp;

static void mb_wide_resample(int base_x, const float m[6], int src_y0, int src_y1,
                             int dst_y0, int dst_y1, int r, int g, int b, int raw, int semi) {
    const int surf = wide_surface(base_x, 0);
    if (surf < 0 || !m) return;
    if (src_y0 < 0) src_y0 = 0;
    if (dst_y0 < 0) dst_y0 = 0;
    if (src_y1 > VRAM_H) src_y1 = VRAM_H;
    if (dst_y1 > VRAM_H) dst_y1 = VRAM_H;
    if (src_y1 <= src_y0 || dst_y1 <= dst_y0 || (src_y0 < dst_y1 && dst_y0 < src_y1)) return;
    const int S = s_scale, W = s_wide_w;
    const int x0 = s_view_pad_left, x1 = W - s_view_pad_right;
    if (x1 <= x0) return;
    /* Surface column = VRAM x + dx. In surface pixels p (centres), the source
     * pixel is S * (M (p / S - dx) + dx) per axis. */
    const double dx = (double)(s_wide_off + s_view_shift - base_x);
    MetalResampleOp op;
    memset(&op, 0, sizeof op);
    op.a = m[0];
    op.b = m[1];
    op.c = (float)(S * (m[2] + dx - m[0] * dx));
    op.d = m[3];
    op.e = m[4];
    op.f = (float)(S * (m[5] - m[3] * dx));
    op.x = x0 * S;
    op.y = dst_y0 * S;
    op.w = (x1 - x0) * S;
    op.h = (dst_y1 - dst_y0) * S;
    op.sx0 = x0 * S;
    op.sx1 = x1 * S;
    op.sy0 = src_y0 * S;
    op.sy1 = src_y1 * S;
    op.color = (uint32_t)(r & 255) | ((uint32_t)(g & 255) << 8) | ((uint32_t)(b & 255) << 16);
    op.flags = (raw ? 1u : 0u) | (semi >= 0 ? (uint32_t)((semi & 3) + 1) << 4 : 0u);
    id<MTLComputeCommandEncoder> e = compute();
    [e setComputePipelineState:s_wide_resample];
    [e setTexture:s_wide_tex[surf] atIndex:0];
    [e setBytes:&op length:sizeof op atIndex:1];
    const NSUInteger tw = s_wide_resample.threadExecutionWidth;
    const NSUInteger th = s_wide_resample.maxTotalThreadsPerThreadgroup / tw;
    [e dispatchThreads:MTLSizeMake((NSUInteger)op.w, (NSUInteger)op.h, 1)
        threadsPerThreadgroup:MTLSizeMake(tw, th, 1)];
}

static int mb_render_wide_display(uint32_t *out, int pitch, int base_x, int disp_y, int disp_h) {
    const int surf = wide_surface(base_x, 0);
    if (surf < 0) return 0;
    wide_blit_center(surf);
    return export_rect(s_wide_tex[surf], out, pitch, 0, disp_y, s_wide_w, disp_h, s_field_pack);
}

static int mb_wide_dump_full(uint32_t *out, int cap_pixels, int *ow, int *oh, int base_x) {
    const int surf = wide_surface(base_x, 0);
    const int W = s_wide_w * s_scale, H = VRAM_H * s_scale;
    if (surf < 0 || (long long)W * H > cap_pixels) return 0;
    wide_blit_center(surf);
    *ow = W;
    *oh = H;
    return export_rect(s_wide_tex[surf], out, W * 4, 0, 0, s_wide_w, VRAM_H, s_field_pack);
}

static void mb_vram_write(int x, int y, uint16_t pixel) {
    ensure_cpu(MetalFinishWritePixel);
    sw_vram_write(x, y, pixel);
    if (s_depth24) note_native_upload(x, y, 1, 1, 1);
    queue_upload(x, y, 1, 1, &pixel);
}

static uint16_t mb_vram_read(int x, int y) {
    ensure_cpu(MetalFinishReadPixel);
    return sw_vram_read(x, y);
}

static void mb_vram_transfer_in(int x, int y, int w, int h, const uint16_t *data) {
    if (!data || w <= 0 || h <= 0) return;
    /* The native-resolution scanout consumes the CPU mirror directly. */
    if (s_scale == 1 && s_cpu_stale) ensure_cpu(MetalFinishWriteTransfer);
    /* The caller has already resolved any guest mask checks. The upload
     * writes both GPU copies in order after earlier draws. Leave stale
     * CPU rows marked until a read needs the completed GPU result. */
    sw_vram_transfer_in(x, y, w, h, data);
    if (s_depth24) {
        GpuDisplayInfo di;
        gpu_get_display_info(&di);
        const int movie = psx_depth24_is_movie_upload(
            (int)(di.display_x & 1023u), (int)(di.display_y & 511u),
            (int)di.width, (int)di.height, x, y, w, h);
        if (movie) note_movie_band(&di);
        note_native_upload(x, y, w, h, !movie);
    }
    queue_upload(x, y, w, h, data);
    s_upload_after_draws |= s_cpu_stale;
}

static void mb_vram_transfer_out(int x, int y, int w, int h, uint16_t *data) {
    ensure_cpu(MetalFinishReadTransfer);
    sw_vram_transfer_out(x, y, w, h, data);
}

static void mb_set_draw_area(int x1, int y1, int x2, int y2) {
    int old[4];
    memcpy(old, s_clip, sizeof old);
    sw_set_draw_area(x1, y1, x2, y2);
    sw_get_draw_area(&s_clip[0], &s_clip[1], &s_clip[2], &s_clip[3]);
    if (memcmp(old, s_clip, sizeof old) != 0) depth_request_clear(DCLR_AREA);
}
static void mb_get_draw_area(int *x1, int *y1, int *x2, int *y2) {
    *x1 = s_clip[0]; *y1 = s_clip[1]; *x2 = s_clip[2]; *y2 = s_clip[3];
}
static void mb_set_draw_offset(int x, int y) { sw_set_draw_offset(x, y); }

static void mb_vram_upload_open(int open) { s_upload_open = open; }

static void mb_display_mode_changed(void) {
    const int depth24 = gpu_display_is_depth24();
    if (depth24 == s_depth24) return;
    s_depth24 = depth24;
    if (depth24) {
        ensure_cpu(MetalFinishCpuDisplay);
        reset_movie_band();
        memset(s_native_upload, 0, sizeof s_native_upload);
        return;
    }

    const int w = s_movie_x1 - s_movie_x0, h = s_movie_y1 - s_movie_y0;
    if (w <= 0 || h <= 0) return;
    ensure_cpu(MetalFinishCpuDisplay);
    uint16_t *band = malloc((size_t)w * h * sizeof *band);
    if (!band) psx_fatal_halt("Metal renderer: could not restore the 15-bit movie band");
    for (int row = 0; row < h; ++row) {
        const size_t offset = (size_t)(s_movie_y0 + row) * VRAM_W + s_movie_x0;
        for (int col = 0; col < w; ++col)
            band[(size_t)row * w + col] =
                s_native_upload[offset + col] ? s_vram[offset + col] : 0;
    }
    queue_upload(s_movie_x0, s_movie_y0, w, h, band);
    mark_stale(s_movie_y0, h);
    free(band);
    reset_movie_band();
}

static const GpuRenderBackend k_metal = {
    .name = "metal",
    .init = mb_init,
    .set_scale = mb_set_scale,
    .scale = mb_scale,
    .set_texture_filter = mb_set_texture_filter,
    .texture_filter = mb_texture_filter,
    .set_semi_transparency = mb_set_semi,
    .set_mask_bits = mb_set_mask_bits,
    .set_texture_window = mb_set_texture_window,
    .set_color_modulation = mb_set_color_modulation,
    .set_dither = mb_set_dither,
    .set_precise_triangle = mb_set_precise_triangle,
    .set_depth_triangle = mb_set_depth_triangle,
    .set_perspective_triangle = mb_set_perspective_triangle,
    .fill_rect = mb_fill_rect,
    .copy_rect = mb_copy_rect,
    .draw_flat_triangle = mb_draw_flat_triangle,
    .draw_gouraud_triangle = mb_draw_gouraud_triangle,
    .draw_textured_triangle = mb_draw_textured_triangle,
    .draw_shaded_textured_triangle = mb_draw_shaded_textured_triangle,
    .draw_flat_rect = mb_draw_flat_rect,
    .draw_textured_rect = mb_draw_textured_rect,
    .draw_textured_rect_scaled = mb_draw_textured_rect_scaled,
    .draw_line = mb_draw_line,
    .draw_shaded_line = mb_draw_shaded_line,
    .render_display = mb_render_display,
    .render_display_hires = mb_render_display_hires,
    .vram_write = mb_vram_write,
    .vram_read = mb_vram_read,
    .vram_transfer_in = mb_vram_transfer_in,
    .vram_transfer_out = mb_vram_transfer_out,
    .vram_upload_open = mb_vram_upload_open,
    .set_draw_area = mb_set_draw_area,
    .get_draw_area = mb_get_draw_area,
    .set_draw_offset = mb_set_draw_offset,
    .display_mode_changed = mb_display_mode_changed,
    .wide_configure = mb_wide_configure,
    .wide_set_view = mb_wide_set_view,
    .wide_set_target = mb_wide_set_target,
    .wide_disable_target = mb_wide_disable_target,
    .wide_clear = mb_wide_clear,
    .wide_clear_margins = mb_wide_clear_margins,
    .wide_feedback_rect = mb_wide_feedback_rect,
    .render_wide_display = mb_render_wide_display,
    .wide_dump_full = mb_wide_dump_full,
    .wide_set_clip_x = mb_wide_set_clip_x,
    .wide_resample = mb_wide_resample,
};

const GpuRenderBackend *metal_backend_get(void) {
    return device_ready() ? &k_metal : NULL;
}
