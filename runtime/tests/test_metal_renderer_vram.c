/* Metal surface backend (gpu_metal_renderer.m), VRAM operations: fills, VRAM
 * copies (overlapping and not, wrapping, every mask mode), CPU transfers,
 * pokes and readbacks, against the software renderer at the same scale.
 *
 * One seeded script runs twice: through the Metal backend's table, then
 * through the software renderer at the same internal scale. Native VRAM (read
 * back as the guest would) and the display decoded at internal resolution
 * must be identical, at 1x, 2x and 4x. The Metal backend keeps its CPU
 * mirror with the software renderer at 1x, so the runs are sequential. */
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <CoreVideo/CoreVideo.h>
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gpu_metal_renderer.h"
#include "gpu_sw_renderer.h"

enum { W = 1024, H = 512, VIEW_W = 320, VIEW_H = 240 };

int g_ws_bd_stretch_on, g_ws_bd_stretch_pct;
int psx_ws_prim_in_backdrop(void) { return 0; }
int g_psx_vram_dirty_tracking = 1;
void gpu_vram_dirty_mark_row_impl(uint32_t y) { (void)y; }
void gpu_vram_dirty_mark_rect(int x, int y, int w, int h) { (void)x; (void)y; (void)w; (void)h; }
void gpu_vram_dirty_mark_all(void) {}
void psx_fatal_halt(const char *reason) {
    fprintf(stderr, "FAIL fatal halt: %s\n", reason);
    exit(1);
}

static _Alignas(16384) uint16_t vram[W * H];
static uint16_t native[2][W * H];
static uint32_t *display[2];

typedef struct {
    void (*set_mask)(int set, int check);
    void (*fill)(int x, int y, int w, int h, uint16_t c);
    void (*copy)(int sx, int sy, int dx, int dy, int w, int h);
    void (*write)(int x, int y, uint16_t p);
    uint16_t (*read)(int x, int y);
    void (*in)(int x, int y, int w, int h, const uint16_t *d);
    void (*out)(int x, int y, int w, int h, uint16_t *d);
    int (*hires)(uint32_t *o, int pitch, int x, int y, int w, int h);
} Ops;

static uint32_t rng;
static uint32_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; }

/* gpu.c's CPU->VRAM path: mask test against VRAM, then hand over a copy. */
static void upload(const Ops *o, int set, int check, int x, int y, int w, int h) {
    static uint16_t data[W * H];
    for (int i = 0; i < w * h; ++i) {
        const int vx = (x + i % w) & (W - 1), vy = (y + i / w) & (H - 1);
        uint16_t p = (uint16_t)rnd();
        if (check && (o->read(vx, vy) & 0x8000)) p = vram[vy * W + vx];
        else if (set) p |= 0x8000;
        vram[vy * W + vx] = p;
        data[i] = p;
    }
    o->in(x, y, w, h, data);
}

/* PSX_METAL_VRAM_TEST_TRACE=1: digest native VRAM after every step, to name
 * the first step where the two runs part. */
static uint64_t trace[2][400];
static int tracing;
static uint32_t last_kind[2][400];
static uint64_t fnv(const void *p, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; ++i) { h ^= ((const uint8_t *)p)[i]; h *= 0x100000001b3ull; }
    return h;
}

static void script(const Ops *o, int scale, int slot, uint32_t seed) {
    rng = seed;
    int set = 0, check = 0;
    const int steps = getenv("PSX_METAL_VRAM_TEST_STEPS") ? atoi(getenv("PSX_METAL_VRAM_TEST_STEPS")) : 400;
    for (int step = 0; step < steps; ++step) {
        if (tracing && step) {
            static uint16_t snap[W * H];
            const uint32_t keep = rng;
            o->out(0, 0, W, H, snap);
            rng = keep;
            trace[slot][step - 1] = fnv(snap, sizeof snap);
        }
        const uint32_t k = rnd() % 10;
        last_kind[slot][step] = k;
        const int x = (int)(rnd() % W), y = (int)(rnd() % H);
        if (k == 0) {
            set = (int)(rnd() & 1);
            check = (int)(rnd() & 1);
            o->set_mask(set, check);
        } else if (k <= 2) {
            const int fw = (int)(rnd() % 200) + 1, fh = (int)(rnd() % 200) + 1;
            const uint16_t fc = (uint16_t)(rnd() & 0xFFFF);
            o->fill(x, y, fw, fh, fc);
        } else if (k <= 5) {
            /* Overlapping copies (small offsets) as often as distant ones. */
            const int near = rnd() & 1;
            const int sx = near ? x + (int)(rnd() % 9) - 4 : (int)(rnd() % W);
            const int sy = near ? y + (int)(rnd() % 9) - 4 : (int)(rnd() % H);
            const int cw = (int)(rnd() % 160) + 1, ch = (int)(rnd() % 160) + 1;
            o->copy(sx, sy, x, y, cw, ch);
        } else if (k <= 7) {
            const int uw = (int)(rnd() % 96) + 1, uh = (int)(rnd() % 96) + 1;
            upload(o, set, check, x, y, uw, uh);
        } else if (k == 8) {
            o->write(x, y, (uint16_t)rnd());
            vram[y * W + x] = o->read(x, y);
        } else {
            (void)o->read(x, y);
        }
    }
    o->out(0, 0, W, H, native[slot]);
    const int n = o->hires(display[slot], VIEW_W * scale * 4, 352, 16, VIEW_W, VIEW_H);
    assert(n == VIEW_W * scale * VIEW_H * scale);
}

static void sw_mask(int set, int check) { sw_set_mask_bits(set, check); }

static void capture_present(CVPixelBufferRef surface, int x, int y, int w, int h,
                            int out_w, int out_h, int aa, uint32_t *pixels) {
    int got_w = 0, got_h = 0;
    assert(metal_renderer_present_direct(0, x, y, w, h, out_w, out_h, aa, 0,
                                         &got_w, &got_h));
    assert(got_w == out_w && got_h == out_h);
    assert(CVPixelBufferLockBaseAddress(surface, kCVPixelBufferLock_ReadOnly) == kCVReturnSuccess);
    const uint8_t *base = CVPixelBufferGetBaseAddress(surface);
    const size_t pitch = CVPixelBufferGetBytesPerRow(surface);
    for (int row = 0; row < out_h; row++)
        memcpy(pixels + (size_t)row * out_w, base + (size_t)row * pitch,
               (size_t)out_w * sizeof *pixels);
    const uint32_t *pad = (const uint32_t *)(base + (size_t)out_h * pitch);
    for (int col = 0; col < out_w; col++) assert(pad[col] == 0xff000000u);
    CVPixelBufferUnlockBaseAddress(surface, kCVPixelBufferLock_ReadOnly);
}

static void test_ordered_uploads(const GpuRenderBackend *metal) {
    const uint16_t first[] = {0x001f, 0x03e0};
    const uint16_t second = 0x7c00;
    const uint16_t fill = 0x4210;
    uint16_t result[4];

    metal->set_scale(4);
    memset(vram, 0, sizeof vram);
    metal->init(vram);
    metal->fill_rect(0, 0, 4, 1, fill);
    metal->vram_transfer_in(1, 0, 2, 1, first);
    metal_renderer_submit_uploads();
    metal->vram_transfer_in(2, 0, 1, 1, &second);
    metal->vram_transfer_out(0, 0, 4, 1, result);
    assert(result[0] == fill && result[1] == first[0] &&
           result[2] == second && result[3] == fill);

    /* A read must also wait when the early submission is the only buffer. */
    metal->fill_rect(0, 0, 4, 1, fill);
    metal->vram_transfer_in(1, 0, 2, 1, first);
    metal_renderer_submit_uploads();
    assert(metal->vram_read(1, 0) == first[0]);

    /* The CPU scanout path sees both the pending draw and the upload. */
    metal->fill_rect(0, 0, 4, 1, fill);
    metal->vram_upload_open(1);
    vram[1] = second;
    metal_renderer_sync_cpu_scanout();
    assert(vram[1] == second);
    metal->vram_transfer_in(1, 0, 1, 1, &second);
    metal->vram_upload_open(0);
    metal_renderer_sync_cpu_scanout();
    assert(vram[0] == fill && vram[1] == second);
}

static void test_present(const GpuRenderBackend *metal) {
    /* The scanout crosses both VRAM edges. Downsampling an integer scale
     * should recover the original texels, including those past the wrap. */
    const uint16_t corners[] = {0x001f, 0x03e0, 0x7c00, 0x7fff};
    metal->set_scale(4);
    memset(vram, 0, sizeof vram);
    metal->init(vram);
    metal->vram_transfer_in(W - 1, H - 1, 2, 2, corners);
    CVPixelBufferRef surface = metal_renderer_present_pixel_buffer(0, 96, 72);
    assert(surface);
    uint32_t wrapped[4];
    capture_present(surface, W - 1, H - 1, 2, 2, 2, 2, 0, wrapped);
    assert(wrapped[0] == 0xffff0000u && wrapped[1] == 0xff00ff00u);
    assert(wrapped[2] == 0xff0000ffu && wrapped[3] == 0xffffffffu);

    /* At 1x, FXAA softens a stair-stepped edge at the larger output size
     * without affecting flat areas or writing back to guest VRAM. */
    enum { SRC_W = 32, SRC_H = 24, OUT_W = 64, OUT_H = 48 };
    uint16_t source[SRC_W * SRC_H], unchanged[SRC_W * SRC_H];
    uint32_t off[SRC_W * SRC_H], filtered[OUT_W * OUT_H];
    for (int y = 0; y < SRC_H; y++)
        for (int x = 0; x < SRC_W; x++)
            source[y * SRC_W + x] = y > 6 + x / 4 ? 0x7fff : 0;
    metal->set_scale(1);
    metal->init(vram);
    metal->vram_transfer_in(0, 0, SRC_W, SRC_H, source);
    capture_present(surface, 0, 0, SRC_W, SRC_H, SRC_W, SRC_H, 0, off);
    for (int i = 0; i < SRC_W * SRC_H; i++)
        assert(off[i] == (source[i] ? 0xffffffffu : 0xff000000u));
    for (int aa = 1; aa <= 2; aa++) {
        capture_present(surface, 0, 0, SRC_W, SRC_H, OUT_W, OUT_H, aa, filtered);
        assert(filtered[0] == 0xff000000u && filtered[OUT_W * OUT_H - 1] == 0xffffffffu);
        int mixed = 0;
        for (int i = 0; i < OUT_W * OUT_H; i++) {
            const uint32_t original = source[(i / OUT_W / 2) * SRC_W + (i % OUT_W / 2)]
                ? 0xffffffffu : 0xff000000u;
            if (filtered[i] != original) {
                const int y = i / OUT_W, x = i % OUT_W;
                assert(abs(y / 2 - (6 + x / 8)) <= 1);
                mixed++;
            }
        }
        printf("FXAA mode %d modified %d pixels\n", aa, mixed);
        assert(mixed > 0);
    }
    metal->vram_transfer_out(0, 0, SRC_W, SRC_H, unchanged);
    assert(memcmp(unchanged, source, sizeof source) == 0);
}

enum { PGXP_VIEW = 32, PGXP_SCALE = 4, PGXP_SIZE = PGXP_VIEW * PGXP_SCALE };
static uint32_t pgxp_frame[PGXP_SIZE * PGXP_SIZE];

static uint64_t draw_pgxp_scene(const GpuRenderBackend *metal) {
    metal->draw_textured_triangle(2, 2, 0, 0, 28, 2, 7, 0, 2, 28, 0, 7,
                                  0, 0, 8 | (2 << 7));
    metal->draw_textured_rect(20, 20, 8, 8, 0, 0, 0, 0, 8 | (2 << 7));
    assert(metal->render_display_hires(pgxp_frame, PGXP_SIZE * 4,
                                      0, 0, PGXP_VIEW, PGXP_VIEW)
           == PGXP_SIZE * PGXP_SIZE);
    return fnv(pgxp_frame, sizeof pgxp_frame);
}

static void test_pgxp(const GpuRenderBackend *metal) {
    metal->set_scale(PGXP_SCALE);
    memset(vram, 0, sizeof vram);
    metal->init(vram);
    metal->set_draw_area(0, 0, W - 1, H - 1);

    /* A textured triangle and an ordinary sprite share a small atlas. */
    uint16_t atlas[8 * 8];
    for (int i = 0; i < 8 * 8; ++i)
        atlas[i] = (uint16_t)(1 + i % 8 * 4 + (i / 8 * 4 << 5));
    metal->vram_transfer_in(512, 0, 8, 8, atlas);
    metal->set_color_modulation(128, 128, 128, 1);
    metal->set_texture_filter(0);
    const uint64_t nearest = draw_pgxp_scene(metal);
    metal->set_texture_filter(2);
    assert(draw_pgxp_scene(metal) == nearest);
    metal->init(vram);
    assert(metal->texture_filter() == 2);

    /* Perspective alone qualifies the polygon for Stable World. The sprite
     * still point samples and the next polygon must return to affine. */
    metal->fill_rect(0, 0, PGXP_VIEW, PGXP_VIEW, 0);
    metal->set_texture_filter(0);
    metal->set_perspective_triangle(1, 1.0f, 0.3f, 0.5f);
    const uint64_t perspective = draw_pgxp_scene(metal);
    assert(perspective != nearest);
    const size_t sprite_pixel = (24 * PGXP_SCALE + 1) * PGXP_SIZE + (24 * PGXP_SCALE + 3);
    const uint32_t sprite = pgxp_frame[sprite_pixel];
    metal->fill_rect(0, 0, PGXP_VIEW, PGXP_VIEW, 0);
    metal->set_texture_filter(2);
    metal->set_perspective_triangle(1, 1.0f, 0.3f, 0.5f);
    assert(draw_pgxp_scene(metal) != perspective);
    assert(pgxp_frame[sprite_pixel] == sprite);
    metal->fill_rect(0, 0, PGXP_VIEW, PGXP_VIEW, 0);
    assert(draw_pgxp_scene(metal) == nearest);

    /* A 0.75-pixel shift reaches the scaled rasterizer and is consumed
     * by an untextured triangle. It must not affect a later primitive. */
    const int32_t shift = 3 * 65536 / 4;
    metal->fill_rect(0, 0, PGXP_VIEW, PGXP_VIEW, 0);
    metal->set_precise_triangle(1, 2 * 65536 + shift, 2 * 65536,
                                   28 * 65536 + shift, 2 * 65536,
                                   2 * 65536 + shift, 28 * 65536);
    metal->draw_flat_triangle(2, 2, 28, 2, 2, 28, 0x7fff);
    assert(metal->render_display_hires(pgxp_frame, PGXP_SIZE * 4, 0, 0, PGXP_VIEW, PGXP_VIEW)
           == PGXP_SIZE * PGXP_SIZE);
    assert(pgxp_frame[12 * PGXP_SIZE + 9] == 0xff000000u);
    assert(pgxp_frame[12 * PGXP_SIZE + 13] == 0xffffffffu);
    metal->fill_rect(0, 0, PGXP_VIEW, PGXP_VIEW, 0);
    assert(draw_pgxp_scene(metal) == nearest);
}

static void projected(const GpuRenderBackend *metal, float z0, float z1, float z2) {
    metal->set_precise_triangle(1, 4 << 16, 4 << 16, 28 << 16, 4 << 16, 4 << 16, 28 << 16);
    metal->set_depth_triangle(1, z0, z1, z2);
}

static void projected_flat(const GpuRenderBackend *metal, float z, uint16_t color) {
    projected(metal, z, z, z);
    metal->draw_flat_triangle(4, 4, 28, 4, 4, 28, color);
}

static uint32_t pgxp_pixel(const GpuRenderBackend *metal, int x, int y) {
    assert(metal->render_display_hires(pgxp_frame, PGXP_SIZE * 4, 0, 0, PGXP_VIEW, PGXP_VIEW)
           == PGXP_SIZE * PGXP_SIZE);
    return pgxp_frame[y * PGXP_SIZE + x];
}

static void test_pgxp_depth_colour_seams(const GpuRenderBackend *metal) {
    const uint16_t red = 0x001f, green = 0x03e0, blue = 0x7c00;
    metal->set_scale(PGXP_SCALE);
    memset(vram, 0, sizeof vram);
    metal->init(vram);
    metal->set_draw_area(0, 0, W - 1, H - 1);
    metal_renderer_configure_pgxp(1, 0, 0, 0);
    /* An eligible but clipped triangle can allocate the depth target while
     * an ordinary colour pass is still open. Only attach it on a new pass. */
    metal->draw_flat_triangle(4, 4, 28, 4, 4, 28, 0);
    metal->set_precise_triangle(1, -28 * 65536, 4 << 16, -4 * 65536, 4 << 16, -28 * 65536, 28 << 16);
    metal->set_depth_triangle(1, 2000, 2000, 2000);
    metal->draw_flat_triangle(-28, 4, -4, 4, -28, 28, 0);
    metal->draw_flat_triangle(4, 4, 28, 4, 4, 28, 0);
    projected_flat(metal, 2000, red);
    projected_flat(metal, 4000, green);
    assert(pgxp_pixel(metal, 32, 32) == 0xffff0000u);
    projected_flat(metal, 2030, blue);
    assert(pgxp_pixel(metal, 32, 32) == 0xff0000ffu);
    projected_flat(metal, 900, green);
    assert(pgxp_pixel(metal, 32, 32) == 0xff00ff00u);
    projected_flat(metal, 4000, red);
    assert(pgxp_pixel(metal, 32, 32) == 0xff00ff00u);
    metal_renderer_pgxp_present();
    projected_flat(metal, 4000, blue);
    assert(pgxp_pixel(metal, 32, 32) == 0xff0000ffu);

    /* A transparent texture writes neither colour nor depth. */
    metal->fill_rect(0, 0, PGXP_VIEW, PGXP_VIEW, 0);
    metal->set_texture_filter(0);
    projected(metal, 2000, 2000, 2000);
    metal->draw_textured_triangle(4, 4, 0, 0, 28, 4, 7, 0, 4, 28, 0, 7,
                                  0, 0, 8 | (2 << 7));
    projected_flat(metal, 4000, green);
    assert(pgxp_pixel(metal, 32, 32) == 0xff00ff00u);

    metal_renderer_configure_pgxp(1, 0, 0, 0);
    metal->fill_rect(0, 0, PGXP_VIEW, PGXP_VIEW, 0);
    projected_flat(metal, 2000, red);
    assert(pgxp_pixel(metal, 15, 32) == 0xff000000u);
    metal_renderer_configure_pgxp(1, 0, 1, 0);
    metal->fill_rect(0, 0, PGXP_VIEW, PGXP_VIEW, 0);
    projected_flat(metal, 2000, red);
    assert(pgxp_pixel(metal, 15, 32) == 0xffff0000u);
    assert(pgxp_pixel(metal, 13, 32) == 0xff000000u);

    metal_renderer_configure_pgxp(0, 0, 0, 0);
    projected(metal, 1024, 4096, 4096);
    metal->draw_gouraud_triangle(4, 4, red, 28, 4, green, 4, 28, blue);
    const uint32_t affine_pixel = pgxp_pixel(metal, 56, 32);
    metal_renderer_configure_pgxp(0, 1, 0, 0);
    projected(metal, 1024, 4096, 4096);
    metal->draw_gouraud_triangle(4, 4, red, 28, 4, green, 4, 28, blue);
    const uint32_t corrected_pixel = pgxp_pixel(metal, 56, 32);
    assert(((corrected_pixel >> 16) & 255u) > ((affine_pixel >> 16) & 255u));
    metal->draw_gouraud_triangle(4, 4, red, 28, 4, green, 4, 28, blue);
    assert(pgxp_pixel(metal, 56, 32) == affine_pixel);
    metal_renderer_configure_pgxp(0, 0, 0, 4096.0f);
}

int main(void) {
    const GpuRenderBackend *metal = metal_backend_get();
    tracing = getenv("PSX_METAL_VRAM_TEST_TRACE") != NULL;
    if (!metal) {
        printf("SKIP no Metal device with read-write textures\n");
        return 77;
    }
    test_ordered_uploads(metal);
    test_present(metal);
    test_pgxp(metal);
    test_pgxp_depth_colour_seams(metal);
    metal->set_scale(1);
    /* The software reference stops at SW_MAX_INTERNAL_SCALE (4). */
    static const int scales[] = {1, 2, 4};
    for (size_t si = 0; si < sizeof scales / sizeof scales[0]; ++si) {
        const int scale = scales[si];
        for (int i = 0; i < 2; ++i)
            display[i] = malloc((size_t)VIEW_W * scale * VIEW_H * scale * 4);
        for (uint32_t seed = 1; seed <= 6; ++seed) {
            /* Same opening VRAM for both runs. */
            rng = seed * 2654435761u;
            for (int i = 0; i < W * H; ++i) vram[i] = (uint16_t)rnd();
            static uint16_t opening[W * H];
            memcpy(opening, vram, sizeof vram);

            metal->set_scale(scale);
            metal->init(vram);
            metal->set_draw_area(0, 0, W - 1, H - 1);
            const Ops m = {metal->set_mask_bits, metal->fill_rect, metal->copy_rect,
                           metal->vram_write, metal->vram_read, metal->vram_transfer_in,
                           metal->vram_transfer_out, metal->render_display_hires};
            script(&m, scale, 0, seed);

            memcpy(vram, opening, sizeof vram);
            sw_renderer_init(vram);
            sw_renderer_set_scale(scale);
            /* A new mirror starts blank; load it from VRAM as the Metal
             * backend's init loads its surfaces. */
            sw_vram_transfer_in(0, 0, W, H, opening);
            const Ops s = {sw_mask, sw_fill_rect, sw_copy_rect, sw_vram_write, sw_vram_read,
                           sw_vram_transfer_in, sw_vram_transfer_out, sw_render_display_hires};
            script(&s, scale, 1, seed);
            sw_renderer_set_scale(1);

            if (memcmp(native[0], native[1], sizeof native[0]) != 0) {
                for (int i = 0; tracing && i < 399; ++i)
                    if (trace[0][i] != trace[1][i]) {
                        printf("first differing step %d (kind %u)\n", i, last_kind[0][i]);
                        break;
                    }
                for (int i = 0; i < W * H; ++i)
                    if (native[0][i] != native[1][i]) {
                        printf("FAIL %dx seed %u: native VRAM differs first at (%d,%d): "
                               "metal %04x software %04x\n", scale, seed, i % W, i / W,
                               native[0][i], native[1][i]);
                        break;
                    }
                return 1;
            }
            const size_t px = (size_t)VIEW_W * scale * VIEW_H * scale;
            for (size_t i = 0; i < px; ++i)
                if (display[0][i] != display[1][i]) {
                    printf("FAIL %dx seed %u: display differs at pixel %zu: metal %08x "
                           "software %08x\n", scale, seed, i, display[0][i], display[1][i]);
                    return 1;
                }
        }
        printf("%dx: 6 scripts, native VRAM and display identical to software\n", scale);
        for (int i = 0; i < 2; ++i) free(display[i]);
    }
    return 0;
}
