/* Replays renderer recordings (gpu_render_record.h) through the software
 * renderer, then through the Metal rasterizer, and compares them.
 *
 *   gr_replay RECORDING...
 *
 * Pass 1 uses the CPU rasterizer. It must reproduce every recorded read,
 * draw-area query and VRAM readback, and end on the recording's closing
 * snapshot exactly. A mismatch means the recording is incomplete, so the
 * renderer comparison would be meaningless.
 * Pass 2 sets PSX_METAL_RASTERIZER=1 and honors the recorded batching
 * windows. Each op's observable output (reads, readbacks, decoded display
 * images, dirty rows) is hashed and must equal pass 1's at every op, and the
 * final state must match pass 1 byte for byte. Exit status 0 means every
 * recording passed. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "grr_scanout_replay.h"
#include "gpu_sw_renderer.h"
#ifdef PSX_MACOS_METAL_RASTERIZER
#include "../src/gpu_metal_rasterizer.h"
#endif

enum { VRAM_W = 1024, VRAM_H = 512, MAX_SCALE = 4 };

/* Link stubs for the renderer's dependencies outside the software backend. */
int g_ws_bd_stretch_on, g_ws_bd_stretch_pct;
int psx_ws_prim_in_backdrop(void) { return 0; }
int g_psx_vram_dirty_tracking = 1;
/* gpu_metal_renderer.m links into every Metal target; this replay never
 * selects that backend, so a halt there is a failure. */
void psx_fatal_halt(const char *reason) {
    fprintf(stderr, "FAIL fatal halt: %s\n", reason);
    exit(1);
}

static unsigned char g_dirty[VRAM_H];
void gpu_vram_dirty_mark_row_impl(uint32_t y) { if (y < VRAM_H) g_dirty[y] = 1; }
void gpu_vram_dirty_mark_rect(int x, int y, int w, int h) {
    (void)x; (void)w;
    for (int row = y; row < y + h; ++row) g_dirty[row & (VRAM_H - 1)] = 1;
}
void gpu_vram_dirty_mark_all(void) { memset(g_dirty, 1, sizeof g_dirty); }

/* Page-aligned like the runtime's VRAM, so Metal uses it in place. */
static _Alignas(16384) uint16_t g_vram[VRAM_W * VRAM_H];
/* --compare-only: generated recordings hold placeholder results, so only
 * the CPU and Metal passes are compared with each other. */
static int g_compare_only;

typedef struct {
    const uint8_t *p, *end;
    int bad;
} Reader;

static void take(Reader *r, void *out, size_t size) {
    if ((size_t)(r->end - r->p) < size) {
        r->bad = 1;
        memset(out, 0, size);
        return;
    }
    memcpy(out, r->p, size);
    r->p += size;
}

static int32_t i32(Reader *r) { int32_t v; take(r, &v, sizeof v); return v; }

static uint64_t fnv(uint64_t h, const void *data, size_t size) {
    const uint8_t *b = data;
    for (size_t i = 0; i < size; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

typedef struct {
    uint64_t *hashes;      /* one per op */
    size_t ops;
    void *final_state;
    size_t final_size;
    unsigned char dirty[VRAM_H];
    uint64_t draws;
} Pass;

static const char *const k_names[GRR_OP_COUNT] = {
    "END", "SET_SCALE", "SET_TEXTURE_FILTER", "SET_SEMI", "SET_MASK", "SET_TEXWIN",
    "SET_COLOR_MOD", "SET_PRECISE", "SET_PERSPECTIVE", "FILL", "COPY", "FLAT_TRI",
    "GOURAUD_TRI", "TEX_TRI", "SHADED_TEX_TRI", "FLAT_RECT", "TEX_RECT",
    "TEX_RECT_SCALED", "LINE", "SHADED_LINE", "RENDER_DISPLAY",
    "RENDER_DISPLAY_HIRES", "VRAM_WRITE", "VRAM_READ", "TRANSFER_IN",
    "TRANSFER_OUT", "SET_DRAW_AREA", "GET_DRAW_AREA", "SET_DRAW_OFFSET",
    "BATCH_BEGIN", "BATCH_END", "BATCH_SYNC", "UNSUPPORTED", "WIDE_CONFIGURE",
    "WIDE_SET_VIEW", "WIDE_SET_TARGET", "WIDE_DISABLE_TARGET", "DISPLAY_MODE", "SCANOUT_RGB888",
};

/* Reports where two snapshots differ: settings, native VRAM or the mirror. */
static void describe_difference(const uint8_t *a, const uint8_t *b, size_t size) {
    int32_t scale;
    memcpy(&scale, a + 8, sizeof scale);
    const size_t native = (size_t)VRAM_W * VRAM_H * 2;
    const size_t mirror = scale > 1 ? native * (size_t)scale * (size_t)scale : 0;
    const size_t header = size - native - mirror;
    if (memcmp(a, b, header) != 0) fprintf(stderr, "  renderer settings differ\n");
    const struct { const char *name; size_t offset, bytes; int width; } regions[] = {
        {"native VRAM", header, native, VRAM_W},
        {"high-resolution mirror", header + native, mirror, VRAM_W * scale},
    };
    for (int r = 0; r < 2; ++r) {
        const uint16_t *pa = (const uint16_t *)(a + regions[r].offset);
        const uint16_t *pb = (const uint16_t *)(b + regions[r].offset);
        size_t count = 0, first = 0;
        int min_y = INT32_MAX, max_y = -1;
        for (size_t i = 0; i < regions[r].bytes / 2; ++i)
            if (pa[i] != pb[i]) {
                if (!count++) first = i;
                const int y = (int)(i / (size_t)regions[r].width);
                if (y < min_y) min_y = y;
                if (y > max_y) max_y = y;
            }
        if (count)
            fprintf(stderr, "  %s: %zu pixels differ, first (%zu,%zu) replay %04x recorded %04x,"
                    " rows %d-%d\n", regions[r].name, count, first % (size_t)regions[r].width,
                    first / (size_t)regions[r].width, pa[first], pb[first], min_y, max_y);
    }
}

/* Runs one pass. Returns 0 and prints the reason on any failure. */
static int run(const char *name, const uint8_t *data, size_t size, int metal,
               Pass *pass, uint64_t counts[GRR_OP_COUNT]) {
    Reader r = {data, data + size, 0};
    char magic[8];
    take(&r, magic, sizeof magic);
    const uint32_t version = (uint32_t)i32(&r);
    const uint32_t state_size = (uint32_t)i32(&r);
    if (r.bad || memcmp(magic, GRR_MAGIC, 8) != 0 || !grr_version_supported(version) ||
        (size_t)(r.end - r.p) < state_size) {
        fprintf(stderr, "%s: not a supported renderer recording\n", name);
        return 0;
    }
    setenv("PSX_METAL_RASTERIZER", metal ? "1" : "0", 1);
    /* Compare every batch on Metal unless the caller sets a cutoff. */
    setenv("PSX_METAL_BATCH_MIN_PIXELS", "0", 0);
    sw_renderer_init(g_vram);
    if (!sw_state_load(r.p, state_size)) {
        fprintf(stderr, "%s: opening snapshot does not load\n", name);
        return 0;
    }
    r.p += state_size;
    memset(g_dirty, 0, sizeof g_dirty);

    size_t capacity = 1 << 16;
    pass->hashes = malloc(capacity * sizeof *pass->hashes);
    pass->ops = 0;
    uint32_t *display = malloc((size_t)VRAM_W * MAX_SCALE * VRAM_H * MAX_SCALE * 4);
    uint16_t *pixels = malloc((size_t)VRAM_W * VRAM_H * sizeof *pixels);
    int ok = pass->hashes && display && pixels;
    while (ok) {
        uint8_t code;
        take(&r, &code, 1);
        if (r.bad || code >= GRR_OP_COUNT || (version == 1u && code >= GRR_DISPLAY_MODE)) {
            fprintf(stderr, "%s: truncated or unknown op at byte %td\n", name, r.p - data);
            ok = 0;
            break;
        }
        if (code == GRR_END) break;
        if (code == GRR_UNSUPPORTED) {
            fprintf(stderr, "%s: recording used the wide compositor or re-initialized\n", name);
            ok = 0;
            break;
        }
        if (counts) counts[code]++;
        uint64_t h = 1469598103934665603ull ^ code;
        int32_t a[20];
        switch (code) {
        case GRR_SET_SCALE: sw_renderer_set_scale(i32(&r)); break;
        case GRR_SET_TEXTURE_FILTER: sw_set_texture_filter(i32(&r)); break;
        case GRR_SET_SEMI: a[0] = i32(&r); a[1] = i32(&r);
            sw_set_semi_transparency(a[0], a[1]); break;
        case GRR_SET_MASK: a[0] = i32(&r); a[1] = i32(&r); sw_set_mask_bits(a[0], a[1]); break;
        case GRR_SET_TEXWIN: sw_set_texture_window((uint32_t)i32(&r)); break;
        case GRR_SET_COLOR_MOD:
            for (int i = 0; i < 4; ++i) a[i] = i32(&r);
            sw_set_color_modulation(a[0], a[1], a[2], a[3]); break;
        case GRR_SET_PRECISE:
            for (int i = 0; i < 7; ++i) a[i] = i32(&r);
            sw_set_precise_triangle(a[0], a[1], a[2], a[3], a[4], a[5], a[6]); break;
        case GRR_SET_PERSPECTIVE: {
            float q[3];
            a[0] = i32(&r);
            take(&r, q, sizeof q);
            sw_set_perspective_triangle(a[0], q[0], q[1], q[2]);
            break;
        }
        case GRR_FILL:
            for (int i = 0; i < 5; ++i) a[i] = i32(&r);
            sw_fill_rect(a[0], a[1], a[2], a[3], (uint16_t)a[4]); break;
        case GRR_COPY:
            for (int i = 0; i < 6; ++i) a[i] = i32(&r);
            sw_copy_rect(a[0], a[1], a[2], a[3], a[4], a[5]); break;
        case GRR_FLAT_TRI:
            for (int i = 0; i < 7; ++i) a[i] = i32(&r);
            sw_draw_flat_triangle(a[0], a[1], a[2], a[3], a[4], a[5], (uint16_t)a[6]); break;
        case GRR_GOURAUD_TRI:
            for (int i = 0; i < 9; ++i) a[i] = i32(&r);
            sw_draw_gouraud_triangle(a[0], a[1], (uint16_t)a[2], a[3], a[4], (uint16_t)a[5],
                                     a[6], a[7], (uint16_t)a[8]); break;
        case GRR_TEX_TRI:
            for (int i = 0; i < 15; ++i) a[i] = i32(&r);
            sw_draw_textured_triangle(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
                                      a[8], a[9], a[10], a[11], (uint16_t)a[12],
                                      (uint16_t)a[13], (uint16_t)a[14]); break;
        case GRR_SHADED_TEX_TRI:
            for (int i = 0; i < 19; ++i) a[i] = i32(&r);
            sw_draw_shaded_textured_triangle(a[0], a[1], a[2], a[3], (uint32_t)a[4],
                a[5], a[6], a[7], a[8], (uint32_t)a[9], a[10], a[11], a[12], a[13],
                (uint32_t)a[14], (uint16_t)a[15], (uint16_t)a[16], (uint16_t)a[17], a[18]);
            break;
        case GRR_FLAT_RECT:
            for (int i = 0; i < 5; ++i) a[i] = i32(&r);
            sw_draw_flat_rect(a[0], a[1], a[2], a[3], (uint16_t)a[4]); break;
        case GRR_TEX_RECT:
            for (int i = 0; i < 9; ++i) a[i] = i32(&r);
            sw_draw_textured_rect(a[0], a[1], a[2], a[3], a[4], a[5], (uint16_t)a[6],
                                  (uint16_t)a[7], (uint16_t)a[8]); break;
        case GRR_TEX_RECT_SCALED:
            for (int i = 0; i < 11; ++i) a[i] = i32(&r);
            sw_draw_textured_rect_scaled(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
                                         (uint16_t)a[8], (uint16_t)a[9], (uint16_t)a[10]);
            break;
        case GRR_LINE:
            for (int i = 0; i < 5; ++i) a[i] = i32(&r);
            sw_draw_line(a[0], a[1], a[2], a[3], (uint16_t)a[4]); break;
        case GRR_SHADED_LINE:
            for (int i = 0; i < 6; ++i) a[i] = i32(&r);
            sw_draw_shaded_line(a[0], a[1], (uint16_t)a[2], a[3], a[4], (uint16_t)a[5]); break;
        case GRR_DISPLAY_MODE:
            for (int i = 0; i < 5; ++i) a[i] = i32(&r);
            if (!grr_display_mode_valid(a)) ok = 0;
            break;
        case GRR_SCANOUT_RGB888: {
            PsxDepth24Frame scanout;
            sw_metal_batch_sync();
            const uint16_t *image = grr_read_scanout(&r.p, r.end, &scanout, g_vram, pixels);
            if (!image) { ok = 0; break; }
            psx_depth24_render_frame(image, &scanout, display);
            h = fnv(h, display, (size_t)scanout.width * scanout.height * sizeof *display);
            break;
        }
        case GRR_RENDER_DISPLAY:
        case GRR_RENDER_DISPLAY_HIRES: {
            for (int i = 0; i < 6; ++i) a[i] = i32(&r);
            const int hires = code == GRR_RENDER_DISPLAY_HIRES;
            const size_t rows = (size_t)(a[4] > 0 ? a[4] : 0) * (hires ? MAX_SCALE : 1);
            const size_t bytes = (size_t)(a[0] > 0 ? a[0] : 0) * rows;
            if (bytes > (size_t)VRAM_W * MAX_SCALE * VRAM_H * MAX_SCALE * 4) {
                fprintf(stderr, "%s: display request too large\n", name);
                ok = 0;
                break;
            }
            memset(display, 0, bytes);
            const int result = hires
                ? sw_render_display_hires(display, a[0], a[1], a[2], a[3], a[4])
                : sw_render_display(display, a[0], a[1], a[2], a[3], a[4]);
            if (!g_compare_only && result != a[5]) {
                fprintf(stderr, "%s: op %zu %s returned %d, recorded %d\n", name, pass->ops,
                        k_names[code], result, a[5]);
                ok = 0;
            }
            h = fnv(h, display, bytes);
            break;
        }
        case GRR_VRAM_WRITE:
            for (int i = 0; i < 3; ++i) a[i] = i32(&r);
            sw_vram_write(a[0], a[1], (uint16_t)a[2]); break;
        case GRR_VRAM_READ: {
            for (int i = 0; i < 3; ++i) a[i] = i32(&r);
            const uint16_t value = sw_vram_read(a[0], a[1]);
            if (!g_compare_only && value != (uint16_t)a[2]) {
                fprintf(stderr, "%s: op %zu VRAM_READ(%d,%d)=%04x, recorded %04x\n", name,
                        pass->ops, a[0], a[1], value, (uint16_t)a[2]);
                ok = 0;
            }
            h = fnv(h, &value, sizeof value);
            break;
        }
        case GRR_TRANSFER_IN:
        case GRR_TRANSFER_OUT: {
            for (int i = 0; i < 4; ++i) a[i] = i32(&r);
            const size_t count = a[2] > 0 && a[3] > 0 ? (size_t)a[2] * (size_t)a[3] : 0;
            if (count > (size_t)VRAM_W * VRAM_H) { ok = 0; r.bad = 1; break; }
            take(&r, pixels, count * sizeof *pixels);
            if (code == GRR_TRANSFER_IN) {
                sw_vram_transfer_in(a[0], a[1], a[2], a[3], pixels);
            } else {
                uint16_t *out = malloc(count * sizeof *out + 1);
                sw_vram_transfer_out(a[0], a[1], a[2], a[3], out);
                if (!g_compare_only && memcmp(out, pixels, count * sizeof *out) != 0) {
                    fprintf(stderr, "%s: op %zu TRANSFER_OUT differs from the recording\n",
                            name, pass->ops);
                    ok = 0;
                }
                h = fnv(h, out, count * sizeof *out);
                free(out);
            }
            break;
        }
        case GRR_SET_DRAW_AREA:
            for (int i = 0; i < 4; ++i) a[i] = i32(&r);
            sw_set_draw_area(a[0], a[1], a[2], a[3]); break;
        case GRR_GET_DRAW_AREA: {
            int area[4];
            for (int i = 0; i < 4; ++i) a[i] = i32(&r);
            sw_get_draw_area(&area[0], &area[1], &area[2], &area[3]);
            h = fnv(h, area, sizeof area);
            if (!g_compare_only &&
                (area[0] != a[0] || area[1] != a[1] || area[2] != a[2] || area[3] != a[3])) {
                fprintf(stderr, "%s: op %zu GET_DRAW_AREA differs\n", name, pass->ops);
                ok = 0;
            }
            break;
        }
        case GRR_SET_DRAW_OFFSET: a[0] = i32(&r); a[1] = i32(&r);
            sw_set_draw_offset(a[0], a[1]); break;
        case GRR_BATCH_BEGIN: if (metal) sw_metal_batch_begin(); break;
        case GRR_BATCH_END: if (metal) sw_metal_batch_end(); break;
        case GRR_BATCH_SYNC: sw_metal_batch_sync(); break;
        /* Wide surfaces are not in the snapshot. Configuring them makes the
         * closing snapshot fail to save, which rejects the recording. */
        case GRR_WIDE_CONFIGURE: a[0] = i32(&r); a[1] = i32(&r);
            sw_wide_configure(a[0], a[1]); break;
        case GRR_WIDE_SET_VIEW:
            for (int i = 0; i < 4; ++i) a[i] = i32(&r);
            sw_wide_set_view(a[0], a[1], a[2], a[3]); break;
        case GRR_WIDE_SET_TARGET: sw_wide_set_target(i32(&r)); break;
        case GRR_WIDE_DISABLE_TARGET: sw_wide_disable_target(); break;
        default:
            fprintf(stderr, "%s: unhandled op %s\n", name, k_names[code]);
            ok = 0;
        }
        if (r.bad) {
            fprintf(stderr, "%s: truncated op %s\n", name, k_names[code]);
            ok = 0;
        }
        if (!ok) break;
        if (pass->ops == capacity) {
            capacity *= 2;
            uint64_t *grown = realloc(pass->hashes, capacity * sizeof *grown);
            if (!grown) { ok = 0; break; }
            pass->hashes = grown;
        }
        pass->hashes[pass->ops++] = h;
    }
    if (ok) {
        sw_metal_batch_sync();
        const uint32_t closing_size = (uint32_t)i32(&r);
        pass->final_size = sw_state_size();
        pass->final_state = malloc(pass->final_size);
        /* Generated recordings carry no closing snapshot (size 0). */
        if (r.bad || (closing_size && closing_size != pass->final_size) ||
            (size_t)(r.end - r.p) < closing_size ||
            !pass->final_state || !sw_state_save(pass->final_state, pass->final_size)) {
            fprintf(stderr, "%s: closing snapshot is missing or a different size\n", name);
            ok = 0;
        } else if (!metal && closing_size &&
                   memcmp(pass->final_state, r.p, closing_size) != 0) {
            fprintf(stderr, "%s: CPU replay does not reproduce the closing snapshot; "
                    "the recording missed a VRAM change\n", name);
            describe_difference(pass->final_state, r.p, closing_size);
            ok = 0;
        }
        memcpy(pass->dirty, g_dirty, sizeof g_dirty);
    }
    free(display);
    free(pixels);
    return ok;
}

int main(int argc, char **argv) {
    int first_file = 1;
    if (argc > 1 && strcmp(argv[1], "--compare-only") == 0) {
        g_compare_only = 1;
        first_file = 2;
    }
    if (argc <= first_file) {
        fprintf(stderr, "usage: %s [--compare-only] RECORDING...\n", argv[0]);
        return 2;
    }
    int failures = 0;
    for (int f = first_file; f < argc; ++f) {
        FILE *file = fopen(argv[f], "rb");
        if (!file) { perror(argv[f]); ++failures; continue; }
        fseek(file, 0, SEEK_END);
        const long size = ftell(file);
        fseek(file, 0, SEEK_SET);
        uint8_t *data = malloc((size_t)size);
        const int read_ok = data && fread(data, 1, (size_t)size, file) == (size_t)size;
        fclose(file);
        uint64_t counts[GRR_OP_COUNT] = {0};
        Pass cpu = {0}, gpu = {0};
        int ok = read_ok && run(argv[f], data, (size_t)size, 0, &cpu, counts);
#ifdef PSX_MACOS_METAL_RASTERIZER
        const uint64_t draws_before = psx_metal_completed_draws();
        ok = ok && run(argv[f], data, (size_t)size, 1, &gpu, NULL);
        if (ok) {
            size_t first = cpu.ops == gpu.ops ? SIZE_MAX : 0;
            for (size_t i = 0; i < cpu.ops && i < gpu.ops; ++i)
                if (cpu.hashes[i] != gpu.hashes[i]) { first = i; break; }
            if (first != SIZE_MAX) {
                fprintf(stderr, "%s: Metal output first differs at op %zu\n", argv[f], first);
                ok = 0;
            } else if (cpu.final_size != gpu.final_size ||
                       memcmp(cpu.final_state, gpu.final_state, cpu.final_size) != 0) {
                fprintf(stderr, "%s: Metal final VRAM or mirror differs\n", argv[f]);
                ok = 0;
            } else if (memcmp(cpu.dirty, gpu.dirty, sizeof cpu.dirty) != 0) {
                fprintf(stderr, "%s: Metal dirty rows differ\n", argv[f]);
                ok = 0;
            }
        }
        const uint64_t metal_primitives = psx_metal_completed_draws() - draws_before;
        uint64_t zero_copy, copied;
        psx_metal_flush_counts(&zero_copy, &copied);
#else
        const uint64_t metal_primitives = 0, zero_copy = 0, copied = 0;
#endif
        printf("%s: %s, %zu ops (", argv[f], ok ? "PASS" : "FAIL", cpu.ops);
        int first = 1;
        for (int op = 1; op < GRR_OP_COUNT; ++op)
            if (counts[op]) {
                printf("%s%s %llu", first ? "" : ", ", k_names[op], (unsigned long long)counts[op]);
                first = 0;
            }
        uint64_t hazards = 0, self_hazards = 0;
        sw_metal_batch_stats(&hazards, &self_hazards);
        printf("), %llu Metal primitives; so far %llu flushes in place, %llu copied, "
               "%llu hazard flushes, %llu self-overlapping on CPU\n",
               (unsigned long long)metal_primitives, (unsigned long long)zero_copy,
               (unsigned long long)copied, (unsigned long long)hazards,
               (unsigned long long)self_hazards);
        failures += !ok;
        free(cpu.hashes); free(gpu.hashes);
        free(cpu.final_state); free(gpu.final_state);
        free(data);
    }
    return failures ? 1 : 0;
}
