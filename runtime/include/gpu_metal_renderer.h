#ifndef PSX_GPU_METAL_RENDERER_H
#define PSX_GPU_METAL_RENDERER_H

/* Metal GPU-surface backend (gpu_metal_renderer.m), modelled on the OpenGL
 * backend: the authoritative VRAM is an RGBA8 texture at the internal scale
 * (alpha carries the PS1 mask bit), with a native 16-bit copy for texture
 * sampling and CPU readback. gpu.c's array is the CPU mirror, written by CPU
 * transfers at once and brought up to date from the GPU before any guest
 * readback.
 *
 * Built only with PSX_METAL_RENDERER (macOS). */

#include "gpu_render.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The backend table, or NULL when Metal or read-write textures are
 * unavailable on this machine. */
const GpuRenderBackend *metal_backend_get(void);
/* Optional host-only PGXP depth, colour and seam controls. */
void metal_renderer_configure_pgxp(int depth, int colour, int seam, float threshold);
int metal_renderer_pgxp_render_wanted(void);
void metal_renderer_pgxp_present(void);
int metal_renderer_pgxp_stats(uint64_t *tested, uint64_t *expanded, uint64_t clears[5]);
/* Dithering mode: 0 off (24-bit true color), 1 native-grid, 2 high-res grid. */
void metal_renderer_set_dithering(int mode);
/* Submits queued GPU work and waits for it. */
void metal_renderer_finish(void);
void metal_renderer_submit_uploads(void);
void metal_renderer_sync_cpu_scanout(void);
/* Capture RGBA8 surface colours in the same basis as OpenGL's FBO readback. */
int metal_renderer_capture_display_hires(uint32_t *out, int pitch,
                                         int dx, int dy, int dw, int dh);
/* Direct present: two IOSurface-backed CVPixelBufferRefs (index 0 and 1)
 * of at least width x height (BGRA) that the window's SDL textures wrap, or
 * NULL. The backend keeps ownership. present_direct writes display rect
 * (dx, dy, dw, dh) into surface `index` on the GPU and waits for it, with a
 * black row below. With out_w x out_h set and the internal image more than
 * 1.25x larger at a higher internal scale, it resolves the area to that size.
 * FXAA (aa=1) and FXAA HQ (aa=2) work at the output size when supplied.
 * Linear selects the resampling filter outside the area resolve. The
 * written size is returned in img_w and img_h. Returns 0 on failure. */
void *metal_renderer_present_pixel_buffer(int index, int width, int height);
int metal_renderer_present_direct(int index, int dx, int dy, int dw, int dh,
                                  int out_w, int out_h, int aa, int linear,
                                  int *img_w, int *img_h);
/* As present_direct, from the native-wide surface of the display buffer at
 * VRAM x base_x: all of its columns, rows dy .. dy + dh - 1. Its centre is
 * first refreshed from the canonical frame. 0 when the buffer has no wide
 * surface yet. */
int metal_renderer_present_wide_direct(int index, int base_x, int dy, int dh,
                                       int out_w, int out_h, int aa, int linear,
                                       int *img_w, int *img_h);

#ifdef __cplusplus
}
#endif

#endif
