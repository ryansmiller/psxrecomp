/* Renderer-only fixtures do not link the game GPU or the texture pack loader. */
#include "gpu_hd_textures.h"
#include "gpu.h"

GpuDisplayInfo metal_fixture_display_info;
int gpu_display_is_depth24(void) { return metal_fixture_display_info.depth24; }
void gpu_get_display_info(GpuDisplayInfo *out) { *out = metal_fixture_display_info; }

int g_ws_bd_phase_mode, g_ws_bd_phase_thresh, g_ws_tex_edge_pct;
int psx_ws_prim_is_tagged(void) { return 0; }
int gpu_ws_nw_flat_backdrop_enabled(void) { return 0; }
int gpu_ws_netplay_local_viewport_width(void) { return 0; }
int gpu_ws_background_requires_full_composite(void) { return 0; }
int gpu_ws_full_height_rows(int x0, int y0, int x1, int y1, int *row0, int *row1) {
    (void)x0; (void)y0; (void)x1; (void)y1; (void)row0; (void)row1;
    return 0;
}

int gpu_hd_textures_replacements_enabled(void) { return 0; }
void gpu_hd_textures_note_applied(void) {}
void gpu_hd_textures_release_image(GpuHdTextureImage *image) { (void)image; }
int gpu_hd_textures_acquire_draw(uint16_t tp, uint16_t cx, uint16_t cy,
                                const int limits[4], uint32_t window, int semi,
                                GpuHdTextureImage *image) {
    (void)tp; (void)cx; (void)cy; (void)limits; (void)window; (void)semi; (void)image;
    return 0;
}
