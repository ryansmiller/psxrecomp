#ifndef PSX_PGXP_SEAM_H
#define PSX_PGXP_SEAM_H

#include <math.h>
#include <stdlib.h>

/* Move the edges of a depth-tested triangle outwards with limited mitres.
 * B[k][i] locates each new vertex in the original triangle, so both
 * rasterizers preserve the same affine and perspective attributes. */
static float pgxp_seam_width(int mode, int scale) {
    static float fine_px = -1.0f;   /* PSX_PGXP_SEAM_PX: "fine" width in output px */
    if (fine_px < 0.0f) {
        const char *e = getenv("PSX_PGXP_SEAM_PX");
        fine_px = e && *e ? (float)atof(e) : 1.0f;
        if (fine_px < 0.0f) fine_px = 0.0f;
    }
    if (mode == 1) return scale > 1 ? fine_px / (float)scale : 0.0f;
    if (mode == 2) return scale > 1 ? 0.5f : 0.0f;   /* above 1x only, as fine */
    return 0.0f;
}
static int seam_expand(float x[3], float y[3], float e, float B[3][3]) {
    if (e <= 0.0f) return 0;
    const float area = (x[1] - x[0]) * (y[2] - y[0]) - (y[1] - y[0]) * (x[2] - x[0]);
    if (fabsf(area) < 1e-4f) return 0;
    const float sgn = area > 0.0f ? 1.0f : -1.0f;
    float nx[3], ny[3];   /* outward unit normal of edge k (k -> k+1) */
    for (int k = 0; k < 3; k++) {
        const int k1 = (k + 1) % 3;
        const float ex = x[k1] - x[k], ey = y[k1] - y[k], l = sqrtf(ex * ex + ey * ey);
        if (l < 1e-5f) return 0;
        nx[k] = sgn * ey / l; ny[k] = -sgn * ex / l;
    }
    float ox[3], oy[3];
    for (int k = 0; k < 3; k++) {
        const int kp = (k + 2) % 3;   /* edges kp and k meet at corner k */
        float mx = nx[kp] + nx[k], my = ny[kp] + ny[k];
        const float d = 1.0f + nx[kp] * nx[k] + ny[kp] * ny[k];
        if (d < 0.25f) {              /* sharp corner: limit the mitre to 2e */
            const float l = sqrtf(mx * mx + my * my);
            if (l > 1e-6f) { mx *= 2.0f / l; my *= 2.0f / l; }
        } else { mx /= d; my /= d; }
        ox[k] = x[k] + e * mx; oy[k] = y[k] + e * my;
    }
    const float inv = 1.0f / area;
    for (int k = 0; k < 3; k++) {
        for (int i = 0; i < 3; i++) {
            const int i1 = (i + 1) % 3, i2 = (i + 2) % 3;
            B[k][i] = ((x[i2] - x[i1]) * (oy[k] - y[i1]) - (y[i2] - y[i1]) * (ox[k] - x[i1])) * inv;
        }
    }
    for (int k = 0; k < 3; k++) { x[k] = ox[k]; y[k] = oy[k]; }
    return 1;
}
/* Extrapolate n attributes (stride apart) of 3 vertices with B. q != NULL:
 * perspective-correct with weights q (left unchanged; see seam_q). */
static void seam_attr(const float B[3][3], float *a, int stride, int n, const float *q) {
    float src[3][8];
    for (int i = 0; i < 3; i++) for (int j = 0; j < n; j++) src[i][j] = a[i * stride + j];
    for (int k = 0; k < 3; k++) {
        float Q = 0.0f;
        if (q) for (int i = 0; i < 3; i++) Q += B[k][i] * q[i];
        for (int j = 0; j < n; j++) {
            float v = 0.0f;
            if (q && Q > 1e-12f) {
                for (int i = 0; i < 3; i++) v += B[k][i] * q[i] * src[i][j];
                v /= Q;
            } else {
                for (int i = 0; i < 3; i++) v += B[k][i] * src[i][j];
            }
            a[k * stride + j] = v;
        }
    }
}
static void seam_q(const float B[3][3], float q[3]) {
    float o[3];
    for (int k = 0; k < 3; k++) { o[k] = 0.0f; for (int i = 0; i < 3; i++) o[k] += B[k][i] * q[i]; }
    for (int k = 0; k < 3; k++) q[k] = o[k] > 1e-9f ? o[k] : q[k];
}
static void seam_sz(const float B[3][3], float z[3]) {
    float limit = fmaxf(z[0], fmaxf(z[1], z[2])) > 65535.0f ? 2147483648.0f : 65535.0f;
    float o[3];
    for (int k = 0; k < 3; k++) {
        float iz = 0.0f;
        for (int i = 0; i < 3; i++) iz += B[k][i] / z[i];
        o[k] = iz > 1e-9f ? 1.0f / iz : z[k];
        if (o[k] < 1.0f) o[k] = 1.0f;
        if (o[k] > limit) o[k] = limit;
    }
    for (int k = 0; k < 3; k++) z[k] = o[k];
}

#endif
