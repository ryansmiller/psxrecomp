#ifndef GRR_SCANOUT_REPLAY_H
#define GRR_SCANOUT_REPLAY_H

#include <string.h>
#include "gpu_render_record.h"

/* A present can sample a partly delivered GP0 upload. Apply that prefix
 * to a temporary mirror without treating it as a 15-bit surface upload. */
static inline const uint16_t *grr_read_scanout(const uint8_t **cursor, const uint8_t *end,
                                              PsxDepth24Frame *frame,
                                              const uint16_t *vram, uint16_t *scratch)
{
    uint32_t upload[4];
    if ((size_t)(end - *cursor) < sizeof *frame + sizeof upload) return NULL;
    memcpy(frame, *cursor, sizeof *frame);
    *cursor += sizeof *frame;
    memcpy(upload, *cursor, sizeof upload);
    *cursor += sizeof upload;
    if (!grr_depth24_frame_valid(frame)) return NULL;
    const uint32_t x = upload[0], y = upload[1], w = upload[2], count = upload[3];
    if (!count) return vram;
    if (x >= 1024u || y >= 512u || !w || w > 1024u || count > w * 512u ||
        (size_t)(end - *cursor) < (size_t)count * sizeof *vram)
        return NULL;
    memcpy(scratch, vram, 1024u * 512u * sizeof *scratch);
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t px = (x + i % w) & 1023u, py = (y + i / w) & 511u;
        memcpy(scratch + py * 1024u + px, *cursor, sizeof *scratch);
        *cursor += sizeof *scratch;
    }
    return scratch;
}

#endif
