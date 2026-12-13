#include "fjpeg.h"

// Keep the encoder's parameter layout and enums on the C side of the ABI.
size_t sculta_jpeg_capacity(int width, int height) {
    return fjpeg_max_output_size(width, height, FJPEG_SUBSAMP_420);
}

int sculta_jpeg_encode(fjpeg_ctx_t *ctx, const uint8_t *rgb, int width, int height,
                       uint8_t *out, size_t capacity, size_t *length) {
    fjpeg_params_t params;
    fjpeg_default_params(&params);
    params.quality = 85;
    params.subsamp = FJPEG_SUBSAMP_420;
    return fjpeg_encode(ctx, rgb, width, height, 0, &params, out, capacity, length);
}
