#include "ops.h"
#include <float.h>

Tensor op_maxpool(const Tensor *in, int k, int stride) {
    int out_h = (in->h - k) / stride + 1;
    int out_w = (in->w - k) / stride + 1;
    Tensor out = tensor_alloc(in->c, out_h, out_w);

    for (int c = 0; c < in->c; c++) {
        for (int oy = 0; oy < out_h; oy++) {
            for (int ox = 0; ox < out_w; ox++) {
                float m = -FLT_MAX;
                for (int ky = 0; ky < k; ky++) {
                    int iy = oy * stride + ky;
                    for (int kx = 0; kx < k; kx++) {
                        int ix = ox * stride + kx;
                        float v = *tensor_at((Tensor *)in, c, iy, ix);
                        if (v > m) m = v;
                    }
                }
                *tensor_at(&out, c, oy, ox) = m;
            }
        }
    }
    return out;
}
