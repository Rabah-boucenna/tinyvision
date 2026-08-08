#include "ops.h"

/* Direct (non-im2col) naive convolution: 6 nested loops. This is the
 * baseline every future optimization (im2col+GEMM, tiling, SIMD, Winograd)
 * gets measured against. Zero-padding, square kernel/stride. */
Tensor op_conv2d(const Tensor *in, const float *weight, const float *bias,
                  int out_ch, int k, int stride, int pad) {
    int in_ch = in->c;
    int out_h = (in->h + 2 * pad - k) / stride + 1;
    int out_w = (in->w + 2 * pad - k) / stride + 1;

    Tensor out = tensor_alloc(out_ch, out_h, out_w);

    for (int oc = 0; oc < out_ch; oc++) {
        for (int oy = 0; oy < out_h; oy++) {
            for (int ox = 0; ox < out_w; ox++) {
                float acc = bias[oc];
                for (int ic = 0; ic < in_ch; ic++) {
                    for (int ky = 0; ky < k; ky++) {
                        int iy = oy * stride - pad + ky;
                        if (iy < 0 || iy >= in->h) continue;
                        for (int kx = 0; kx < k; kx++) {
                            int ix = ox * stride - pad + kx;
                            if (ix < 0 || ix >= in->w) continue;
                            float in_val = *tensor_at((Tensor *)in, ic, iy, ix);
                            /* weight[oc][ic][ky][kx] */
                            size_t widx = (((size_t)oc * in_ch + ic) * k + ky) * k + kx;
                            acc += in_val * weight[widx];
                        }
                    }
                }
                *tensor_at(&out, oc, oy, ox) = acc;
            }
        }
    }
    return out;
}
