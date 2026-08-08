#include "ops.h"

Tensor op_linear(const Tensor *in, const float *weight, const float *bias,
                  int out_features) {
    int in_features = in->c; /* in is flattened: c=features, h=w=1 */
    Tensor out = tensor_alloc(out_features, 1, 1);

    for (int o = 0; o < out_features; o++) {
        float acc = bias[o];
        const float *wrow = &weight[(size_t)o * in_features];
        for (int i = 0; i < in_features; i++) {
            acc += in->data[i] * wrow[i];
        }
        out.data[o] = acc;
    }
    return out;
}
