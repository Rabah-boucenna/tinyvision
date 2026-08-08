#ifndef TINYVISION_TENSOR_H
#define TINYVISION_TENSOR_H

#include <stddef.h>

/* NCHW tensor, N is always 1 in v1 (single-image inference). */
typedef struct {
    int c, h, w;
    float *data; /* size = c*h*w, owned by this struct */
} Tensor;

/* For 1D tensors (post-flatten / linear layers) we reuse Tensor with h=w=1
 * and c = length, so every op can stay in terms of Tensor. */

Tensor tensor_alloc(int c, int h, int w);
void tensor_free(Tensor *t);
static inline float *tensor_at(Tensor *t, int ch, int y, int x) {
    return &t->data[(ch * t->h + y) * t->w + x];
}

#endif
