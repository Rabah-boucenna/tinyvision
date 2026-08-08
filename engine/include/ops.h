#ifndef TINYVISION_OPS_H
#define TINYVISION_OPS_H

#include "tensor.h"

/* All ops are naive / unoptimized on purpose in v1 -- correctness first.
 * weight layout for conv2d: [out_ch, in_ch, k, k], row-major.
 * weight layout for linear: [out_features, in_features], row-major. */

Tensor op_conv2d(const Tensor *in, const float *weight, const float *bias,
                  int out_ch, int k, int stride, int pad);

void op_relu_inplace(Tensor *t);

Tensor op_maxpool(const Tensor *in, int k, int stride);

/* in must already be logically flat (c = features, h = w = 1) */
Tensor op_linear(const Tensor *in, const float *weight, const float *bias,
                  int out_features);

void op_softmax_inplace(Tensor *t);

#endif
