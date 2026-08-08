#include "ops.h"
#include <math.h>

void op_softmax_inplace(Tensor *t) {
    size_t n = (size_t)t->c * t->h * t->w;

    float maxv = t->data[0];
    for (size_t i = 1; i < n; i++) {
        if (t->data[i] > maxv) maxv = t->data[i];
    }

    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) {
        t->data[i] = expf(t->data[i] - maxv);
        sum += t->data[i];
    }
    for (size_t i = 0; i < n; i++) {
        t->data[i] /= sum;
    }
}
