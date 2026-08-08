#include "ops.h"

void op_relu_inplace(Tensor *t) {
    size_t n = (size_t)t->c * t->h * t->w;
    for (size_t i = 0; i < n; i++) {
        if (t->data[i] < 0.0f) t->data[i] = 0.0f;
    }
}
