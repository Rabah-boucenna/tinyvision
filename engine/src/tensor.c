#include "tensor.h"
#include <stdlib.h>

Tensor tensor_alloc(int c, int h, int w) {
    Tensor t;
    t.c = c;
    t.h = h;
    t.w = w;
    t.data = (float *)calloc((size_t)c * h * w, sizeof(float));
    return t;
}

void tensor_free(Tensor *t) {
    free(t->data);
    t->data = NULL;
}
