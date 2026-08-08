#ifndef TINYVISION_MODEL_H
#define TINYVISION_MODEL_H

#include "tensor.h"

/* Reads model.arch + weights.bin, runs the forward pass on `input`,
 * and returns the final output tensor. Exits with an error message on
 * any parse/shape problem -- v1 has no real error handling, just enough
 * to make bugs loud instead of silent. */
Tensor model_run(const char *arch_path, const char *weights_path, Tensor input);

#endif
