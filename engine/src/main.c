#include "model.h"
#include <stdio.h>
#include <stdlib.h>

/* Loads a raw float32 blob (no header) into a flat Tensor of shape c,h,w. */
static Tensor load_input(const char *path, int c, int h, int w) {
    Tensor t = tensor_alloc(c, h, w);
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open input file %s\n", path);
        exit(1);
    }
    size_t n = (size_t)c * h * w;
    if (fread(t.data, sizeof(float), n, f) != n) {
        fprintf(stderr, "short read on input file\n");
        exit(1);
    }
    fclose(f);
    return t;
}

static void write_output(const char *path, Tensor *t) {
    FILE *f = fopen(path, "wb");
    size_t n = (size_t)t->c * t->h * t->w;
    fwrite(t->data, sizeof(float), n, f);
    fclose(f);
}

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s <model.arch> <weights.bin> <input.bin> <output.bin>\n", argv[0]);
        return 1;
    }
    /* v1 is MNIST-shaped (1x28x28) and hardcoded here; once we need more
     * than one input shape, INPUT should drive allocation before we read
     * the file instead of the other way around. */
    Tensor input = load_input(argv[3], 1, 28, 28);

    Tensor output = model_run(argv[1], argv[2], input);

    write_output(argv[4], &output);

    printf("inference done, output has %d values\n", output.c * output.h * output.w);
    tensor_free(&output);
    return 0;
}
