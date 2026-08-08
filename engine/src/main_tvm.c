#include "graph.h"
#include <stdio.h>
#include <stdlib.h>

static float *load_raw(const char *path, size_t nbytes) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open input file %s\n", path);
        exit(1);
    }
    float *buf = (float *)malloc(nbytes);
    if (fread(buf, 1, nbytes, f) != nbytes) {
        fprintf(stderr, "short read on input file %s\n", path);
        exit(1);
    }
    fclose(f);
    return buf;
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s <model.tvm> <input.bin> <output.bin>\n", argv[0]);
        return 1;
    }

    tv_model_t *m = tv_load(argv[1]);
    float *input = load_raw(argv[2], tv_input_nbytes(m));
    float *output = (float *)malloc(tv_output_nbytes(m));

    tv_run(m, input, output);

    FILE *out = fopen(argv[3], "wb");
    if (!out) {
        fprintf(stderr, "cannot open output file %s\n", argv[3]);
        return 1;
    }
    fwrite(output, 1, tv_output_nbytes(m), out);
    fclose(out);

    printf("inference done, output has %lu bytes\n", (unsigned long)tv_output_nbytes(m));

    free(input);
    free(output);
    tv_free(m);
    return 0;
}
