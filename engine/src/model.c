#include "model.h"
#include "ops.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void die(const char *msg) {
    fprintf(stderr, "model error: %s\n", msg);
    exit(1);
}

/* Reads the whole weights.bin into memory once; layers pull sequential
 * chunks out of it via next_floats(). Simple and fine at this scale --
 * revisit (mmap, streaming) if models get big. */
typedef struct {
    float *data;
    size_t total_floats;
    size_t offset;
} WeightReader;

static WeightReader weights_open(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open weights file");
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);

    WeightReader wr;
    wr.total_floats = (size_t)size / sizeof(float);
    wr.data = (float *)malloc((size_t)size);
    wr.offset = 0;
    if (fread(wr.data, 1, (size_t)size, f) != (size_t)size) die("short read on weights file");
    fclose(f);
    return wr;
}

static const float *next_floats(WeightReader *wr, size_t count) {
    if (wr->offset + count > wr->total_floats) die("weights file ran out of data (shape mismatch?)");
    const float *ptr = &wr->data[wr->offset];
    wr->offset += count;
    return ptr;
}

Tensor model_run(const char *arch_path, const char *weights_path, Tensor input) {
    FILE *f = fopen(arch_path, "r");
    if (!f) die("cannot open arch file");

    WeightReader wr = weights_open(weights_path);

    Tensor cur = input;
    int have_input = 0;
    char line[256];

    while (fgets(line, sizeof(line), f)) {
        /* strip trailing newline */
        line[strcspn(line, "\r\n")] = 0;
        if (line[0] == '\0') continue;

        if (strncmp(line, "INPUT", 5) == 0) {
            int c, h, w;
            sscanf(line, "INPUT %d %d %d", &c, &h, &w);
            if (cur.c != c || cur.h != h || cur.w != w) die("input tensor shape does not match INPUT line");
            have_input = 1;

        } else if (strncmp(line, "CONV2D", 6) == 0) {
            int in_ch, out_ch, k, stride, pad;
            sscanf(line, "CONV2D in=%d out=%d k=%d stride=%d pad=%d",
                   &in_ch, &out_ch, &k, &stride, &pad);
            if (cur.c != in_ch) die("CONV2D: input channel mismatch");
            const float *weight = next_floats(&wr, (size_t)out_ch * in_ch * k * k);
            const float *bias = next_floats(&wr, (size_t)out_ch);
            Tensor next = op_conv2d(&cur, weight, bias, out_ch, k, stride, pad);
            tensor_free(&cur);
            cur = next;

        } else if (strncmp(line, "RELU", 4) == 0) {
            op_relu_inplace(&cur);

        } else if (strncmp(line, "MAXPOOL", 7) == 0) {
            int k, stride;
            sscanf(line, "MAXPOOL k=%d stride=%d", &k, &stride);
            Tensor next = op_maxpool(&cur, k, stride);
            tensor_free(&cur);
            cur = next;

        } else if (strncmp(line, "FLATTEN", 7) == 0) {
            /* Tensor storage is already flat row-major (c,h,w) -- flatten is
             * just a reinterpretation of shape, matching PyTorch's flatten
             * order (C, then H, then W). */
            int n = cur.c * cur.h * cur.w;
            cur.c = n;
            cur.h = 1;
            cur.w = 1;

        } else if (strncmp(line, "LINEAR", 6) == 0) {
            int in_f, out_f;
            sscanf(line, "LINEAR in=%d out=%d", &in_f, &out_f);
            if (cur.c != in_f) die("LINEAR: input feature count mismatch");
            const float *weight = next_floats(&wr, (size_t)out_f * in_f);
            const float *bias = next_floats(&wr, (size_t)out_f);
            Tensor next = op_linear(&cur, weight, bias, out_f);
            tensor_free(&cur);
            cur = next;

        } else if (strncmp(line, "SOFTMAX", 7) == 0) {
            op_softmax_inplace(&cur);

        } else {
            fprintf(stderr, "unknown arch line: %s\n", line);
            die("unrecognized op");
        }
    }

    if (!have_input) die("arch file had no INPUT line");
    fclose(f);
    free(wr.data);
    return cur;
}
