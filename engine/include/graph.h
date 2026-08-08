#ifndef TINYVISION_GRAPH_H
#define TINYVISION_GRAPH_H

#include <stddef.h>
#include <stdint.h>

/* Mirrors python/tinyvision/ir.py and python/tinyvision/serialize.py.
 * Op/algo/act codes are part of the on-disk .tvm format: append-only,
 * never renumber. */

typedef enum {
    TV_OP_CONV2D = 1,
    TV_OP_DEPTHWISE = 2,
    TV_OP_LINEAR = 3,
    TV_OP_RELU = 4,
    TV_OP_RELU6 = 5,
    TV_OP_MAXPOOL = 6,
    TV_OP_AVGPOOL = 7,
    TV_OP_GLOBALAVGPOOL = 8,
    TV_OP_BATCHNORM = 9,
    TV_OP_ADD = 10,
    TV_OP_SOFTMAX = 11,
    TV_OP_FLATTEN = 12,
    TV_OP_LEAKYRELU = 13,
    TV_OP_SIGMOID = 14,
    TV_OP_CONCAT = 15,
    TV_OP_PAD = 16
} tv_op_t;

typedef enum {
    TV_ACT_NONE = 0,
    TV_ACT_RELU = 1,
    TV_ACT_RELU6 = 2,
    TV_ACT_LEAKYRELU = 3,
    TV_ACT_SIGMOID = 4
} tv_act_t;

typedef enum {
    TV_ALGO_AUTO = 0,
    TV_ALGO_NAIVE = 1,
    TV_ALGO_IM2COL_GEMM = 2,
    TV_ALGO_DIRECT_1X1 = 3,
    TV_ALGO_DEPTHWISE = 4
} tv_algo_t;

typedef enum {
    TV_KIND_ACTIVATION = 0,
    TV_KIND_CONSTANT = 1
} tv_kind_t;

#define TV_MAGIC 0x314D5654u /* 'TVM1' little-endian, see serialize.py MAGIC */
#define TV_VERSION 1u
#define TV_N_ATTR_I 12
#define TV_N_ATTR_F 4
#define TV_MAX_INPUTS 4
#define TV_NAME_LEN 32

/* attr_i indices -- matches ir.Node's property accessors exactly. */
enum {
    TV_ATTR_IN_CH = 0,
    TV_ATTR_OUT_CH = 1,
    TV_ATTR_KH = 2,
    TV_ATTR_KW = 3,
    TV_ATTR_STRIDE_H = 4,
    TV_ATTR_STRIDE_W = 5,
    TV_ATTR_PAD_H = 6,
    TV_ATTR_PAD_W = 7,
    TV_ATTR_GROUPS = 8,
    TV_ATTR_ACT = 9,
    TV_ATTR_ALGO = 10,
    TV_ATTR_HAS_BIAS = 11
};

/* Packed to exactly match struct.calcsize() in serialize.py -- no compiler
 * padding, no pragma needed elsewhere in the codebase to reason about it. */
#pragma pack(push, 1)

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_tensors;
    uint32_t n_nodes;
    uint32_t input_id;
    uint32_t output_id;
    uint64_t arena_bytes;
    uint64_t scratch_bytes;
    uint64_t weight_offset;
    uint64_t weight_bytes;
    uint32_t reserved0;
    uint32_t reserved1;
} tv_header_t;

typedef struct {
    uint32_t id;
    uint32_t kind;
    int32_t shape[4]; /* n, c, h, w */
    uint64_t offset;  /* arena byte offset (activation) or blob offset (constant) */
    uint64_t nbytes;
    uint32_t reserved0;
    uint32_t reserved1;
} tv_tensor_t;

typedef struct {
    uint32_t op;
    uint32_t n_inputs;
    int32_t inputs[TV_MAX_INPUTS];
    int32_t output;
    int32_t attr_i[TV_N_ATTR_I];
    float attr_f[TV_N_ATTR_F];
    char name[TV_NAME_LEN];
    uint32_t reserved0;
} tv_node_t;

#pragma pack(pop)

_Static_assert(sizeof(tv_header_t) == 64, "tv_header_t must match serialize.py HEADER_SIZE");
_Static_assert(sizeof(tv_tensor_t) == 48, "tv_tensor_t must match serialize.py TENSOR_SIZE");
_Static_assert(sizeof(tv_node_t) == 128, "tv_node_t must match serialize.py NODE_SIZE");

/* A loaded model: fixed tables (read straight from the file) plus the
 * buffers the runtime owns: the weight blob, the activation arena (one
 * malloc for the whole model, per memplan.py), and the im2col scratch
 * buffer (one malloc, reused by every im2col+gemm node). */
typedef struct {
    tv_header_t header;
    tv_tensor_t *tensors; /* header.n_tensors entries, tensors[i].id == i */
    tv_node_t *nodes;     /* header.n_nodes entries, execution order */
    uint8_t *weights;     /* header.weight_bytes */
    uint8_t *arena;       /* header.arena_bytes */
    uint8_t *scratch;     /* header.scratch_bytes */
} tv_model_t;

tv_model_t *tv_load(const char *path);
void tv_free(tv_model_t *m);

size_t tv_input_nbytes(tv_model_t *m);
size_t tv_output_nbytes(tv_model_t *m);

/* Runs the whole graph on `input` (must hold exactly tv_input_nbytes(m)
 * bytes) and writes the output tensor's bytes to `out` (caller-owned,
 * must be at least tv_output_nbytes(m) bytes). */
void tv_run(tv_model_t *m, const float *input, float *out);

#endif
