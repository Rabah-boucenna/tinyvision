/* The milestone-2 graph runtime: loads a .tvm file (python/tinyvision/
 * serialize.py) and executes it.
 *
 * Every kernel here is naive/unoptimized on purpose, same rule as
 * engine/src/ops_*.c in milestone 1 -- correctness first, SIMD/blocking is
 * future work. The only thing that IS "optimized" here is what the Python
 * compiler already decided at compile time: which of the four convolution
 * algorithms to use per node (baked into node->attr_i[TV_ATTR_ALGO], see
 * python/tinyvision/passes.py select_algorithms), and which activation to
 * fuse into which producer (node->attr_i[TV_ATTR_ACT]). The runtime just
 * dispatches on those -- no per-inference decision-making, no branching
 * that Python didn't already resolve.
 *
 * Memory: one malloc for the whole activation arena (memplan.py already
 * assigned every activation tensor a non-overlapping offset into it), one
 * malloc for the im2col scratch buffer (sized for the worst layer, reused
 * by every im2col+gemm node), one malloc for the weight blob. No
 * allocation happens once tv_run() starts.
 */
#include "graph.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void die(const char *msg) {
    fprintf(stderr, "graph_runtime error: %s\n", msg);
    exit(1);
}

/* ------------------------------------------------------------------ */
/* loading                                                             */
/* ------------------------------------------------------------------ */

tv_model_t *tv_load(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open .tvm file");

    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fsize < (long)sizeof(tv_header_t)) die(".tvm file too small to hold a header");

    uint8_t *raw = (uint8_t *)malloc((size_t)fsize);
    if (!raw) die("out of memory reading .tvm file");
    if (fread(raw, 1, (size_t)fsize, f) != (size_t)fsize) die("short read on .tvm file");
    fclose(f);

    tv_model_t *m = (tv_model_t *)calloc(1, sizeof(tv_model_t));
    memcpy(&m->header, raw, sizeof(tv_header_t));

    if (m->header.magic != TV_MAGIC) die("not a TinyVision .tvm file (bad magic)");
    if (m->header.version != TV_VERSION) die(".tvm file version mismatch");

    size_t off = sizeof(tv_header_t);

    size_t tensors_bytes = sizeof(tv_tensor_t) * (size_t)m->header.n_tensors;
    m->tensors = (tv_tensor_t *)malloc(tensors_bytes);
    memcpy(m->tensors, raw + off, tensors_bytes);
    off += tensors_bytes;

    size_t nodes_bytes = sizeof(tv_node_t) * (size_t)m->header.n_nodes;
    m->nodes = (tv_node_t *)malloc(nodes_bytes);
    memcpy(m->nodes, raw + off, nodes_bytes);
    off += nodes_bytes;

    if (m->header.weight_offset + m->header.weight_bytes > (uint64_t)fsize)
        die(".tvm file truncated before end of weight blob");

    m->weights = (uint8_t *)malloc(m->header.weight_bytes ? m->header.weight_bytes : 1);
    memcpy(m->weights, raw + m->header.weight_offset, m->header.weight_bytes);

    m->arena = (uint8_t *)calloc(1, m->header.arena_bytes ? m->header.arena_bytes : 1);
    m->scratch = m->header.scratch_bytes ? (uint8_t *)malloc(m->header.scratch_bytes) : NULL;

    free(raw);
    return m;
}

void tv_free(tv_model_t *m) {
    if (!m) return;
    free(m->tensors);
    free(m->nodes);
    free(m->weights);
    free(m->arena);
    free(m->scratch);
    free(m);
}

size_t tv_input_nbytes(tv_model_t *m) { return (size_t)m->tensors[m->header.input_id].nbytes; }
size_t tv_output_nbytes(tv_model_t *m) { return (size_t)m->tensors[m->header.output_id].nbytes; }

/* ------------------------------------------------------------------ */
/* tensor access                                                       */
/* ------------------------------------------------------------------ */

/* Tensor ids are dense 0..n-1 and serialize.py guarantees tensors[i].id==i,
 * so indexing the table directly is safe -- no lookup structure needed. */
static tv_tensor_t *tv_tensor(tv_model_t *m, int32_t tid) { return &m->tensors[tid]; }

static float *tv_data(tv_model_t *m, const tv_tensor_t *t) {
    if (t->kind == TV_KIND_CONSTANT) return (float *)(m->weights + t->offset);
    return (float *)(m->arena + t->offset);
}

static inline float apply_act(float v, int act, float param) {
    switch (act) {
        case TV_ACT_RELU:
            return v < 0.0f ? 0.0f : v;
        case TV_ACT_RELU6: {
            float c = v < 0.0f ? 0.0f : v;
            return c > 6.0f ? 6.0f : c;
        }
        case TV_ACT_LEAKYRELU:
            return v >= 0.0f ? v : v * param;
        case TV_ACT_SIGMOID:
            return 1.0f / (1.0f + expf(-v));
        case TV_ACT_NONE:
        default:
            return v;
    }
}

/* ------------------------------------------------------------------ */
/* convolution kernels -- one per algorithm, dispatched below           */
/* ------------------------------------------------------------------ */

/* The general case: supports arbitrary groups. Used both for TV_ALGO_NAIVE
 * (the "before optimization" baseline -- see passes.py OptConfig.none())
 * and as the correctness oracle every other kernel is checked against. */
static void conv_naive_grouped(const float *in, int in_c, int in_h, int in_w, const float *w,
                                const float *b, float *out, int out_c, int out_h, int out_w,
                                int kh, int kw, int sh, int sw, int ph, int pw, int groups, int act,
                                float act_param) {
    int in_c_g = in_c / groups;
    int out_c_g = out_c / groups;
    for (int oc = 0; oc < out_c; oc++) {
        int g = oc / out_c_g;
        int ic0 = g * in_c_g;
        for (int oy = 0; oy < out_h; oy++) {
            for (int ox = 0; ox < out_w; ox++) {
                float acc = b[oc];
                for (int icl = 0; icl < in_c_g; icl++) {
                    int ic = ic0 + icl;
                    for (int ky = 0; ky < kh; ky++) {
                        int iy = oy * sh - ph + ky;
                        if (iy < 0 || iy >= in_h) continue;
                        for (int kx = 0; kx < kw; kx++) {
                            int ix = ox * sw - pw + kx;
                            if (ix < 0 || ix >= in_w) continue;
                            float iv = in[(ic * in_h + iy) * in_w + ix];
                            size_t widx = (((size_t)oc * in_c_g + icl) * kh + ky) * kw + kx;
                            acc += iv * w[widx];
                        }
                    }
                }
                out[(oc * out_h + oy) * out_w + ox] = apply_act(acc, act, act_param);
            }
        }
    }
}

/* groups == in_c == out_c: each output channel reads exactly one input
 * channel, no cross-channel summation. Weight shape (C,1,kh,kw). */
static void conv_depthwise(const float *in, int channels, int in_h, int in_w, const float *w,
                            const float *b, float *out, int out_h, int out_w, int kh, int kw,
                            int sh, int sw, int ph, int pw, int act, float act_param) {
    for (int c = 0; c < channels; c++) {
        for (int oy = 0; oy < out_h; oy++) {
            for (int ox = 0; ox < out_w; ox++) {
                float acc = b[c];
                for (int ky = 0; ky < kh; ky++) {
                    int iy = oy * sh - ph + ky;
                    if (iy < 0 || iy >= in_h) continue;
                    for (int kx = 0; kx < kw; kx++) {
                        int ix = ox * sw - pw + kx;
                        if (ix < 0 || ix >= in_w) continue;
                        float iv = in[(c * in_h + iy) * in_w + ix];
                        size_t widx = ((size_t)c * kh + ky) * kw + kx;
                        acc += iv * w[widx];
                    }
                }
                out[(c * out_h + oy) * out_w + ox] = apply_act(acc, act, act_param);
            }
        }
    }
}

/* kh=kw=1, stride=1, pad=0, groups=1: a 1x1 conv is a per-pixel matmul over
 * channels, with no spatial neighbourhood at all -- im2col here would just
 * be a copy of the input for zero benefit. */
static void conv_direct_1x1(const float *in, int in_c, int in_h, int in_w, const float *w,
                             const float *b, float *out, int out_c, int act, float act_param) {
    int hw = in_h * in_w;
    for (int oc = 0; oc < out_c; oc++) {
        const float *wrow = &w[(size_t)oc * in_c];
        float *orow = &out[(size_t)oc * hw];
        for (int p = 0; p < hw; p++) {
            float acc = b[oc];
            for (int ic = 0; ic < in_c; ic++) acc += in[(size_t)ic * hw + p] * wrow[ic];
            orow[p] = apply_act(acc, act, act_param);
        }
    }
}

/* General groups==1 case: pay one copy to turn the convolution into a
 * dense matmul (weight [out_c, in_c*kh*kw] times patches [in_c*kh*kw,
 * oh*ow]), using the model's shared scratch buffer for the patch matrix.
 * The matmul itself is a plain triple loop -- blocking/SIMD is future
 * work, same as milestone 1's ops_conv2d.c. */
static void conv_im2col_gemm(tv_model_t *m, const float *in, int in_c, int in_h, int in_w,
                              const float *w, const float *b, float *out, int out_c, int out_h,
                              int out_w, int kh, int kw, int sh, int sw, int ph, int pw, int act,
                              float act_param) {
    int rows = in_c * kh * kw;
    int cols_n = out_h * out_w;
    float *cols = (float *)m->scratch;

    int idx = 0;
    for (int ic = 0; ic < in_c; ic++) {
        for (int ky = 0; ky < kh; ky++) {
            for (int kx = 0; kx < kw; kx++) {
                float *row = &cols[(size_t)idx * cols_n];
                for (int oy = 0; oy < out_h; oy++) {
                    int iy = oy * sh - ph + ky;
                    for (int ox = 0; ox < out_w; ox++) {
                        int ix = ox * sw - pw + kx;
                        row[oy * out_w + ox] =
                            (iy >= 0 && iy < in_h && ix >= 0 && ix < in_w)
                                ? in[(ic * in_h + iy) * in_w + ix]
                                : 0.0f;
                    }
                }
                idx++;
            }
        }
    }

    for (int oc = 0; oc < out_c; oc++) {
        const float *wrow = &w[(size_t)oc * rows];
        float *orow = &out[(size_t)oc * cols_n];
        for (int p = 0; p < cols_n; p++) orow[p] = b[oc];
        for (int r = 0; r < rows; r++) {
            float wv = wrow[r];
            const float *crow = &cols[(size_t)r * cols_n];
            for (int p = 0; p < cols_n; p++) orow[p] += wv * crow[p];
        }
        for (int p = 0; p < cols_n; p++) orow[p] = apply_act(orow[p], act, act_param);
    }
}

static void run_conv(tv_model_t *m, const tv_node_t *n) {
    const tv_tensor_t *xt = tv_tensor(m, n->inputs[0]);
    const tv_tensor_t *wt = tv_tensor(m, n->inputs[1]);
    const tv_tensor_t *bt = tv_tensor(m, n->inputs[2]);
    const tv_tensor_t *ot = tv_tensor(m, n->output);

    const float *x = tv_data(m, xt);
    const float *w = tv_data(m, wt);
    const float *b = tv_data(m, bt);
    float *out = tv_data(m, ot);

    int in_c = xt->shape[1], in_h = xt->shape[2], in_w = xt->shape[3];
    int out_c = ot->shape[1], out_h = ot->shape[2], out_w = ot->shape[3];
    int kh = n->attr_i[TV_ATTR_KH], kw = n->attr_i[TV_ATTR_KW];
    int sh = n->attr_i[TV_ATTR_STRIDE_H], sw = n->attr_i[TV_ATTR_STRIDE_W];
    int ph = n->attr_i[TV_ATTR_PAD_H], pw = n->attr_i[TV_ATTR_PAD_W];
    int groups = n->attr_i[TV_ATTR_GROUPS] > 0 ? n->attr_i[TV_ATTR_GROUPS] : 1;
    int act = n->attr_i[TV_ATTR_ACT];
    float act_param = n->attr_f[0];

    switch (n->attr_i[TV_ATTR_ALGO]) {
        case TV_ALGO_DEPTHWISE:
            conv_depthwise(x, in_c, in_h, in_w, w, b, out, out_h, out_w, kh, kw, sh, sw, ph, pw,
                            act, act_param);
            break;
        case TV_ALGO_DIRECT_1X1:
            conv_direct_1x1(x, in_c, in_h, in_w, w, b, out, out_c, act, act_param);
            break;
        case TV_ALGO_IM2COL_GEMM:
            conv_im2col_gemm(m, x, in_c, in_h, in_w, w, b, out, out_c, out_h, out_w, kh, kw, sh,
                              sw, ph, pw, act, act_param);
            break;
        case TV_ALGO_NAIVE:
        default:
            conv_naive_grouped(x, in_c, in_h, in_w, w, b, out, out_c, out_h, out_w, kh, kw, sh, sw,
                                ph, pw, groups, act, act_param);
            break;
    }
}

/* ------------------------------------------------------------------ */
/* everything else                                                     */
/* ------------------------------------------------------------------ */

static void run_linear(tv_model_t *m, const tv_node_t *n) {
    const tv_tensor_t *xt = tv_tensor(m, n->inputs[0]);
    const tv_tensor_t *wt = tv_tensor(m, n->inputs[1]);
    const tv_tensor_t *bt = tv_tensor(m, n->inputs[2]);
    const tv_tensor_t *ot = tv_tensor(m, n->output);

    const float *x = tv_data(m, xt);
    const float *w = tv_data(m, wt);
    const float *b = tv_data(m, bt);
    float *out = tv_data(m, ot);

    int in_f = n->attr_i[TV_ATTR_IN_CH];
    int out_f = n->attr_i[TV_ATTR_OUT_CH];
    int act = n->attr_i[TV_ATTR_ACT];
    float act_param = n->attr_f[0];

    for (int o = 0; o < out_f; o++) {
        const float *wrow = &w[(size_t)o * in_f];
        float acc = b[o];
        for (int i = 0; i < in_f; i++) acc += x[i] * wrow[i];
        out[o] = apply_act(acc, act, act_param);
    }
}

static size_t numel(const tv_tensor_t *t) { return (size_t)t->shape[1] * t->shape[2] * t->shape[3]; }

static void run_elementwise_act(tv_model_t *m, const tv_node_t *n, int act) {
    const tv_tensor_t *xt = tv_tensor(m, n->inputs[0]);
    const tv_tensor_t *ot = tv_tensor(m, n->output);
    const float *x = tv_data(m, xt);
    float *out = tv_data(m, ot);
    float param = n->attr_f[0];
    size_t cnt = numel(ot);
    for (size_t i = 0; i < cnt; i++) out[i] = apply_act(x[i], act, param);
}

static void run_maxpool(tv_model_t *m, const tv_node_t *n) {
    const tv_tensor_t *xt = tv_tensor(m, n->inputs[0]);
    const tv_tensor_t *ot = tv_tensor(m, n->output);
    const float *x = tv_data(m, xt);
    float *out = tv_data(m, ot);

    int c = xt->shape[1], in_h = xt->shape[2], in_w = xt->shape[3];
    int out_h = ot->shape[2], out_w = ot->shape[3];
    int kh = n->attr_i[TV_ATTR_KH], kw = n->attr_i[TV_ATTR_KW];
    int sh = n->attr_i[TV_ATTR_STRIDE_H], sw = n->attr_i[TV_ATTR_STRIDE_W];
    int ph = n->attr_i[TV_ATTR_PAD_H], pw = n->attr_i[TV_ATTR_PAD_W];

    for (int ch = 0; ch < c; ch++) {
        for (int oy = 0; oy < out_h; oy++) {
            for (int ox = 0; ox < out_w; ox++) {
                float mx = -FLT_MAX;
                for (int ky = 0; ky < kh; ky++) {
                    int iy = oy * sh - ph + ky;
                    if (iy < 0 || iy >= in_h) continue;
                    for (int kx = 0; kx < kw; kx++) {
                        int ix = ox * sw - pw + kx;
                        if (ix < 0 || ix >= in_w) continue;
                        float v = x[(ch * in_h + iy) * in_w + ix];
                        if (v > mx) mx = v;
                    }
                }
                out[(ch * out_h + oy) * out_w + ox] = mx;
            }
        }
    }
}

/* count_include_pad=True (PyTorch's default): out-of-range cells count as
 * zero in the sum but still count toward the kh*kw divisor. */
static void run_avgpool(tv_model_t *m, const tv_node_t *n) {
    const tv_tensor_t *xt = tv_tensor(m, n->inputs[0]);
    const tv_tensor_t *ot = tv_tensor(m, n->output);
    const float *x = tv_data(m, xt);
    float *out = tv_data(m, ot);

    int c = xt->shape[1], in_h = xt->shape[2], in_w = xt->shape[3];
    int out_h = ot->shape[2], out_w = ot->shape[3];
    int kh = n->attr_i[TV_ATTR_KH], kw = n->attr_i[TV_ATTR_KW];
    int sh = n->attr_i[TV_ATTR_STRIDE_H], sw = n->attr_i[TV_ATTR_STRIDE_W];
    int ph = n->attr_i[TV_ATTR_PAD_H], pw = n->attr_i[TV_ATTR_PAD_W];

    for (int ch = 0; ch < c; ch++) {
        for (int oy = 0; oy < out_h; oy++) {
            for (int ox = 0; ox < out_w; ox++) {
                float sum = 0.0f;
                for (int ky = 0; ky < kh; ky++) {
                    int iy = oy * sh - ph + ky;
                    for (int kx = 0; kx < kw; kx++) {
                        int ix = ox * sw - pw + kx;
                        if (iy >= 0 && iy < in_h && ix >= 0 && ix < in_w)
                            sum += x[(ch * in_h + iy) * in_w + ix];
                    }
                }
                out[(ch * out_h + oy) * out_w + ox] = sum / (float)(kh * kw);
            }
        }
    }
}

static void run_globalavgpool(tv_model_t *m, const tv_node_t *n) {
    const tv_tensor_t *xt = tv_tensor(m, n->inputs[0]);
    const tv_tensor_t *ot = tv_tensor(m, n->output);
    const float *x = tv_data(m, xt);
    float *out = tv_data(m, ot);

    int c = xt->shape[1], h = xt->shape[2], w = xt->shape[3];
    int hw = h * w;
    for (int ch = 0; ch < c; ch++) {
        float sum = 0.0f;
        const float *plane = &x[(size_t)ch * hw];
        for (int p = 0; p < hw; p++) sum += plane[p];
        out[ch] = sum / (float)hw;
    }
}

/* y = x * scale + shift, per channel. Only reached if fold_batchnorm didn't
 * fold this BN into its producing conv (e.g. no conv precedes it, or an
 * activation already sits between them) -- the runtime still has to be
 * able to run it standalone. */
static void run_batchnorm(tv_model_t *m, const tv_node_t *n) {
    const tv_tensor_t *xt = tv_tensor(m, n->inputs[0]);
    const tv_tensor_t *st = tv_tensor(m, n->inputs[1]);
    const tv_tensor_t *sht = tv_tensor(m, n->inputs[2]);
    const tv_tensor_t *ot = tv_tensor(m, n->output);
    const float *x = tv_data(m, xt);
    const float *scale = tv_data(m, st);
    const float *shift = tv_data(m, sht);
    float *out = tv_data(m, ot);

    int c = xt->shape[1], h = xt->shape[2], w = xt->shape[3];
    int hw = h * w;
    for (int ch = 0; ch < c; ch++) {
        float s = scale[ch], b = shift[ch];
        const float *ip = &x[(size_t)ch * hw];
        float *op = &out[(size_t)ch * hw];
        for (int p = 0; p < hw; p++) op[p] = ip[p] * s + b;
    }
}

static void run_add(tv_model_t *m, const tv_node_t *n) {
    const tv_tensor_t *at = tv_tensor(m, n->inputs[0]);
    const tv_tensor_t *bt = tv_tensor(m, n->inputs[1]);
    const tv_tensor_t *ot = tv_tensor(m, n->output);
    const float *a = tv_data(m, at);
    const float *b = tv_data(m, bt);
    float *out = tv_data(m, ot);

    int act = n->attr_i[TV_ATTR_ACT];
    float act_param = n->attr_f[0];
    size_t cnt = numel(ot);
    for (size_t i = 0; i < cnt; i++) out[i] = apply_act(a[i] + b[i], act, act_param);
}

/* Max-subtracted, over the whole (c,h,w) tensor -- matches
 * ops_softmax.c / reference.py's softmax exactly. */
static void run_softmax(tv_model_t *m, const tv_node_t *n) {
    const tv_tensor_t *xt = tv_tensor(m, n->inputs[0]);
    const tv_tensor_t *ot = tv_tensor(m, n->output);
    const float *x = tv_data(m, xt);
    float *out = tv_data(m, ot);
    size_t cnt = numel(ot);

    float maxv = x[0];
    for (size_t i = 1; i < cnt; i++)
        if (x[i] > maxv) maxv = x[i];

    float sum = 0.0f;
    for (size_t i = 0; i < cnt; i++) {
        out[i] = expf(x[i] - maxv);
        sum += out[i];
    }
    for (size_t i = 0; i < cnt; i++) out[i] /= sum;
}

/* Tensor storage is already contiguous NCHW; flatten only changes shape
 * metadata, not byte order. Input and output are still distinct arena
 * slots (memplan.py gives every tensor its own offset), so this is a copy
 * rather than a true no-op -- but a cheap one. In the default optimization
 * config passes.remove_flatten already eliminates these nodes entirely;
 * this only fires when that pass is disabled (see OptConfig.none()). */
static void run_flatten(tv_model_t *m, const tv_node_t *n) {
    const tv_tensor_t *xt = tv_tensor(m, n->inputs[0]);
    const tv_tensor_t *ot = tv_tensor(m, n->output);
    memcpy(tv_data(m, ot), tv_data(m, xt), (size_t)ot->nbytes);
}

static void run_pad(tv_model_t *m, const tv_node_t *n) {
    const tv_tensor_t *xt = tv_tensor(m, n->inputs[0]);
    const tv_tensor_t *ot = tv_tensor(m, n->output);
    const float *x = tv_data(m, xt);
    float *out = tv_data(m, ot);

    int c = xt->shape[1], in_h = xt->shape[2], in_w = xt->shape[3];
    int out_h = ot->shape[2], out_w = ot->shape[3];
    int ph = n->attr_i[TV_ATTR_PAD_H], pw = n->attr_i[TV_ATTR_PAD_W];

    memset(out, 0, (size_t)ot->nbytes);
    for (int ch = 0; ch < c; ch++) {
        for (int y = 0; y < in_h; y++) {
            for (int xx = 0; xx < in_w; xx++) {
                out[(ch * out_h + (y + ph)) * out_w + (xx + pw)] = x[(ch * in_h + y) * in_w + xx];
            }
        }
    }
}

static void run_concat(tv_model_t *m, const tv_node_t *n) {
    const tv_tensor_t *ot = tv_tensor(m, n->output);
    float *out = tv_data(m, ot);
    int h = ot->shape[2], w = ot->shape[3];

    int c_off = 0;
    for (uint32_t i = 0; i < n->n_inputs; i++) {
        const tv_tensor_t *it = tv_tensor(m, n->inputs[i]);
        int c = it->shape[1];
        const float *src = tv_data(m, it);
        float *dst = out + (size_t)c_off * h * w;
        memcpy(dst, src, (size_t)c * h * w * sizeof(float));
        c_off += c;
    }
}

/* ------------------------------------------------------------------ */
/* driver                                                               */
/* ------------------------------------------------------------------ */

void tv_run(tv_model_t *m, const float *input, float *out) {
    tv_tensor_t *in_t = tv_tensor(m, (int32_t)m->header.input_id);
    memcpy(m->arena + in_t->offset, input, (size_t)in_t->nbytes);

    for (uint32_t i = 0; i < m->header.n_nodes; i++) {
        const tv_node_t *n = &m->nodes[i];
        switch (n->op) {
            case TV_OP_CONV2D:
            case TV_OP_DEPTHWISE:
                run_conv(m, n);
                break;
            case TV_OP_LINEAR:
                run_linear(m, n);
                break;
            case TV_OP_RELU:
                run_elementwise_act(m, n, TV_ACT_RELU);
                break;
            case TV_OP_RELU6:
                run_elementwise_act(m, n, TV_ACT_RELU6);
                break;
            case TV_OP_LEAKYRELU:
                run_elementwise_act(m, n, TV_ACT_LEAKYRELU);
                break;
            case TV_OP_SIGMOID:
                run_elementwise_act(m, n, TV_ACT_SIGMOID);
                break;
            case TV_OP_MAXPOOL:
                run_maxpool(m, n);
                break;
            case TV_OP_AVGPOOL:
                run_avgpool(m, n);
                break;
            case TV_OP_GLOBALAVGPOOL:
                run_globalavgpool(m, n);
                break;
            case TV_OP_BATCHNORM:
                run_batchnorm(m, n);
                break;
            case TV_OP_ADD:
                run_add(m, n);
                break;
            case TV_OP_SOFTMAX:
                run_softmax(m, n);
                break;
            case TV_OP_FLATTEN:
                run_flatten(m, n);
                break;
            case TV_OP_CONCAT:
                run_concat(m, n);
                break;
            case TV_OP_PAD:
                run_pad(m, n);
                break;
            default:
                fprintf(stderr, "graph_runtime: unsupported op %u at node %u (%s)\n", n->op, i,
                        n->name);
                exit(1);
        }
    }

    tv_tensor_t *out_t = tv_tensor(m, (int32_t)m->header.output_id);
    memcpy(out, m->arena + out_t->offset, (size_t)out_t->nbytes);
}
