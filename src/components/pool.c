#include <float.h>
#include <stdlib.h>

#include "components/pool.h"

extern const component_ops pool_component_ops;

static size_t input_to_index(const pool *p, size_t c, size_t y, size_t x) {
    return (c * p->channel_height + y) * p->channel_width + x;
}

static size_t output_to_index(const pool *p, size_t c, size_t y, size_t x) {
    return (c * p->output_height + y) * p->output_width + x;
}

pool *pool_create(size_t channel_count, size_t channel_height, size_t channel_width,
                  size_t pool_size, size_t stride, pool_type type) {
    pool *p = calloc(1, sizeof(pool));
    p->channel_count  = channel_count;
    p->channel_height = channel_height;
    p->channel_width  = channel_width;
    p->pool_size      = pool_size;
    p->stride         = stride;
    p->type           = type;
    p->output_height  = (channel_height - pool_size) / stride + 1;
    p->output_width   = (channel_width - pool_size) / stride + 1;

    size_t isize = channel_count * channel_height * channel_width;
    size_t osize = channel_count * p->output_height * p->output_width;

    p->input       = calloc(isize, sizeof(float));
    p->input_grad  = calloc(isize, sizeof(float));
    p->output      = calloc(osize, sizeof(float));
    p->output_grad = calloc(osize, sizeof(float));
    p->argmax      = calloc(osize, sizeof(size_t));

    return p;
}

void pool_input(pool *p, size_t channel_idx, const float *input) {
    size_t sz = p->channel_height * p->channel_width;
    size_t offset = sz * channel_idx;
    for (size_t i = 0; i < sz; i++) {
        p->input[offset + i] = input[i];
    }
}

void pool_forward_propagate(pool *p) {
    size_t K = p->pool_size;

    for (size_t c = 0; c < p->channel_count; c++) {
        for (size_t oy = 0; oy < p->output_height; oy++) {
            for (size_t ox = 0; ox < p->output_width; ox++) {
                size_t out_idx = output_to_index(p, c, oy, ox);
                size_t top = oy * p->stride;
                size_t left = ox * p->stride;

                if (p->type == POOL_MAX) {
                    float best = -FLT_MAX;
                    size_t best_idx = 0;
                    for (size_t u = 0; u < K; u++) {
                        for (size_t v = 0; v < K; v++) {
                            size_t in_idx = input_to_index(p, c, top + u, left + v);
                            if (p->input[in_idx] > best) {
                                best = p->input[in_idx];
                                best_idx = in_idx;
                            }
                        }
                    }
                    p->output[out_idx] = best;
                    p->argmax[out_idx] = best_idx;
                } else {
                    float sum = 0.0f;
                    for (size_t u = 0; u < K; u++) {
                        for (size_t v = 0; v < K; v++) {
                            sum += p->input[input_to_index(p, c, top + u, left + v)];
                        }
                    }
                    p->output[out_idx] = sum / (float)(K * K);
                }
            }
        }
    }
}

void pool_fill_output_grad(pool *p, const float *output_grad) {
    size_t osize = p->channel_count * p->output_height * p->output_width;
    for (size_t i = 0; i < osize; i++) {
        p->output_grad[i] = output_grad[i];
    }
}

void pool_back_propagate(pool *p) {
    size_t K = p->pool_size;
    size_t isize = p->channel_count * p->channel_height * p->channel_width;

    for (size_t i = 0; i < isize; i++) {
        p->input_grad[i] = 0.0f;
    }

    for (size_t c = 0; c < p->channel_count; c++) {
        for (size_t oy = 0; oy < p->output_height; oy++) {
            for (size_t ox = 0; ox < p->output_width; ox++) {
                size_t out_idx = output_to_index(p, c, oy, ox);
                float g = p->output_grad[out_idx];

                if (p->type == POOL_MAX) {
                    p->input_grad[p->argmax[out_idx]] += g;
                } else {
                    float share = g / (float)(K * K);
                    size_t top = oy * p->stride;
                    size_t left = ox * p->stride;
                    for (size_t u = 0; u < K; u++) {
                        for (size_t v = 0; v < K; v++) {
                            p->input_grad[input_to_index(p, c, top + u, left + v)] += share;
                        }
                    }
                }
            }
        }
    }
}

void pool_free(pool *p) {
    if (p == NULL) return;
    if (p->input)       free(p->input);
    if (p->input_grad)  free(p->input_grad);
    if (p->output)      free(p->output);
    if (p->output_grad) free(p->output_grad);
    if (p->argmax)      free(p->argmax);
    free(p);
}

static void pool_component_set_input(component *c, const float *input) {
    pool *p = c->impl;
    size_t channel_size = p->channel_height * p->channel_width;
    for (size_t ch = 0; ch < p->channel_count; ch++) {
        pool_input(p, ch, input + ch * channel_size);
    }
}

static void pool_component_forward(component *c) {
    pool_forward_propagate(c->impl);
}

static const float *pool_component_get_output(component *c) {
    pool *p = c->impl;
    return p->output;
}

static void pool_component_set_output_grad(component *c, const float *grad) {
    pool_fill_output_grad(c->impl, grad);
}

static void pool_component_backward(component *c) {
    pool_back_propagate(c->impl);
}

static const float *pool_component_get_input_grad(component *c) {
    pool *p = c->impl;
    return p->input_grad;
}

static size_t pool_component_param_group_count(component *c) {
    (void)c;
    return 0;
}

static const char *pool_component_name(const component *c) {
    (void)c;
    return "pool";
}

static int pool_write_shape(ser_writer *w, const component_shape *shape) {
    if (shape->rank > UINT32_MAX) return -1;
    if (ser_write_u32(w, (uint32_t)shape->rank) != 0) return -1;
    for (size_t i = 0; i < shape->rank; i++) {
        if (shape->dims[i] > UINT32_MAX) return -1;
        if (ser_write_u32(w, (uint32_t)shape->dims[i]) != 0) return -1;
    }
    return 0;
}

/**
 * Read a serialized shape and verify that it matches the expected shape.
 *
 * @param r Reader positioned at the serialized shape.
 * @param expected Component shape that the file must match.
 * @return 0 on success, -1 on truncated data or rank/dimension mismatch.
 *
 * @note The serialized shape is redundant for pool because it can be derived
 *       from the config fields (channel_count, dimensions, pool_size, stride).
 *       It is kept for consistency checking and to keep the component block
 *       layout uniform with other components.
 */
static int pool_read_shape_check(ser_reader *r, const component_shape *expected) {
    uint32_t rank;
    if (ser_read_u32(r, &rank) != 0) return -1;
    if ((size_t)rank != expected->rank) return -1;
    for (size_t i = 0; i < expected->rank; i++) {
        uint32_t dim;
        if (ser_read_u32(r, &dim) != 0) return -1;
        if (expected->dims[i] != (size_t)dim) return -1;
    }
    return 0;
}

static int pool_component_serialize(const component *c, const optimizer *opt,
                                    ser_writer *w) {
    (void)opt;
    const pool *p = (const pool *)c->impl;
    const char *type_name = component_name(c);
    if (type_name == NULL) return -1;
    if (ser_write_string(w, type_name) != 0) return -1;
    if (p->channel_count > UINT32_MAX ||
        p->channel_height > UINT32_MAX ||
        p->channel_width > UINT32_MAX ||
        p->pool_size > UINT32_MAX ||
        p->stride > UINT32_MAX) {
        return -1;
    }
    if (ser_write_u32(w, (uint32_t)p->channel_count) != 0) return -1;
    if (ser_write_u32(w, (uint32_t)p->channel_height) != 0) return -1;
    if (ser_write_u32(w, (uint32_t)p->channel_width) != 0) return -1;
    if (ser_write_u32(w, (uint32_t)p->pool_size) != 0) return -1;
    if (ser_write_u32(w, (uint32_t)p->stride) != 0) return -1;
    if (ser_write_u32(w, (uint32_t)p->type) != 0) return -1;

    if (pool_write_shape(w, &c->input_shape) != 0) return -1;
    if (pool_write_shape(w, &c->output_shape) != 0) return -1;
    if (c->opt_states != NULL || c->opt_state_count != 0) return -1;
    return ser_write_u32(w, 0);
}

static int pool_dims_valid(size_t C, size_t H, size_t W, size_t K,
                           size_t stride, pool_type type) {
    if (C == 0 || H == 0 || W == 0 || K == 0 || stride == 0) return 0;
    if (type != POOL_MAX && type != POOL_AVG) return 0;
    if (K > H || K > W) return 0;

    size_t out_h = (H - K) / stride + 1;
    size_t out_w = (W - K) / stride + 1;
    size_t t;
    if (__builtin_mul_overflow(C, H, &t) || __builtin_mul_overflow(t, W, &t))
        return 0;
    if (__builtin_mul_overflow(C, out_h, &t) || __builtin_mul_overflow(t, out_w, &t))
        return 0;
    return 1;
}

static component *pool_component_deserialize(optimizer *opt, ser_reader *r) {
    uint32_t c_in, h_in, w_in, psize, pstride, ptype;
    if (ser_read_u32(r, &c_in) != 0 ||
        ser_read_u32(r, &h_in) != 0 ||
        ser_read_u32(r, &w_in) != 0 ||
        ser_read_u32(r, &psize) != 0 ||
        ser_read_u32(r, &pstride) != 0 ||
        ser_read_u32(r, &ptype) != 0) {
        return NULL;
    }
    if (ptype > (uint32_t)POOL_AVG) return NULL;

    size_t C = (size_t)c_in;
    size_t H = (size_t)h_in;
    size_t W = (size_t)w_in;
    size_t K = (size_t)psize;
    size_t stride = (size_t)pstride;
    pool_type type = (pool_type)ptype;
    if (!pool_dims_valid(C, H, W, K, stride, type)) return NULL;

    pool *p = pool_create(C, H, W, K, stride, type);
    if (p == NULL) return NULL;

    size_t in_dims[3] = { C, H, W };
    size_t out_dims[3] = { C, p->output_height, p->output_width };
    component_shape in_shape = component_shape_create(3, in_dims);
    component_shape out_shape = component_shape_create(3, out_dims);
    component *c = component_create(&pool_component_ops, p, &in_shape, &out_shape);
    component_shape_free(&in_shape);
    component_shape_free(&out_shape);
    if (c == NULL) {
        pool_free(p);
        return NULL;
    }

    if (pool_read_shape_check(r, &c->input_shape) != 0 ||
        pool_read_shape_check(r, &c->output_shape) != 0) {
        component_free(c, opt);
        return NULL;
    }

    uint32_t group_count;
    if (ser_read_u32(r, &group_count) != 0 || group_count != 0) {
        component_free(c, opt);
        return NULL;
    }
    return c;
}

static void pool_component_free_impl(component *c) {
    pool_free(c->impl);
}

const component_ops pool_component_ops = {
    .name = pool_component_name,
    .set_input = pool_component_set_input,
    .forward = pool_component_forward,
    .get_output = pool_component_get_output,
    .set_output_grad = pool_component_set_output_grad,
    .backward = pool_component_backward,
    .get_input_grad = pool_component_get_input_grad,
    .param_group_count = pool_component_param_group_count,
    .serialize = pool_component_serialize,
    .deserialize = pool_component_deserialize,
    .free_impl = pool_component_free_impl,
};

component *pool_component_create(pool *p) {
    if (p == NULL)
        return NULL;

    size_t in_dims[3] = { p->channel_count, p->channel_height, p->channel_width };
    size_t out_dims[3] = { p->channel_count, p->output_height, p->output_width };

    component_shape in_shape = component_shape_create(3, in_dims);
    component_shape out_shape = component_shape_create(3, out_dims);

    component *c = component_create(&pool_component_ops, p, &in_shape, &out_shape);
    component_shape_free(&in_shape);
    component_shape_free(&out_shape);
    return c;
}
