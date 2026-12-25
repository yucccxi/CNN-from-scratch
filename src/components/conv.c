#include <stdlib.h>
#include <stdint.h>

#include "components/conv.h"

#include "imath.h"

extern const component_ops conv_component_ops;

static size_t kernel_to_index(conv *base, size_t i, size_t j, size_t k, size_t l) {
    size_t p = base->channel_count * base->kernel_size * base->kernel_size;
    size_t q = base->kernel_size * base->kernel_size;
    size_t r = base->kernel_size;
    return p * i + q * j + r * k + l;
}

static size_t output_to_index(conv *base, size_t i, size_t j, size_t k) {
    size_t p = base->channel_width * base->channel_height;
    size_t q = base->channel_height;
    return p * i + q * j + k;
}

conv *conv_create(size_t channel_count, size_t channel_height, size_t channel_width,
                      size_t kernel_count, size_t kernel_size,
                      activate_fn activate, activate_grad_fn activate_grad) {
    
    conv *base = calloc(1, sizeof(conv));
    base->channel_count  = channel_count;
    base->channel_height = channel_height;
    base->channel_width  = channel_width;
    base->kernel_count   = kernel_count;
    base->kernel_size    = kernel_size;
    base->activate       = activate;
    base->activate_grad  = activate_grad;

    size_t ksize = kernel_count * (channel_count * kernel_size * kernel_size);
    size_t osize = kernel_count * channel_width * channel_height;
    size_t isize = channel_count * channel_height * channel_width;

    base->kernel      = calloc(ksize, sizeof(float));
    base->kernel_grad = calloc(ksize, sizeof(float));
    base->bias        = calloc(kernel_count, sizeof(float));
    base->bias_grad   = calloc(kernel_count, sizeof(float));
    base->value       = calloc(osize, sizeof(float));
    base->activated      = calloc(osize, sizeof(float));
    base->activated_grad = calloc(osize, sizeof(float));
    base->input       = calloc(isize, sizeof(float));
    base->input_grad  = calloc(isize, sizeof(float));

    for (size_t i = 0; i < ksize; i++) {
        base->kernel[i] = he_init(channel_count * kernel_size * kernel_size);
    }

    return base;
}

void conv_forward_propagate(conv *base) {
    size_t C = base->channel_count;
    size_t H = base->channel_height;
    size_t W = base->channel_width;
    size_t K = base->kernel_size;
    size_t pad = K / 2;

    for (size_t o = 0; o < base->kernel_count; o++) {
        for (size_t y = 0; y < H; y++) {
            for (size_t x = 0; x < W; x++) {
                float sum = 0.0f;
                for (size_t c = 0; c < C; c++) {
                    for (size_t u = 0; u < K; u++) {
                        for (size_t v = 0; v < K; v++) {
                            int64_t iy = (int64_t)y + (int64_t)u - (int64_t)pad;
                            int64_t ix = (int64_t)x + (int64_t)v - (int64_t)pad;
                            if (iy < 0 || iy >= (int64_t)H || ix < 0 || ix >= (int64_t)W)
                                continue; // zero padding
                            sum += base->input[output_to_index(base, c, iy, ix)]
                                 * base->kernel[kernel_to_index(base, o, c, u, v)];
                        }
                    }
                }
                base->value[output_to_index(base, o, y, x)] = sum + base->bias[o];
            }
        }
    }

    size_t osize = base->kernel_count * H * W;
    base->activate(base->value, base->activated, osize);
}

void conv_input(conv *base, size_t channel_idx, const float *input) {
    size_t sz     = base->channel_height * base->channel_width;
    size_t offset = sz * channel_idx;
    for (size_t i = 0; i < sz; i++) {
        base->input[offset + i] = input[i];
    }
}

void conv_fill_activated_grad(conv *base, const float *output_grad) {
    size_t sz = base->kernel_count * base->channel_height * base->channel_width;
    for (size_t i = 0; i < sz; i++) {
        base->activated_grad[i] = output_grad[i];
    }
}

void conv_back_propagate(conv *base) {
    size_t C = base->channel_count;
    size_t H = base->channel_height;
    size_t W = base->channel_width;
    size_t K = base->kernel_size;
    size_t pad = K / 2;

    size_t ksize = base->kernel_count * (C * K * K);
    size_t isize = C * H * W;
    size_t osize = base->kernel_count * H * W;

    base->activate_grad(base->value, base->activated, base->activated_grad, osize);

    for (size_t i = 0; i < ksize; i++)
        base->kernel_grad[i] = 0.0f;
    for (size_t o = 0; o < base->kernel_count; o++)
        base->bias_grad[o] = 0.0f;
    for (size_t i = 0; i < isize; i++)
        base->input_grad[i] = 0.0f;

    for (size_t o = 0; o < base->kernel_count; o++) {
        for (size_t y = 0; y < H; y++) {
            for (size_t x = 0; x < W; x++) {
                float g = base->activated_grad[output_to_index(base, o, y, x)];
                base->bias_grad[o] += g;

                for (size_t c = 0; c < C; c++) {
                    for (size_t u = 0; u < K; u++) {
                        for (size_t v = 0; v < K; v++) {
                            int64_t iy = (int64_t)y + (int64_t)u - (int64_t)pad;
                            int64_t ix = (int64_t)x + (int64_t)v - (int64_t)pad;
                            if (iy < 0 || iy >= (int64_t)H || ix < 0 || ix >= (int64_t)W)
                                continue;

                            size_t in_idx = output_to_index(base, c, iy, ix);
                            size_t k_idx  = kernel_to_index(base, o, c, u, v);

                            base->input_grad[in_idx]  += g * base->kernel[k_idx];
                            base->kernel_grad[k_idx]  += g * base->input[in_idx];
                        }
                    }
                }
            }
        }
    }
}

void conv_free(conv *base) {
    
    if (base == NULL) return;

    if (base->kernel)      free(base->kernel);
    if (base->kernel_grad) free(base->kernel_grad);
    if (base->bias)        free(base->bias);
    if (base->bias_grad)   free(base->bias_grad);
    if (base->value)       free(base->value);
    if (base->activated)      free(base->activated);
    if (base->activated_grad) free(base->activated_grad);
    if (base->input)       free(base->input);
    if (base->input_grad)  free(base->input_grad);
    free(base);
}

static void conv_component_set_input(component *c, const float *input) {
    conv *base = c->impl;
    size_t channel_size = base->channel_height * base->channel_width;
    for (size_t ch = 0; ch < base->channel_count; ch++) {
        conv_input(base, ch, input + ch * channel_size);
    }
}

static void conv_component_forward(component *c) {
    conv_forward_propagate(c->impl);
}

static const float *conv_component_get_output(component *c) {
    conv *base = c->impl;
    return base->activated;
}

static void conv_component_set_output_grad(component *c, const float *grad) {
    conv_fill_activated_grad(c->impl, grad);
}

static void conv_component_backward(component *c) {
    conv_back_propagate(c->impl);
}

static const float *conv_component_get_input_grad(component *c) {
    conv *base = c->impl;
    return base->input_grad;
}

static size_t conv_component_param_group_count(component *c) {
    (void)c;
    return 2;
}

static component_param conv_component_get_param(component *c, size_t index) {
    conv *base = c->impl;
    component_param param;
    if (index == 0) {
        param.value = base->kernel;
        param.grad = base->kernel_grad;
        param.count = base->kernel_count * base->channel_count
                    * base->kernel_size * base->kernel_size;
    } else {
        param.value = base->bias;
        param.grad = base->bias_grad;
        param.count = base->kernel_count;
    }
    return param;
}

static const char *conv_component_name(const component *c) {
    (void)c;
    return "conv";
}

static int conv_write_shape(ser_writer *w, const component_shape *shape) {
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
 * @note The serialized shape is redundant for conv because the input and
 *       output shapes can be derived from the config fields. It is kept for
 *       consistency checking and to keep the component block layout uniform
 *       with other components.
 */
static int conv_read_shape_check(ser_reader *r, const component_shape *expected) {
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

static int conv_write_param_group(ser_writer *w, const float *values,
                                  size_t count, const void *state,
                                  const optimizer *opt) {
    if (count > UINT32_MAX) return -1;
    if (ser_write_u32(w, (uint32_t)count) != 0) return -1;
    if (ser_write_f32_array(w, values, count) != 0) return -1;

    if (state == NULL) {
        return ser_write_u8(w, 0);
    }

    ser_writer state_w;
    ser_writer_init(&state_w);
    if (optimizer_serialize_state(opt, state, count, &state_w) != 0) {
        ser_writer_free(&state_w);
        return -1;
    }
    if (state_w.size > UINT32_MAX) {
        ser_writer_free(&state_w);
        return -1;
    }

    int failed = 0;
    if (ser_write_u8(w, 1) != 0) failed = 1;
    if (!failed && ser_write_u32(w, (uint32_t)state_w.size) != 0) failed = 1;
    if (!failed && ser_write_bytes(w, state_w.data, state_w.size) != 0) failed = 1;
    ser_writer_free(&state_w);
    return failed ? -1 : 0;
}

static int conv_read_param_group(ser_reader *r, optimizer *opt, float *values,
                                 size_t expected_count, void **state_slot) {
    uint32_t count_u32;
    if (ser_read_u32(r, &count_u32) != 0) return -1;
    if ((size_t)count_u32 != expected_count) return -1;
    if (ser_read_f32_array(r, values, expected_count) != 0) return -1;

    unsigned char has_state;
    if (ser_read_u8(r, &has_state) != 0) return -1;
    if (has_state != 0 && has_state != 1) return -1;
    if (has_state == 0) return 0;

    uint32_t state_size;
    if (ser_read_u32(r, &state_size) != 0) return -1;

    ser_reader state_r;
    if (ser_reader_slice(r, state_size, &state_r) != 0) return -1;

    void *state = NULL;
    if (optimizer_deserialize_state(opt, &state, expected_count, &state_r) != 0) {
        if (state != NULL) optimizer_free_state(opt, state);
        return -1;
    }

    if (state == NULL || ser_reader_remaining(&state_r) != 0) {
        if (state != NULL) optimizer_free_state(opt, state);
        return -1;
    }

    *state_slot = state;
    
    return 0;
}

static int conv_component_serialize(const component *c, const optimizer *opt,
                                    ser_writer *w) {
    const conv *base = (const conv *)c->impl;
    const char *act_name = activate_name(base->activate, base->activate_grad);
    if (act_name == NULL) return -1;
    const char *type_name = component_name(c);
    if (type_name == NULL) return -1;
    if (ser_write_string(w, type_name) != 0) return -1;

    if (base->channel_count > UINT32_MAX ||
        base->channel_height > UINT32_MAX ||
        base->channel_width > UINT32_MAX ||
        base->kernel_count > UINT32_MAX ||
        base->kernel_size > UINT32_MAX) {
        return -1;
    }

    if (ser_write_u32(w, (uint32_t)base->channel_count) != 0)  return -1;
    if (ser_write_u32(w, (uint32_t)base->channel_height) != 0) return -1;
    if (ser_write_u32(w, (uint32_t)base->channel_width) != 0)  return -1;
    if (ser_write_u32(w, (uint32_t)base->kernel_count) != 0)   return -1;
    if (ser_write_u32(w, (uint32_t)base->kernel_size) != 0)    return -1;
    if (ser_write_string(w, act_name) != 0) return -1;

    if (conv_write_shape(w, &c->input_shape) != 0)        return -1;
    if (conv_write_shape(w, &c->output_shape) != 0)       return -1;
    if (c->opt_states == NULL || c->opt_state_count != 2) return -1;
    if (ser_write_u32(w, 2) != 0) return -1;

    size_t kernel_elements = base->kernel_count * base->channel_count
                           * base->kernel_size * base->kernel_size;
    if (conv_write_param_group(w, base->kernel, kernel_elements,
                               c->opt_states[0], opt) != 0) {
        return -1;
    }
    if (conv_write_param_group(w, base->bias, base->kernel_count,
                               c->opt_states[1], opt) != 0) {
        return -1;
    }

    return 0;
}

/**
 * Validate convolution dimensions read from a checkpoint before allocation.
 *
 * Checks that all dimensions are non-zero and that the input element count
 * (C*H*W), output element count (O*H*W) and kernel element count (O*C*K*K)
 * do not overflow size_t.
 *
 * @param C Number of input channels.
 * @param H Input height.
 * @param W Input width.
 * @param O Number of output channels (kernels).
 * @param K Kernel size.
 * @return 1 if the dimensions are valid, 0 otherwise.
 */
static int conv_dims_valid(size_t C, size_t H, size_t W, size_t O, size_t K) {
    if (C == 0 || H == 0 || W == 0 || O == 0 || K == 0) return 0;
    size_t t;
    if (__builtin_mul_overflow(C, H, &t) || __builtin_mul_overflow(t, W, &t))
        return 0;
    if (__builtin_mul_overflow(O, H, &t) || __builtin_mul_overflow(t, W, &t))
        return 0;
    if (__builtin_mul_overflow(O, C, &t) ||
        __builtin_mul_overflow(t, K, &t) ||
        __builtin_mul_overflow(t, K, &t)) {
        return 0;
    }
    return 1;
}

static component *conv_component_deserialize(optimizer *opt, ser_reader *r) {
    uint32_t c_in, h_in, w_in, k_count, k_size;
    char act_name[64];

    if (ser_read_u32(r, &c_in) != 0 ||
        ser_read_u32(r, &h_in) != 0 ||
        ser_read_u32(r, &w_in) != 0 ||
        ser_read_u32(r, &k_count) != 0 ||
        ser_read_u32(r, &k_size) != 0) {
        return NULL;
    }
    if (ser_read_string(r, act_name, sizeof(act_name)) != 0) return NULL;

    activate_fn act;
    activate_grad_fn act_grad;
    if (activate_lookup(act_name, &act, &act_grad) != 0) return NULL;

    size_t C = (size_t)c_in;
    size_t H = (size_t)h_in;
    size_t W = (size_t)w_in;
    size_t O = (size_t)k_count;
    size_t K = (size_t)k_size;
    if (!conv_dims_valid(C, H, W, O, K)) return NULL;

    conv *base = conv_create(C, H, W, O, K, act, act_grad);
    if (base == NULL) return NULL;

    size_t in_dims[3] = { C, H, W };
    size_t out_dims[3] = { O, H, W };
    component_shape in_shape = component_shape_create(3, in_dims);
    component_shape out_shape = component_shape_create(3, out_dims);
    component *c = component_create(&conv_component_ops, base, &in_shape, &out_shape);
    component_shape_free(&in_shape);
    component_shape_free(&out_shape);
    if (c == NULL) {
        conv_free(base);
        return NULL;
    }

    if (conv_read_shape_check(r, &c->input_shape) != 0 ||
        conv_read_shape_check(r, &c->output_shape) != 0) {
        component_free(c, opt);
        return NULL;
    }

    uint32_t group_count;
    if (ser_read_u32(r, &group_count) != 0 || group_count != 2) {
        component_free(c, opt);
        return NULL;
    }
    c->opt_states = calloc(2, sizeof(void *));
    if (c->opt_states == NULL) {
        component_free(c, opt);
        return NULL;
    }
    c->opt_state_count = 2;

    size_t kernel_elements = base->kernel_count * base->channel_count
                           * base->kernel_size * base->kernel_size;
    if (conv_read_param_group(r, opt, base->kernel, kernel_elements,
                              &c->opt_states[0]) != 0 ||
        conv_read_param_group(r, opt, base->bias, base->kernel_count,
                              &c->opt_states[1]) != 0) {
        component_free(c, opt);
        return NULL;
    }
    return c;
}

static void conv_component_free_impl(component *c) {
    conv_free(c->impl);
}

const component_ops conv_component_ops = {
    .name = conv_component_name,
    .set_input = conv_component_set_input,
    .forward = conv_component_forward,
    .get_output = conv_component_get_output,
    .set_output_grad = conv_component_set_output_grad,
    .backward = conv_component_backward,
    .get_input_grad = conv_component_get_input_grad,
    .param_group_count = conv_component_param_group_count,
    .get_param = conv_component_get_param,
    .serialize = conv_component_serialize,
    .deserialize = conv_component_deserialize,
    .free_impl = conv_component_free_impl,
};

component *conv_component_create(conv *base) {
    if (base == NULL)
        return NULL;

    size_t in_dims[3] = { base->channel_count, base->channel_height, base->channel_width };
    size_t out_dims[3] = { base->kernel_count, base->channel_height, base->channel_width };

    component_shape in_shape = component_shape_create(3, in_dims);
    component_shape out_shape = component_shape_create(3, out_dims);

    component *c = component_create(&conv_component_ops, base, &in_shape, &out_shape);
    component_shape_free(&in_shape);
    component_shape_free(&out_shape);
    return c;
}
