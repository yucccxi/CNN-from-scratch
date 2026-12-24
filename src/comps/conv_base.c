#include <stdlib.h>
#include <stdint.h>

#include "comps/conv_base.h"

#include "imath.h"

static size_t kernel_to_index(conv_base *base, size_t i, size_t j, size_t k, size_t l) {
    size_t p = base->channel_count * base->kernel_size * base->kernel_size;
    size_t q = base->kernel_size * base->kernel_size;
    size_t r = base->kernel_size;
    return p * i + q * j + r * k + l;
}

static size_t output_to_index(conv_base *base, size_t i, size_t j, size_t k) {
    size_t p = base->channel_width * base->channel_height;
    size_t q = base->channel_height;
    return p * i + q * j + k;
}

conv_base *conv_base_create(size_t channel_count, size_t channel_height, size_t channel_width,
                      size_t kernel_count, size_t kernel_size,
                      activate_fn activate, activate_grad_fn activate_grad) {
    
    conv_base *base = calloc(1, sizeof(conv_base));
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

void conv_base_forward_propagate(conv_base *base) {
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

void conv_base_input(conv_base *base, size_t channel_idx, const float *input) {
    size_t sz     = base->channel_height * base->channel_width;
    size_t offset = sz * channel_idx;
    for (size_t i = 0; i < sz; i++) {
        base->input[offset + i] = input[i];
    }
}

void conv_base_fill_activated_grad(conv_base *base, const float *output_grad) {
    size_t sz = base->kernel_count * base->channel_height * base->channel_width;
    for (size_t i = 0; i < sz; i++) {
        base->activated_grad[i] = output_grad[i];
    }
}

void conv_base_back_propagate(conv_base *base) {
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

void conv_base_free(conv_base *base) {
    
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
    conv_base *base = c->impl;
    size_t channel_size = base->channel_height * base->channel_width;
    for (size_t ch = 0; ch < base->channel_count; ch++) {
        conv_base_input(base, ch, input + ch * channel_size);
    }
}

static void conv_component_forward(component *c) {
    conv_base_forward_propagate(c->impl);
}

static const float *conv_component_get_output(component *c) {
    conv_base *base = c->impl;
    return base->activated;
}

static void conv_component_set_output_grad(component *c, const float *grad) {
    conv_base_fill_activated_grad(c->impl, grad);
}

static void conv_component_backward(component *c) {
    conv_base_back_propagate(c->impl);
}

static const float *conv_component_get_input_grad(component *c) {
    conv_base *base = c->impl;
    return base->input_grad;
}

static size_t conv_component_param_group_count(component *c) {
    (void)c;
    return 2;
}

static component_param conv_component_get_param(component *c, size_t index) {
    conv_base *base = c->impl;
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

static void conv_component_free_impl(component *c) {
    conv_base_free(c->impl);
}

static const component_ops conv_component_ops = {
    .name = "conv",
    .set_input = conv_component_set_input,
    .forward = conv_component_forward,
    .get_output = conv_component_get_output,
    .set_output_grad = conv_component_set_output_grad,
    .backward = conv_component_backward,
    .get_input_grad = conv_component_get_input_grad,
    .param_group_count = conv_component_param_group_count,
    .get_param = conv_component_get_param,
    .free_impl = conv_component_free_impl,
};

component *conv_component_create(conv_base *base) {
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
