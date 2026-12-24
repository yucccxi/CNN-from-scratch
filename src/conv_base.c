#include <stdlib.h>

#include "imath.h"
#include "conv_base.h"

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
                      size_t kernel_count, size_t kernel_size) {
    
    conv_base *base = calloc(1, sizeof(conv_base));
    base->channel_count  = channel_count;
    base->channel_height = channel_height;
    base->channel_width  = channel_width;
    base->kernel_count   = kernel_count;
    base->kernel_size    = kernel_size;

    size_t ksize = kernel_count * (channel_count * kernel_size * kernel_size);
    size_t osize = kernel_count * channel_width * channel_height;
    size_t isize = channel_count * channel_height * channel_width;

    base->kernel = calloc(ksize, sizeof(float));
    base->output = calloc(osize, sizeof(float));
    base->input  = calloc(isize, sizeof(float));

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
                base->output[output_to_index(base, o, y, x)] = sum;
            }
        }
    }
}

void conv_base_input(conv_base *base, size_t channel_idx, const float *input) {
    size_t sz     = base->channel_height * base->channel_width;
    size_t offset = sz * channel_idx;
    for (size_t i = 0; i < sz; i++) {
        base->input[offset + i] = input[i];
    }
}

void conv_base_free(conv_base *base) {
    if (base->kernel) free(base->kernel);
    if (base->output) free(base->output);
    if (base->input)  free(base->input);
    if (base)         free(base);
}
