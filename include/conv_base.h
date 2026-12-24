#ifndef CONV_BASE_H
#define CONV_BASE_H

#include <stddef.h>

typedef struct conv_base conv_base;

struct conv_base {
    // shape of input image
    size_t channel_count;
    size_t channel_height;
    size_t channel_width;

    // shape of convolution core
    size_t kernel_size;
    size_t kernel_count;

    // channel_count * channel_height * channel_width
    float *input;

    // kernel_count * channel_count * kernel_size * kernel_size
    float *kernel;
    // kernel_count * channel_height * channel_width
    float *output;
};

conv_base *conv_base_create(size_t channel_count, size_t channel_height, size_t channel_width,
                      size_t kernel_count, size_t kernel_size);

void conv_base_input(conv_base *base, size_t channel, const float *input);

void conv_base_forward_propagate(conv_base *base);

void conv_base_free(conv_base *base);

#endif