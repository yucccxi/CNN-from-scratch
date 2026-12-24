#ifndef CONV_BASE_H
#define CONV_BASE_H

#include <stddef.h>

#include "activate.h"
#include "comps/component.h"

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
    float *input_grad;
    
    // kernel_count * channel_count * kernel_size * kernel_size
    float *kernel;
    float *kernel_grad;
    
    // kernel_count
    float *bias;
    float *bias_grad;
    
    // kernel_count * channel_height * channel_width
    float *value;
    float *activated;
    float *activated_grad;

    activate_fn      activate;
    activate_grad_fn activate_grad;
};

conv_base *conv_base_create(size_t channel_count, size_t channel_height, size_t channel_width,
                      size_t kernel_count, size_t kernel_size,
                      activate_fn activate, activate_grad_fn activate_grad);

void conv_base_input(conv_base *base, size_t channel, const float *input);

void conv_base_forward_propagate(conv_base *base);

void conv_base_fill_activated_grad(conv_base *base, const float *output_grad);

void conv_base_back_propagate(conv_base *base);

void conv_base_free(conv_base *base);

component *conv_component_create(conv_base *base);

#endif