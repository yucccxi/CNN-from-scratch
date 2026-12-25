#ifndef CONV_H
#define CONV_H

#include <stddef.h>

#include "activate.h"
#include "components/component.h"

typedef struct conv conv;

struct conv {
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

conv *conv_create(size_t channel_count, size_t channel_height, size_t channel_width,
                      size_t kernel_count, size_t kernel_size,
                      activate_fn activate, activate_grad_fn activate_grad);

void conv_input(conv *base, size_t channel, const float *input);

void conv_forward_propagate(conv *base);

void conv_fill_activated_grad(conv *base, const float *output_grad);

void conv_back_propagate(conv *base);

void conv_free(conv *base);

component *conv_component_create(conv *base);

#endif