#ifndef POOL_H
#define POOL_H

#include <stddef.h>

#include "components/component.h"

typedef struct pool pool;

typedef enum pool_type {
    POOL_MAX,
    POOL_AVG
} pool_type;

struct pool {
    // shape of input
    size_t channel_count;
    size_t channel_height;
    size_t channel_width;

    // pooling window
    size_t pool_size;
    size_t stride;
    pool_type type;

    // shape of output
    size_t output_height;
    size_t output_width;

    // channel_count * channel_height * channel_width
    float *input;
    float *input_grad;

    // channel_count * output_height * output_width
    float *output;
    float *output_grad;

    // argmax index in input for each output position (used by max pooling)
    size_t *argmax;
};

pool *pool_create(size_t channel_count, size_t channel_height, size_t channel_width,
                  size_t pool_size, size_t stride, pool_type type);

void pool_input(pool *p, size_t channel_idx, const float *input);

void pool_forward_propagate(pool *p);

void pool_fill_output_grad(pool *p, const float *output_grad);

void pool_back_propagate(pool *p);

void pool_free(pool *p);

component *pool_component_create(pool *p);

#endif
