#ifndef MLP_H
#define MLP_H

#include <stddef.h>

#include "imath.h"
#include "activate.h"
#include "components/component.h"

typedef struct mlp mlp;

typedef struct mlp_layer mlp_layer;
typedef struct mlp_layer_param mlp_layer_param;

struct mlp_layer_param {
    size_t count;
    activate_fn      activate;
    activate_grad_fn activate_grad;
};

struct mlp_layer {
    size_t count;
    float *value;
    float *activated;
    // gradient of loss w.r.t. value (pre-activation)
    float *value_grad;

    // prev->count * count
    float *weight;
    // count * 1
    float *bias;

    float *weight_grad;
    float *bias_grad;

    mlp_layer *prev;
    mlp_layer *next;

    activate_fn      activate;
    activate_grad_fn activate_grad;
};

struct mlp {
    size_t layer_count; // excluded input layer
    mlp_layer *head; // input
    mlp_layer *tail; // output

};

mlp *mlp_create(size_t input_size, size_t layer_count,
                    const mlp_layer_param **layer_param);

void mlp_input(mlp *net, const float *input);

void mlp_forward_propagate(mlp *net);

void mlp_back_propagate(mlp *net);

void mlp_layer_free(mlp_layer *layer);

void mlp_free(mlp *net);

component *mlp_component_create(mlp *net);

#endif