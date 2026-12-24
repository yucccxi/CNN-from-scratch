#ifndef MLP_H
#define MLP_H

#include <stddef.h>

typedef struct MLP MLP;

typedef struct MLP_layer MLP_layer;
typedef struct MLP_layer_param MLP_layer_param;

typedef struct MLP_optimizer MLP_optimizer;

typedef void (*MLP_neuron_activate_fn)(const float *value, float *activated, size_t n);
// in-place update gradients
typedef void (*MLP_neuron_activate_grad_fn)(const float *value, const float *activated, float *grad, size_t n);

typedef float (*MLP_loss_fn)(const float *output, const float *label, size_t n);
// in-place update gradients
typedef void  (*MLP_loss_grad_fn)(const float *output, const float *label, float *grad, size_t n);

struct MLP_layer_param {
    size_t count;
    MLP_neuron_activate_fn      activate_fn;
    MLP_neuron_activate_grad_fn activate_grad_fn;
};

struct MLP_layer {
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

    MLP_layer *prev;
    MLP_layer *next;

    MLP_neuron_activate_fn      activate_fn;
    MLP_neuron_activate_grad_fn activate_grad_fn;
};

struct MLP {
    size_t layer_count; // excluded input layer
    MLP_layer *head; // input
    MLP_layer *tail; // output

    float loss;
    MLP_loss_fn loss_fn;
    MLP_loss_grad_fn loss_grad_fn;

    float learning_rate;
};

MLP *MLP_create(size_t input_size, size_t layer_count,
                    const MLP_layer_param **layer_param,
                    MLP_loss_fn loss_fn,
                    MLP_loss_grad_fn loss_grad_fn,
                    float learning_rate);

void MLP_input(MLP *mlp, const float *input);

void MLP_forward_propagate(MLP *mlp);

void MLP_back_propagate(MLP *mlp, const float *label);

void MLP_sgd_step(MLP *mlp);

void MLP_layer_free(MLP_layer *layer);

void MLP_free(MLP *mlp);

#endif