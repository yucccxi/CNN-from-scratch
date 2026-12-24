#ifndef MODEL_H
#define MODEL_H

#include "comps/MLP.h"
#include "comps/conv_base.h"
#include "comps/pool.h"
#include "optimizers/optimizer.h"

typedef struct model model;

struct model {
    conv_base *conv1;
    pool *pool1;
    conv_base *conv2;
    pool *pool2;
    MLP *mlp;

    optimizer *opt;
    void *conv1_kernel_state;
    void *conv1_bias_state;
    void *conv2_kernel_state;
    void *conv2_bias_state;
    void **mlp_weight_states;
    void **mlp_bias_states;
};

model *model_create(conv_base *conv1, pool *pool1,
                    conv_base *conv2, pool *pool2,
                    MLP *mlp, optimizer *opt);

void model_input(model *m, const float *input);

void model_forward_propagate(model *m);

void model_back_propagate(model *m, const float *label);

void model_step(model *m);

void model_free(model *m);

#endif
