#ifndef MODEL_H
#define MODEL_H

#include "comps/MLP.h"
#include "comps/conv_base.h"
#include "comps/pool.h"

typedef struct model model;

struct model {
    float learning_rate;

    conv_base *conv1;
    pool *pool1;
    conv_base *conv2;
    pool *pool2;
    MLP *mlp;
};

model *model_create(conv_base *conv1, pool *pool1,
                    conv_base *conv2, pool *pool2,
                    MLP *mlp, float learning_rate);

void model_input(model *m, const float *input);

void model_forward_propagate(model *m);

void model_back_propagate(model *m, const float *label);

void model_sgd_step(model *m);

void model_free(model *m);

#endif
