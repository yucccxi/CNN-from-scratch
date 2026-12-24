#ifndef MODEL_H
#define MODEL_H

#include "MLP.h"
#include "conv_base.h"

typedef struct model model;

struct model {
    float learning_rate;

    conv_base *conv;
    MLP *mlp;
};

model *model_create(MLP *mlp, conv_base *conv, float learning_rate);

void model_input(model *m, const float *input);

void model_forward_propagate(model *m);

void model_back_propagate(model *m, const float *label);

void model_sgd_step(model *m);

void model_free(model *m);

#endif
