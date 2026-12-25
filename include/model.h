#ifndef MODEL_H
#define MODEL_H

#include <stddef.h>

#include "imath.h"
#include "components/component.h"
#include "optimizers/optimizer.h"

typedef struct model model;

struct model {
    component *head;
    component *tail;
    optimizer *opt;

    loss_fn loss_func;
    loss_grad_fn loss_grad_func;
    float *output_grad;
};

model *model_create(optimizer *opt, loss_fn loss_func, loss_grad_fn loss_grad_func);

int model_add_component(model *m, component *c);

int model_save(const model *m, const char *path);

model *model_load(const char *path);

float model_loss(model *m, const float *label);

void model_input(model *m, const float *input);

void model_forward_propagate(model *m);

void model_back_propagate(model *m, const float *label);

void model_step(model *m);

void model_free(model *m);

#endif
