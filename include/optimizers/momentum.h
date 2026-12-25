#ifndef MOMENTUM_H
#define MOMENTUM_H

#include "optimizers/optimizer.h"

typedef struct momentum_config momentum_config;
typedef struct momentum_state momentum_state;

struct momentum_config {
    float learning_rate;
    float momentum;
};

struct momentum_state {
    size_t count;
    float *velocity;
};

optimizer *momentum_optimizer_create(float learning_rate, float momentum);

#endif
