#ifndef SGD_H
#define SGD_H

#include "optimizers/optimizer.h"

typedef struct sgd_config sgd_config;

struct sgd_config {
    float learning_rate;
};

optimizer *sgd_optimizer_create(float learning_rate);

#endif
