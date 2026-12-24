#include <stdlib.h>

#include "optimizers/momentum.h"

static void momentum_update(optimizer *opt, float *param, const float *grad,
                            size_t n, void **state) {
    momentum_config *cfg = (momentum_config *)opt->config;
    momentum_state *st = (momentum_state *)(*state);

    if (st == NULL) {
        st = calloc(1, sizeof(momentum_state));
        st->count = n;
        st->velocity = calloc(n, sizeof(float));
        *state = st;
    } else if (st->count != n) {
        free(st->velocity);
        st->count = n;
        st->velocity = calloc(n, sizeof(float));
    }

    float mu = cfg->momentum;
    float lr = opt->learning_rate;
    for (size_t i = 0; i < n; i++) {
        st->velocity[i] = mu * st->velocity[i] + grad[i];
        param[i] -= lr * st->velocity[i];
    }
}

static void momentum_free_state(optimizer *opt, void *state) {
    (void)opt;
    momentum_state *st = (momentum_state *)state;
    free(st->velocity);
    free(st);
}

static void momentum_destroy(optimizer *opt) {
    free(opt->config);
    free(opt);
}

static const optimizer_ops momentum_ops = {
    .update = momentum_update,
    .free_state = momentum_free_state,
    .destroy = momentum_destroy,
};

optimizer *momentum_optimizer_create(float learning_rate, float momentum) {
    optimizer *opt = calloc(1, sizeof(optimizer));
    momentum_config *cfg = calloc(1, sizeof(momentum_config));

    cfg->momentum = momentum;
    opt->ops = &momentum_ops;
    opt->learning_rate = learning_rate;
    opt->config = cfg;
    return opt;
}
