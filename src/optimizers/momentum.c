#include <stdlib.h>

#include "optimizers/momentum.h"

static const char *momentum_name(const optimizer *opt) {
    (void)opt;
    return "momentum";
}

static int momentum_serialize_config(const optimizer *opt, ser_writer *w) {
    const momentum_config *cfg = (const momentum_config *)opt->config;
    if (cfg == NULL) return -1;
    if (ser_write_f32(w, cfg->learning_rate) != 0) return -1;
    return ser_write_f32(w, cfg->momentum);
}

static optimizer *momentum_deserialize_config(ser_reader *r) {
    float learning_rate;
    float momentum;
    if (ser_read_f32(r, &learning_rate) != 0) return NULL;
    if (ser_read_f32(r, &momentum) != 0) return NULL;
    return momentum_optimizer_create(learning_rate, momentum);
}

static int momentum_serialize_state(const optimizer *opt, const void *state,
                                    size_t param_count, ser_writer *w) {
    (void)opt;
    const momentum_state *st = (const momentum_state *)state;
    if (st == NULL || st->count != param_count) return -1;
    return ser_write_f32_array(w, st->velocity, param_count);
}

static int momentum_deserialize_state(const optimizer *opt, void **state,
                                      size_t param_count, ser_reader *r) {
    (void)opt;
    if (state == NULL) return -1;

    momentum_state *st = calloc(1, sizeof(momentum_state));
    if (st == NULL) return -1;
    st->count = param_count;

    if (param_count > 0) {
        st->velocity = calloc(param_count, sizeof(float));
        if (st->velocity == NULL) {
            free(st);
            return -1;
        }
        if (ser_read_f32_array(r, st->velocity, param_count) != 0) {
            free(st->velocity);
            free(st);
            return -1;
        }
    }

    *state = st;
    return 0;
}

static void momentum_update(optimizer *opt, float *param, const float *grad,
                            size_t n, void **state) {
    const momentum_config *cfg = (const momentum_config *)opt->config;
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
    float lr = cfg->learning_rate;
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

const optimizer_ops momentum_ops = {
    .name = momentum_name,
    .serialize_config = momentum_serialize_config,
    .deserialize_config = momentum_deserialize_config,
    .serialize_state = momentum_serialize_state,
    .deserialize_state = momentum_deserialize_state,
    .update = momentum_update,
    .free_state = momentum_free_state,
    .destroy = momentum_destroy,
};

optimizer *momentum_optimizer_create(float learning_rate, float momentum) {
    optimizer *opt = calloc(1, sizeof(optimizer));
    momentum_config *cfg = calloc(1, sizeof(momentum_config));

    cfg->learning_rate = learning_rate;
    cfg->momentum = momentum;
    opt->ops = &momentum_ops;
    opt->config = cfg;
    return opt;
}
