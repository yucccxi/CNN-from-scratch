#include <stdlib.h>

#include "optimizers/sgd.h"

static const char *sgd_name(const optimizer *opt) {
    (void)opt;
    return "sgd";
}

static int sgd_serialize_config(const optimizer *opt, ser_writer *w) {
    const sgd_config *cfg = (const sgd_config *)opt->config;
    if (cfg == NULL) return -1;
    return ser_write_f32(w, cfg->learning_rate);
}

static optimizer *sgd_deserialize_config(ser_reader *r) {
    float learning_rate;
    if (ser_read_f32(r, &learning_rate) != 0) return NULL;
    return sgd_optimizer_create(learning_rate);
}

static void sgd_update(optimizer *opt, float *param, const float *grad,
                       size_t n, void **state) {
    (void)state;
    const sgd_config *cfg = (const sgd_config *)opt->config;
    float lr = cfg->learning_rate;
    for (size_t i = 0; i < n; i++) {
        param[i] -= lr * grad[i];
    }
}

static void sgd_free_state(optimizer *opt, void *state) {
    (void)opt;
    (void)state;
}

static void sgd_destroy(optimizer *opt) {
    free(opt->config);
    free(opt);
}

const optimizer_ops sgd_ops = {
    .name = sgd_name,
    .serialize_config = sgd_serialize_config,
    .deserialize_config = sgd_deserialize_config,
    .serialize_state = NULL,
    .deserialize_state = NULL,
    .update = sgd_update,
    .free_state = sgd_free_state,
    .destroy = sgd_destroy,
};

optimizer *sgd_optimizer_create(float learning_rate) {
    optimizer *opt = calloc(1, sizeof(optimizer));
    sgd_config *cfg = calloc(1, sizeof(sgd_config));
    if (opt == NULL || cfg == NULL) {
        free(opt);
        free(cfg);
        return NULL;
    }

    cfg->learning_rate = learning_rate;
    opt->ops = &sgd_ops;
    opt->config = cfg;
    return opt;
}
