#ifndef OPTIMIZER_H
#define OPTIMIZER_H

#include <stddef.h>

typedef struct optimizer optimizer;
typedef struct optimizer_ops optimizer_ops;

struct optimizer_ops {
    void (*update)(optimizer *opt, float *param, const float *grad,
                   size_t n, void **state);

    void (*free_state)(optimizer *opt, void *state);

    void (*destroy)(optimizer *opt);
};

struct optimizer {
    const optimizer_ops *ops;
    float learning_rate;
    void *config;
};

static inline void optimizer_update(optimizer *opt, float *param, const float *grad,
                                    size_t n, void **state) {
    opt->ops->update(opt, param, grad, n, state);
}

static inline void optimizer_free_state(optimizer *opt, void *state) {
    if (state != NULL) {
        opt->ops->free_state(opt, state);
    }
}

static inline void optimizer_free(optimizer *opt) {
    if (opt != NULL) {
        opt->ops->destroy(opt);
    }
}

#endif
