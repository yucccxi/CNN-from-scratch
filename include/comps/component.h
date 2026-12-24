#ifndef COMPONENT_H
#define COMPONENT_H

#include <stddef.h>

typedef struct component component;
typedef struct component_ops component_ops;
typedef struct component_shape component_shape;
typedef struct component_param component_param;

struct component_shape {
    size_t rank;
    size_t *dims;
    size_t count; // cached product of dims
};

struct component_param {
    float *value;
    float *grad;
    size_t count;
};

struct component_ops {
    const char *name;

    void (*set_input)(component *c, const float *input);

    void (*forward)(component *c);

    const float *(*get_output)(component *c);

    void (*set_output_grad)(component *c, const float *grad);

    void (*backward)(component *c);

    const float *(*get_input_grad)(component *c);

    size_t (*param_group_count)(component *c);
    component_param (*get_param)(component *c, size_t index);

    void (*free_impl)(component *c);
};

struct component {
    const component_ops *ops;
    void *impl;
    component *prev;
    component *next;

    component_shape input_shape;
    component_shape output_shape;

    // Optimizer states for each parameter block, managed by model.
    void **opt_states;
    size_t opt_state_count;
};

component_shape component_shape_create(size_t rank, const size_t *dims);
component_shape component_shape_clone(const component_shape *shape);
void component_shape_free(component_shape *shape);

component *component_create(const component_ops *ops, void *impl,
                            const component_shape *input_shape,
                            const component_shape *output_shape);

void component_free(component *c);

static inline void component_set_input(component *c, const float *input) {
    c->ops->set_input(c, input);
}

static inline void component_forward(component *c) {
    c->ops->forward(c);
}

static inline const float *component_get_output(component *c) {
    return c->ops->get_output(c);
}

static inline void component_set_output_grad(component *c, const float *grad) {
    c->ops->set_output_grad(c, grad);
}

static inline void component_backward(component *c) {
    c->ops->backward(c);
}

static inline const float *component_get_input_grad(component *c) {
    return c->ops->get_input_grad(c);
}

static inline size_t component_param_group_count(component *c) {
    if (c->ops->param_group_count == NULL)
        return 0;
    return c->ops->param_group_count(c);
}

static inline component_param component_get_param(component *c, size_t index) {
    return c->ops->get_param(c, index);
}

#endif
