#ifndef COMPONENT_H
#define COMPONENT_H

#include <stddef.h>

#include "tools/serialize.h"
#include "optimizers/optimizer.h"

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
    const char *(*name)(const component *c);

    void (*set_input)(component *c, const float *input);

    void (*forward)(component *c);

    const float *(*get_output)(component *c);

    void (*set_output_grad)(component *c, const float *grad);

    void (*backward)(component *c);

    const float *(*get_input_grad)(component *c);

    size_t (*param_group_count)(component *c);
    component_param (*get_param)(component *c, size_t index);

    /**
     * Write this component's config, shapes, parameters and optimizer states.
     * @param c Component to serialize.
     * @param opt Optimizer used to encode non-null parameter-group states.
     * @param w Writer receiving the component block.
     * @return 0 on success, -1 on failure.
     */
    int (*serialize)(const component *c, const optimizer *opt, ser_writer *w);

    /**
     * Create a new component and load its config, parameters and optimizer states.
     * @param opt Optimizer used to decode and allocate parameter-group states.
     * @param r Reader positioned at the component config (after its type name).
     * @return New fully loaded component on success, NULL on failure.
     */
    component *(*deserialize)(optimizer *opt, ser_reader *r);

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

/**
 * Free a component, its implementation and its optimizer state objects.
 * @param c Component to free; may be NULL.
 * @param opt Optimizer used to free state objects owned by c->opt_states.
 * @return Nothing.
 */
void component_free(component *c, optimizer *opt);

/**
 * Look up registered component ops by component type name.
 * @param name Registered type name such as "conv", "pool" or "mlp".
 * @return Matching ops table, or NULL if not found.
 */
const component_ops *component_ops_lookup(const char *name);

static inline const char *component_name(const component *c) {
    if (c == NULL || c->ops == NULL || c->ops->name == NULL)
        return NULL;
    return c->ops->name(c);
}

/**
 * Serialize a component block through its ops callback.
 * @param c Component to serialize.
 * @param opt Optimizer used to encode non-null parameter-group states.
 * @param w Writer receiving the component block.
 * @return 0 on success, -1 on invalid component or serialization failure.
 */
static inline int component_serialize(const component *c, const optimizer *opt,
                                      ser_writer *w) {
    if (c == NULL || c->ops == NULL || c->ops->serialize == NULL)
        return -1;
    return c->ops->serialize(c, opt, w);
}

/**
 * Create a component by deserializing through the selected ops.
 * @param ops Component ops table providing the factory callback.
 * @param opt Optimizer used to decode and allocate parameter-group states.
 * @param r Reader positioned after the component type name.
 * @return New loaded component on success, NULL on invalid ops or parse failure.
 */
static inline component *component_deserialize(const component_ops *ops,
                                               optimizer *opt, ser_reader *r) {
    if (ops == NULL || ops->deserialize == NULL)
        return NULL;
    return ops->deserialize(opt, r);
}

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
