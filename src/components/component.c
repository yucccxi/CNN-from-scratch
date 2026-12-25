#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "components/component.h"

extern const component_ops conv_component_ops;
extern const component_ops pool_component_ops;
extern const component_ops mlp_component_ops;

typedef struct component_registry_entry {
    const char *name;
    const component_ops *ops;
} component_registry_entry;

static const component_registry_entry component_registry[] = {
    { "conv", &conv_component_ops },
    { "pool", &pool_component_ops },
    { "mlp",  &mlp_component_ops  },
};

const component_ops *component_ops_lookup(const char *name) {
    if (name == NULL) return NULL;
    size_t count = sizeof(component_registry) / sizeof(component_registry[0]);
    for (size_t i = 0; i < count; i++) {
        if (strcmp(component_registry[i].name, name) == 0) {
            return component_registry[i].ops;
        }
    }
    return NULL;
}

component_shape component_shape_create(size_t rank, const size_t *dims) {
    component_shape shape = {0, NULL, 0};

    if (rank == 0) {
        shape.count = 1;
        return shape;
    }
    if (dims == NULL)
        return shape;

    shape.dims = calloc(rank, sizeof(size_t));
    if (shape.dims == NULL)
        return shape;

    shape.rank = rank;
    shape.count = 1;
    for (size_t i = 0; i < rank; i++) {
        shape.dims[i] = dims[i];
        shape.count *= dims[i];
    }
    return shape;
}

component_shape component_shape_clone(const component_shape *shape) {
    component_shape empty = {0, NULL, 0};
    if (shape == NULL)
        return empty;
    return component_shape_create(shape->rank, shape->dims);
}

void component_shape_free(component_shape *shape) {
    if (shape == NULL)
        return;
    free(shape->dims);
    shape->dims = NULL;
    shape->rank = 0;
    shape->count = 0;
}

component *component_create(const component_ops *ops, void *impl,
                            const component_shape *input_shape,
                            const component_shape *output_shape) {
    if (ops == NULL || impl == NULL || input_shape == NULL || output_shape == NULL)
        return NULL;

    component *c = calloc(1, sizeof(component));
    if (c == NULL)
        return NULL;

    c->ops = ops;
    c->impl = impl;
    c->input_shape = component_shape_clone(input_shape);
    c->output_shape = component_shape_clone(output_shape);

    if ((input_shape->rank > 0 && c->input_shape.dims == NULL) ||
        (output_shape->rank > 0 && c->output_shape.dims == NULL)) {
        component_shape_free(&c->input_shape);
        component_shape_free(&c->output_shape);
        free(c);
        return NULL;
    }
    return c;
}

/**
 * Free optimizer state objects owned by a component's state slots and clear
 * the slots. The opt_states array itself is not freed here.
 *
 * @param c Component whose state slots are released; may be NULL.
 * @param opt Optimizer whose free_state callback releases each state object;
 *            must match the optimizer that created the states.
 * @return Nothing.
 *
 * @note Called internally by component_free() before releasing the component.
 */
static void component_release_opt_states(component *c, optimizer *opt) {
    if (c == NULL || c->opt_states == NULL) return;
    for (size_t i = 0; i < c->opt_state_count; i++) {
        if (c->opt_states[i] != NULL) {
            if (opt != NULL) {
                optimizer_free_state(opt, c->opt_states[i]);
            }
            c->opt_states[i] = NULL;
        }
    }
}

void component_free(component *c, optimizer *opt) {
    if (c == NULL) return;
    component_release_opt_states(c, opt);
    if (c->ops != NULL && c->ops->free_impl != NULL) {
        c->ops->free_impl(c);
    }
    component_shape_free(&c->input_shape);
    component_shape_free(&c->output_shape);
    free(c->opt_states);
    free(c);
}
