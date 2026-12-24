#include <stdlib.h>

#include "comps/component.h"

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

void component_free(component *c) {
    if (c == NULL) return;
    if (c->ops != NULL && c->ops->free_impl != NULL) {
        c->ops->free_impl(c);
    }
    component_shape_free(&c->input_shape);
    component_shape_free(&c->output_shape);
    free(c->opt_states);
    free(c);
}
