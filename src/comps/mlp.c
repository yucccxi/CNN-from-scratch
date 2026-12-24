#include <stdlib.h>
#include <assert.h>

#include "comps/mlp.h"

#include "imath.h"

mlp *mlp_create(size_t input_size, size_t layer_count,
                    const mlp_layer_param **layer_param) {
    mlp *net = calloc(1, sizeof(mlp));

    net->layer_count = layer_count;

    mlp_layer *head = calloc(1, sizeof(mlp_layer));
    mlp_layer *tail = head;

    head->count = input_size;
    head->value = calloc(input_size, sizeof(float));
    head->activated = calloc(input_size, sizeof(float));
    head->value_grad = calloc(input_size, sizeof(float));
    head->activate = identity_activate;
    head->activate_grad = identity_grad;

    for (size_t i = 0; i < layer_count; i++) {
        mlp_layer *cur = calloc(1, sizeof(mlp_layer));
        
        cur->prev = tail;
        tail->next = cur;

        cur->count = layer_param[i]->count;

        cur->weight      = calloc(layer_param[i]->count * tail->count, sizeof(float));
        cur->weight_grad = calloc(layer_param[i]->count * tail->count, sizeof(float));
        cur->bias        = calloc(layer_param[i]->count,               sizeof(float));
        cur->bias_grad   = calloc(layer_param[i]->count,               sizeof(float));
        cur->value       = calloc(layer_param[i]->count,               sizeof(float));
        cur->activated   = calloc(layer_param[i]->count,               sizeof(float));
        cur->value_grad  = calloc(layer_param[i]->count,               sizeof(float));
        
        cur->activate = layer_param[i]->activate;
        cur->activate_grad = layer_param[i]->activate_grad;

        for (size_t j = 0; j < layer_param[i]->count * tail->count; j++) {
            cur->weight[j] = he_init(tail->count);
        }

        tail = cur;
    }

    net->head = head;
    net->tail = tail;

    
    return net;
}

void mlp_input(mlp *net, const float *input) {
    for (size_t i = 0; i < net->head->count; i++) {
        net->head->value[i] = input[i];
    }
}

void mlp_forward_propagate(mlp *net) {
    mlp_layer *cur = net->head;
    cur->activate(cur->value, cur->activated, cur->count);
    while (cur != net->tail) {
        mlp_layer *next = cur->next;
        size_t count  = cur->count;
        size_t ncount = next->count;
        for (size_t i = 0; i < ncount; i++) {
            float val = 0;
            for (size_t j = 0; j < count; j++) {
                val += next->weight[i * count + j] * cur->activated[j];
            }
            val += next->bias[i];
            next->value[i] = val;
        }
        next->activate(next->value, next->activated, next->count);
        cur = next;
    }
}

void mlp_back_propagate(mlp *net) {
    mlp_layer *cur = net->tail;

    while (cur != net->head) {
        cur->activate_grad(cur->value, cur->activated, cur->value_grad, cur->count);

        mlp_layer *prev = cur->prev;

        for (size_t i = 0; i < cur->count; i++) {
            cur->bias_grad[i] = cur->value_grad[i];
            for (size_t j = 0; j < prev->count; j++) {
                cur->weight_grad[i * prev->count + j] =
                    cur->value_grad[i] * prev->activated[j];
            }
        }

        for (size_t j = 0; j < prev->count; j++) {
            float sum = 0.0f;
            for (size_t i = 0; i < cur->count; i++) {
                sum += cur->weight[i * prev->count + j] * cur->value_grad[i];
            }
            prev->value_grad[j] = sum;
        }

        cur = prev;
    }

    cur->activate_grad(cur->value, cur->activated, cur->value_grad, cur->count);
}

void mlp_layer_free(mlp_layer *layer) {
    if (layer->bias)        free(layer->bias);
    if (layer->value)       free(layer->value);
    if (layer->weight)      free(layer->weight);
    if (layer->activated)   free(layer->activated);
    if (layer->value_grad)  free(layer->value_grad);
    if (layer->bias_grad)   free(layer->bias_grad);
    if (layer->weight_grad) free(layer->weight_grad);
    free(layer);
}

void mlp_free(mlp *net) {
    mlp_layer *cur = net->head;
    while (cur != NULL) {
        mlp_layer *next = cur->next;
        mlp_layer_free(cur);
        cur = next;
    }
    free(net);
}

static void mlp_component_set_input(component *c, const float *input) {
    mlp *net = c->impl;
    mlp_input(net, input);
}

static void mlp_component_forward(component *c) {
    mlp *net = c->impl;
    mlp_forward_propagate(net);
}

static const float *mlp_component_get_output(component *c) {
    mlp *net = c->impl;
    return net->tail->activated;
}

static void mlp_component_set_output_grad(component *c, const float *grad) {
    mlp *net = c->impl;
    for (size_t i = 0; i < net->tail->count; i++) {
        net->tail->value_grad[i] = grad[i];
    }
}

static void mlp_component_backward(component *c) {
    mlp *net = c->impl;
    mlp_back_propagate(net);
}

static const float *mlp_component_get_input_grad(component *c) {
    mlp *net = c->impl;
    return net->head->value_grad;
}

static size_t mlp_component_param_group_count(component *c) {
    mlp *net = c->impl;
    return 2 * net->layer_count;
}

static component_param mlp_component_get_param(component *c, size_t index) {
    mlp *net = c->impl;

    size_t layer_index = index / 2;
    size_t is_bias = index % 2;

    mlp_layer *l = net->head->next;
    for (size_t i = 0; i < layer_index; i++) {
        l = l->next;
    }

    component_param param;
    if (is_bias) {
        param.value = l->bias;
        param.grad = l->bias_grad;
        param.count = l->count;
    } else {
        param.value = l->weight;
        param.grad = l->weight_grad;
        param.count = l->count * l->prev->count;
    }
    return param;
}

static void mlp_component_free_impl(component *c) {
    mlp_free(c->impl);
}

static const component_ops mlp_component_ops = {
    .name = "mlp",
    .set_input = mlp_component_set_input,
    .forward = mlp_component_forward,
    .get_output = mlp_component_get_output,
    .set_output_grad = mlp_component_set_output_grad,
    .backward = mlp_component_backward,
    .get_input_grad = mlp_component_get_input_grad,
    .param_group_count = mlp_component_param_group_count,
    .get_param = mlp_component_get_param,
    .free_impl = mlp_component_free_impl,
};

component *mlp_component_create(mlp *net) {
    if (net == NULL)
        return NULL;

    size_t in_dims[1] = { net->head->count };
    size_t out_dims[1] = { net->tail->count };

    component_shape in_shape = component_shape_create(1, in_dims);
    component_shape out_shape = component_shape_create(1, out_dims);

    component *c = component_create(&mlp_component_ops, net, &in_shape, &out_shape);
    component_shape_free(&in_shape);
    component_shape_free(&out_shape);
    return c;
}