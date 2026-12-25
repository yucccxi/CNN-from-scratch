#include <stdlib.h>
#include <assert.h>

#include "components/mlp.h"

#include "imath.h"

extern const component_ops mlp_component_ops;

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

static const char *mlp_component_name(const component *c) {
    (void)c;
    return "mlp";
}

static int mlp_write_shape(ser_writer *w, const component_shape *shape) {
    if (shape->rank > UINT32_MAX) return -1;
    if (ser_write_u32(w, (uint32_t)shape->rank) != 0) return -1;
    for (size_t i = 0; i < shape->rank; i++) {
        if (shape->dims[i] > UINT32_MAX) return -1;
        if (ser_write_u32(w, (uint32_t)shape->dims[i]) != 0) return -1;
    }
    return 0;
}

/**
 * Read a serialized shape and verify that it matches the expected shape.
 *
 * @param r Reader positioned at the serialized shape.
 * @param expected Component shape that the file must match.
 * @return 0 on success, -1 on truncated data or rank/dimension mismatch.
 *
 * @note The serialized shape is redundant for mlp because the input size and
 *       output size can be derived from the layer config. It is kept for
 *       consistency checking and to keep the component block layout uniform
 *       with other components.
 */
static int mlp_read_shape_check(ser_reader *r, const component_shape *expected) {
    uint32_t rank;
    if (ser_read_u32(r, &rank) != 0) return -1;
    if ((size_t)rank != expected->rank) return -1;
    for (size_t i = 0; i < expected->rank; i++) {
        uint32_t dim;
        if (ser_read_u32(r, &dim) != 0) return -1;
        if (expected->dims[i] != (size_t)dim) return -1;
    }
    return 0;
}

static int mlp_write_param_group(ser_writer *w, const float *values,
                                 size_t count, const void *state,
                                 const optimizer *opt) {
    if (count > UINT32_MAX) return -1;
    if (ser_write_u32(w, (uint32_t)count) != 0) return -1;
    if (ser_write_f32_array(w, values, count) != 0) return -1;

    if (state == NULL) {
        return ser_write_u8(w, 0);
    }

    ser_writer state_w;
    ser_writer_init(&state_w);
    if (optimizer_serialize_state(opt, state, count, &state_w) != 0) {
        ser_writer_free(&state_w);
        return -1;
    }
    if (state_w.size > UINT32_MAX) {
        ser_writer_free(&state_w);
        return -1;
    }

    int failed = 0;
    if (ser_write_u8(w, 1) != 0) failed = 1;
    if (!failed && ser_write_u32(w, (uint32_t)state_w.size) != 0) failed = 1;
    if (!failed && ser_write_bytes(w, state_w.data, state_w.size) != 0) failed = 1;
    ser_writer_free(&state_w);
    return failed ? -1 : 0;
}

static int mlp_read_param_group(ser_reader *r, optimizer *opt, float *values,
                                size_t expected_count, void **state_slot) {
    uint32_t count_u32;
    if (ser_read_u32(r, &count_u32) != 0) return -1;
    if ((size_t)count_u32 != expected_count) return -1;
    if (ser_read_f32_array(r, values, expected_count) != 0) return -1;

    unsigned char has_state;
    if (ser_read_u8(r, &has_state) != 0) return -1;
    if (has_state != 0 && has_state != 1) return -1;
    if (has_state == 0) return 0;

    uint32_t state_size;
    if (ser_read_u32(r, &state_size) != 0) return -1;

    ser_reader state_r;
    if (ser_reader_slice(r, state_size, &state_r) != 0) return -1;

    void *state = NULL;
    if (optimizer_deserialize_state(opt, &state, expected_count, &state_r) != 0) {
        if (state != NULL) optimizer_free_state(opt, state);
        return -1;
    }
    if (state == NULL || ser_reader_remaining(&state_r) != 0) {
        if (state != NULL) optimizer_free_state(opt, state);
        return -1;
    }
    *state_slot = state;
    return 0;
}

static int mlp_component_serialize(const component *c, const optimizer *opt,
                                   ser_writer *w) {
    const mlp *net = (const mlp *)c->impl;
    if (net->head == NULL) return -1;
    if (net->head->count > UINT32_MAX || net->layer_count > UINT32_MAX)
        return -1;

    const char *type_name = component_name(c);
    if (type_name == NULL) return -1;
    if (ser_write_string(w, type_name) != 0) return -1;
    if (ser_write_u32(w, (uint32_t)net->head->count) != 0) return -1;
    if (ser_write_u32(w, (uint32_t)net->layer_count) != 0) return -1;

    const mlp_layer *layer = net->head->next;
    for (size_t i = 0; i < net->layer_count; i++) {
        if (layer == NULL) return -1;
        if (layer->count > UINT32_MAX) return -1;
        const char *act_name = activate_name(layer->activate, layer->activate_grad);
        if (act_name == NULL) return -1;
        if (ser_write_u32(w, (uint32_t)layer->count) != 0) return -1;
        if (ser_write_string(w, act_name) != 0) return -1;
        layer = layer->next;
    }
    if (layer != NULL) return -1;

    if (mlp_write_shape(w, &c->input_shape) != 0) return -1;
    if (mlp_write_shape(w, &c->output_shape) != 0) return -1;

    size_t group_count = 2 * net->layer_count;
    if (group_count > UINT32_MAX) return -1;
    if (c->opt_states == NULL || c->opt_state_count != group_count) return -1;
    if (ser_write_u32(w, (uint32_t)group_count) != 0) return -1;

    layer = net->head->next;
    for (size_t i = 0; i < net->layer_count; i++) {
        if (layer == NULL) return -1;
        size_t weight_count;
        if (__builtin_mul_overflow(layer->count, layer->prev->count, &weight_count))
            return -1;
        if (mlp_write_param_group(w, layer->weight, weight_count,
                                  c->opt_states[2 * i], opt) != 0) {
            return -1;
        }
        if (mlp_write_param_group(w, layer->bias, layer->count,
                                  c->opt_states[2 * i + 1], opt) != 0) {
            return -1;
        }
        layer = layer->next;
    }
    return (layer == NULL) ? 0 : -1;
}

static component *mlp_component_deserialize(optimizer *opt, ser_reader *r) {
    uint32_t input_size_u32, layer_count_u32;
    if (ser_read_u32(r, &input_size_u32) != 0) return NULL;
    if (ser_read_u32(r, &layer_count_u32) != 0) return NULL;
    if (input_size_u32 == 0 || layer_count_u32 == 0) return NULL;

    size_t input_size = (size_t)input_size_u32;
    size_t layer_count = (size_t)layer_count_u32;
    if (layer_count > SIZE_MAX / sizeof(mlp_layer_param) ||
        layer_count > SIZE_MAX / 2) {
        return NULL;
    }

    mlp_layer_param *params = calloc(layer_count, sizeof(mlp_layer_param));
    const mlp_layer_param **ptrs =
        calloc(layer_count, sizeof(const mlp_layer_param *));
    if (params == NULL || ptrs == NULL) {
        free(params);
        free(ptrs);
        return NULL;
    }

    size_t total_floats = 0;
    size_t prev_count = input_size;
    size_t parsed = 0;
    for (; parsed < layer_count; parsed++) {
        uint32_t count_u32;
        char act_name[64];
        if (ser_read_u32(r, &count_u32) != 0 ||
            ser_read_string(r, act_name, sizeof(act_name)) != 0) {
            break;
        }
        if (count_u32 == 0) break;

        activate_fn act;
        activate_grad_fn act_grad;
        if (activate_lookup(act_name, &act, &act_grad) != 0) break;

        size_t count = (size_t)count_u32;
        params[parsed].count = count;
        params[parsed].activate = act;
        params[parsed].activate_grad = act_grad;
        ptrs[parsed] = &params[parsed];

        size_t weight_count;
        if (__builtin_mul_overflow(count, prev_count, &weight_count)) break;
        if (total_floats > SIZE_MAX - weight_count) break;
        total_floats += weight_count;
        if (total_floats > SIZE_MAX - count) break;
        total_floats += count;
        prev_count = count;
    }

    if (parsed != layer_count || total_floats > ser_reader_remaining(r) / 4) {
        free(params);
        free(ptrs);
        return NULL;
    }

    mlp *net = mlp_create(input_size, layer_count, ptrs);
    free(ptrs);
    free(params);
    if (net == NULL) return NULL;

    size_t in_dims[1] = { net->head->count };
    size_t out_dims[1] = { net->tail->count };
    component_shape in_shape = component_shape_create(1, in_dims);
    component_shape out_shape = component_shape_create(1, out_dims);
    component *c = component_create(&mlp_component_ops, net, &in_shape, &out_shape);
    component_shape_free(&in_shape);
    component_shape_free(&out_shape);
    if (c == NULL) {
        mlp_free(net);
        return NULL;
    }

    if (mlp_read_shape_check(r, &c->input_shape) != 0 ||
        mlp_read_shape_check(r, &c->output_shape) != 0) {
        component_free(c, opt);
        return NULL;
    }

    uint32_t group_count_u32;
    size_t group_count = 2 * layer_count;
    if (ser_read_u32(r, &group_count_u32) != 0 ||
        (size_t)group_count_u32 != group_count) {
        component_free(c, opt);
        return NULL;
    }

    c->opt_states = calloc(group_count, sizeof(void *));
    if (c->opt_states == NULL) {
        component_free(c, opt);
        return NULL;
    }
    c->opt_state_count = group_count;

    const mlp_layer *layer = net->head->next;
    for (size_t i = 0; i < layer_count; i++) {
        if (layer == NULL) goto fail;
        size_t weight_count;
        if (__builtin_mul_overflow(layer->count, layer->prev->count, &weight_count))
            goto fail;
        if (mlp_read_param_group(r, opt, layer->weight, weight_count,
                                 &c->opt_states[2 * i]) != 0) {
            goto fail;
        }
        if (mlp_read_param_group(r, opt, layer->bias, layer->count,
                                 &c->opt_states[2 * i + 1]) != 0) {
            goto fail;
        }
        layer = layer->next;
    }
    if (layer != NULL) goto fail;
    return c;

fail:
    component_free(c, opt);
    return NULL;
}

static void mlp_component_free_impl(component *c) {
    mlp_free(c->impl);
}

const component_ops mlp_component_ops = {
    .name = mlp_component_name,
    .set_input = mlp_component_set_input,
    .forward = mlp_component_forward,
    .get_output = mlp_component_get_output,
    .set_output_grad = mlp_component_set_output_grad,
    .backward = mlp_component_backward,
    .get_input_grad = mlp_component_get_input_grad,
    .param_group_count = mlp_component_param_group_count,
    .get_param = mlp_component_get_param,
    .serialize = mlp_component_serialize,
    .deserialize = mlp_component_deserialize,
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