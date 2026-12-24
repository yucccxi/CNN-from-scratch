#include <stdio.h>
#include <stdlib.h>

#include "model.h"
#include "tools/log.h"

static void shape_to_string(const component_shape *shape, char *buf, size_t cap) {
    if (cap == 0) return;
    size_t pos = 0;
    int n = snprintf(buf, cap, "[");
    if (n < 0) { buf[0] = '\0'; return; }
    pos = ((size_t)n < cap) ? (size_t)n : cap - 1;

    for (size_t i = 0; i < shape->rank && pos + 1 < cap; i++) {
        n = snprintf(buf + pos, cap - pos, "%s%zu", i ? "x" : "", shape->dims[i]);
        if (n < 0) break;
        pos += (size_t)n;
        if (pos >= cap) {
            pos = cap - 1;
            break;
        }
    }
    snprintf(buf + pos, cap - pos, "]");
}

static int shape_compatible(const component_shape *prev_out, const component_shape *next_in) {
    if (prev_out->count != next_in->count)
        return 0;
    // a rank-1 input is a flat vector and accepts any previous layout
    if (next_in->rank == 1)
        return 1;
    if (prev_out->rank != next_in->rank)
        return 0;
    for (size_t i = 0; i < next_in->rank; i++) {
        if (prev_out->dims[i] != next_in->dims[i])
            return 0;
    }
    return 1;
}

model *model_create(optimizer *opt, loss_fn loss_func, loss_grad_fn loss_grad_func) {
    if (opt == NULL || loss_func == NULL || loss_grad_func == NULL)
        return NULL;

    model *m = calloc(1, sizeof(model));
    m->opt = opt;
    m->loss_func = loss_func;
    m->loss_grad_func = loss_grad_func;
    return m;
}

int model_add_component(model *m, component *c) {
    if (m == NULL || c == NULL || c->ops == NULL) {
        LOG_ERROR("model_add_component: null argument");
        return -1;
    }

    const char *name = (c->ops->name != NULL) ? c->ops->name : "unknown";

    if (m->tail != NULL && !shape_compatible(&m->tail->output_shape, &c->input_shape)) {
        char prev_buf[64];
        char in_buf[64];
        shape_to_string(&m->tail->output_shape, prev_buf, sizeof(prev_buf));
        shape_to_string(&c->input_shape, in_buf, sizeof(in_buf));
        LOG_ERROR("component '%s': input shape %s does not match previous output shape %s",
                  name, in_buf, prev_buf);
        return -1;
    }

    size_t param_group_count = component_param_group_count(c);
    if (param_group_count > 0) {
        c->opt_states = calloc(param_group_count, sizeof(void *));
        if (c->opt_states == NULL) {
            LOG_ERROR("component '%s': failed to allocate optimizer states", name);
            return -1;
        }
    }
    c->opt_state_count = param_group_count;

    float *output_grad = calloc(c->output_shape.count, sizeof(float));
    if (output_grad == NULL) {
        LOG_ERROR("component '%s': failed to allocate output gradient buffer", name);
        free(c->opt_states);
        c->opt_states = NULL;
        c->opt_state_count = 0;
        return -1;
    }

    free(m->output_grad);
    m->output_grad = output_grad;

    c->prev = m->tail;
    c->next = NULL;
    if (m->tail != NULL) {
        m->tail->next = c;
    } else {
        m->head = c;
    }
    m->tail = c;

    char in_buf[64];
    char out_buf[64];
    shape_to_string(&c->input_shape, in_buf, sizeof(in_buf));
    shape_to_string(&c->output_shape, out_buf, sizeof(out_buf));
    LOG_INFO("added component '%s': %s -> %s (%zu parameter groups)",
             name, in_buf, out_buf, param_group_count);
    return 0;
}

float model_loss(model *m, const float *label) {
    if (m == NULL || m->tail == NULL)
        return 0.0f;
    component *tail = m->tail;
    return m->loss_func(component_get_output(tail), label, tail->output_shape.count);
}

void model_input(model *m, const float *input) {
    if (m == NULL || m->head == NULL)
        return;
    component_set_input(m->head, input);
}

void model_forward_propagate(model *m) {
    if (m == NULL)
        return;

    for (component *c = m->head; c != NULL; c = c->next) {
        if (c->prev != NULL) {
            const float *input = component_get_output(c->prev);
            component_set_input(c, input);
        }
        component_forward(c);
    }
}

void model_back_propagate(model *m, const float *label) {
    if (m == NULL || m->tail == NULL)
        return;

    for (component *c = m->tail; c != NULL; c = c->prev) {
        if (c == m->tail) {
            const float *output = component_get_output(c);
            m->loss_grad_func(output, label, m->output_grad, c->output_shape.count);
            component_set_output_grad(c, m->output_grad);
        } else {
            const float *grad = component_get_input_grad(c->next);
            component_set_output_grad(c, grad);
        }
        component_backward(c);
    }
}

void model_step(model *m) {
    if (m == NULL || m->opt == NULL)
        return;

    for (component *c = m->head; c != NULL; c = c->next) {
        for (size_t i = 0; i < c->opt_state_count; i++) {
            component_param param = component_get_param(c, i);
            optimizer_update(m->opt, param.value, param.grad, param.count,
                             &c->opt_states[i]);
        }
    }
}

void model_free(model *m) {
    if (m == NULL)
        return;

    component *c = m->head;
    while (c != NULL) {
        component *next = c->next;
        for (size_t i = 0; i < c->opt_state_count; i++) {
            optimizer_free_state(m->opt, c->opt_states[i]);
        }
        component_free(c);
        c = next;
    }
    free(m->output_grad);
    optimizer_free(m->opt);
    free(m);
}
