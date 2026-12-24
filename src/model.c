#include <stdlib.h>

#include "model.h"

static void pool_from_conv(pool *p, conv_base *conv) {
    size_t channel_size = conv->channel_height * conv->channel_width;
    for (size_t c = 0; c < conv->kernel_count; c++) {
        pool_input(p, c, conv->activated + c * channel_size);
    }
}

static void conv_from_pool(conv_base *conv, pool *p) {
    size_t channel_size = p->output_height * p->output_width;
    for (size_t c = 0; c < conv->channel_count; c++) {
        conv_base_input(conv, c, p->output + c * channel_size);
    }
}

model *model_create(conv_base *conv1, pool *pool1,
                    conv_base *conv2, pool *pool2,
                    MLP *mlp, float learning_rate) {
    if (conv1 == NULL || pool1 == NULL || conv2 == NULL || pool2 == NULL || mlp == NULL)
        return NULL;

    size_t conv1_out = conv1->kernel_count * conv1->channel_height * conv1->channel_width;
    size_t pool1_in  = pool1->channel_count * pool1->channel_height * pool1->channel_width;
    size_t pool1_out = pool1->channel_count * pool1->output_height * pool1->output_width;
    size_t conv2_in  = conv2->channel_count * conv2->channel_height * conv2->channel_width;
    size_t conv2_out = conv2->kernel_count * conv2->channel_height * conv2->channel_width;
    size_t pool2_in  = pool2->channel_count * pool2->channel_height * pool2->channel_width;
    size_t pool2_out = pool2->channel_count * pool2->output_height * pool2->output_width;

    if (conv1_out != pool1_in)
        return NULL;
    if (pool1_out != conv2_in)
        return NULL;
    if (conv2_out != pool2_in)
        return NULL;
    if (pool2_out != mlp->head->count)
        return NULL;

    model *m = calloc(1, sizeof(model));
    m->conv1 = conv1;
    m->pool1 = pool1;
    m->conv2 = conv2;
    m->pool2 = pool2;
    m->mlp = mlp;
    m->learning_rate = learning_rate;
    return m;
}

void model_input(model *m, const float *input) {
    conv_base *conv = m->conv1;
    size_t channel_size = conv->channel_height * conv->channel_width;
    for (size_t c = 0; c < conv->channel_count; c++) {
        conv_base_input(conv, c, input + c * channel_size);
    }
}

void model_forward_propagate(model *m) {
    conv_base_forward_propagate(m->conv1);
    pool_from_conv(m->pool1, m->conv1);
    pool_forward_propagate(m->pool1);

    conv_from_pool(m->conv2, m->pool1);
    conv_base_forward_propagate(m->conv2);
    pool_from_conv(m->pool2, m->conv2);
    pool_forward_propagate(m->pool2);

    MLP_input(m->mlp, m->pool2->output);
    MLP_forward_propagate(m->mlp);
}

void model_back_propagate(model *m, const float *label) {
    MLP_back_propagate(m->mlp, label);

    pool_fill_output_grad(m->pool2, m->mlp->head->value_grad);
    pool_back_propagate(m->pool2);
    conv_base_fill_activated_grad(m->conv2, m->pool2->input_grad);
    conv_base_back_propagate(m->conv2);

    pool_fill_output_grad(m->pool1, m->conv2->input_grad);
    pool_back_propagate(m->pool1);
    conv_base_fill_activated_grad(m->conv1, m->pool1->input_grad);
    conv_base_back_propagate(m->conv1);
}

void model_sgd_step(model *m) {
    float lr = m->learning_rate;
    MLP_sgd_step(m->mlp, lr);
    conv_base_sgd_step(m->conv1, lr);
    conv_base_sgd_step(m->conv2, lr);
}

void model_free(model *m) {
    if (m == NULL) return;
    pool_free(m->pool2);
    conv_base_free(m->conv2);
    pool_free(m->pool1);
    conv_base_free(m->conv1);
    MLP_free(m->mlp);
    free(m);
}
