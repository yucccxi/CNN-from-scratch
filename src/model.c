#include <stdlib.h>

#include "model.h"

model *model_create(MLP *mlp, conv_base *conv, float learning_rate) {
    if (mlp == NULL || conv == NULL)
        return NULL;

    size_t conv_out = conv->kernel_count * conv->channel_height * conv->channel_width;
    if (conv_out != mlp->head->count)
        return NULL;

    model *m = calloc(1, sizeof(model));
    m->mlp = mlp;
    m->conv = conv;
    m->learning_rate = learning_rate;
    return m;
}

void model_input(model *m, const float *input) {
    conv_base *conv = m->conv;
    size_t channel_size = conv->channel_height * conv->channel_width;
    for (size_t c = 0; c < conv->channel_count; c++) {
        conv_base_input(conv, c, input + c * channel_size);
    }
}

void model_forward_propagate(model *m) {
    conv_base_forward_propagate(m->conv);
    MLP_input(m->mlp, m->conv->activated);
    MLP_forward_propagate(m->mlp);
}

void model_back_propagate(model *m, const float *label) {
    MLP_back_propagate(m->mlp, label);
    conv_base_fill_activated_grad(m->conv, m->mlp->head->value_grad);
    conv_base_back_propagate(m->conv);
}

void model_sgd_step(model *m) {
    float lr = m->learning_rate;
    MLP_sgd_step(m->mlp, lr);
    conv_base_sgd_step(m->conv, lr);
}

void model_free(model *m) {
    if (m == NULL) return;
    conv_base_free(m->conv);
    MLP_free(m->mlp);
    free(m);
}
