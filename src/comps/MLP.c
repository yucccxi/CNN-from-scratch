#include <stdlib.h>
#include <assert.h>

#include "comps/MLP.h"
#include "imath.h"

MLP *MLP_create(size_t input_size, size_t layer_count, 
                    const MLP_layer_param **layer_param, 
                    MLP_loss_fn loss_fn, 
                    MLP_loss_grad_fn loss_grad_fn) {
    MLP *mlp = calloc(1, sizeof(MLP));

    mlp->layer_count = layer_count;

    MLP_layer *head = calloc(1, sizeof(MLP_layer));
    MLP_layer *tail = head;

    head->count = input_size;
    head->value = calloc(input_size, sizeof(float));
    head->activated = calloc(input_size, sizeof(float));
    head->value_grad = calloc(input_size, sizeof(float));
    head->activate = identity_activate;
    head->activate_grad = identity_grad;

    for (size_t i = 0; i < layer_count; i++) {
        MLP_layer *cur = calloc(1, sizeof(MLP_layer));
        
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

    mlp->head = head;
    mlp->tail = tail;

    mlp->loss_fn = loss_fn;
    mlp->loss_grad_fn = loss_grad_fn;
    
    return mlp;
}

void MLP_input(MLP *mlp, const float *input) {
    for (size_t i = 0; i < mlp->head->count; i++) {
        mlp->head->value[i] = input[i];
    }
}

void MLP_forward_propagate(MLP *mlp) {
    MLP_layer *cur = mlp->head;
    cur->activate(cur->value, cur->activated, cur->count);
    while (cur != mlp->tail) {
        MLP_layer *next = cur->next;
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

void MLP_back_propagate(MLP *mlp, const float *label) {
    MLP_layer *cur = mlp->tail;

    mlp->loss_grad_fn(cur->activated, label, cur->value_grad, cur->count);

    while (cur != mlp->head) {
        cur->activate_grad(cur->value, cur->activated, cur->value_grad, cur->count);

        MLP_layer *prev = cur->prev;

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

void MLP_sgd_step(MLP *mlp, float learning_rate) {
    for (MLP_layer *l = mlp->head->next; l != NULL; l = l->next) {
        size_t weight_count = l->count * l->prev->count;
        for (size_t i = 0; i < weight_count; i++)
            l->weight[i] -= learning_rate * l->weight_grad[i];
        for (size_t i = 0; i < l->count; i++)
            l->bias[i] -= learning_rate * l->bias_grad[i];
    }
}

void MLP_layer_free(MLP_layer *layer) {
    if (layer->bias)        free(layer->bias);
    if (layer->value)       free(layer->value);
    if (layer->weight)      free(layer->weight);
    if (layer->activated)   free(layer->activated);
    if (layer->value_grad)  free(layer->value_grad);
    if (layer->bias_grad)   free(layer->bias_grad);
    if (layer->weight_grad) free(layer->weight_grad);
    free(layer);
}

void MLP_free(MLP *mlp) {
    MLP_layer *cur = mlp->head;
    while (cur != NULL) {
        MLP_layer *next = cur->next;
        MLP_layer_free(cur);
        cur = next;
    }
    free(mlp);
}