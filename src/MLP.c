#include <stdlib.h>
#include <assert.h>

#include "MLP.h"
#include "imath.h"

MLP *MLP_create(size_t input_size, size_t layer_count, 
                    const MLP_layer_param **layer_param, 
                    MLP_loss_fn loss_fn, 
                    MLP_loss_grad_fn loss_grad_fn,
                    float learning_rate) {
    MLP *mlp = calloc(1, sizeof(MLP));

    mlp->learning_rate = learning_rate;

    mlp->layer_count = layer_count;

    MLP_layer *head = calloc(1, sizeof(MLP_layer));
    MLP_layer *tail = head;

    head->count = input_size;
    head->value = calloc(input_size, sizeof(float));
    head->activated = calloc(input_size, sizeof(float));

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
        
        cur->activate_fn = layer_param[i]->activate_fn;
        cur->activate_grad_fn = layer_param[i]->activate_grad_fn;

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
        mlp->head->activated[i] = input[i];
    }
}

void MLP_forward_propagate(MLP *mlp) {
    MLP_layer *cur = mlp->head;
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
        next->activate_fn(next->value, next->activated, next->count);
        cur = next;
    }
}

void MLP_back_propagate(MLP *mlp, const float *label) {
    size_t max_count = mlp->head->count;
    for (MLP_layer *l = mlp->head->next; l != NULL; l = l->next) {
        if (l->count > max_count)
            max_count = l->count;
    }

    float *grad = malloc(max_count * sizeof(float));
    float *prev_grad = malloc(max_count * sizeof(float));

    MLP_layer *cur = mlp->tail;

    mlp->loss_grad_fn(cur->activated, label, grad, cur->count);

    while (cur->prev != NULL) {
        cur->activate_grad_fn(cur->value, cur->activated, grad, cur->count);

        MLP_layer *prev = cur->prev;

        for (size_t i = 0; i < cur->count; i++) {
            cur->bias_grad[i] = grad[i];
            for (size_t j = 0; j < prev->count; j++) {
                cur->weight_grad[i * prev->count + j] =
                    grad[i] * prev->activated[j];
            }
        }

        if (prev->weight == NULL) break;

        for (size_t j = 0; j < prev->count; j++) {
            float sum = 0.0f;
            for (size_t i = 0; i < cur->count; i++) {
                sum += cur->weight[i * prev->count + j] * grad[i];
            }
            prev_grad[j] = sum;
        }

        float *tmp = grad;
        grad = prev_grad;
        prev_grad = tmp;
        cur = prev;
    }

    free(grad);
    free(prev_grad);
}

void MLP_sgd_step(MLP *mlp) {
    float lr = mlp->learning_rate;
    for (MLP_layer *l = mlp->head->next; l != NULL; l = l->next) {
        size_t weight_count = l->count * l->prev->count;
        for (size_t i = 0; i < weight_count; i++)
            l->weight[i] -= lr * l->weight_grad[i];
        for (size_t i = 0; i < l->count; i++)
            l->bias[i] -= lr * l->bias_grad[i];
    }
}

void MLP_layer_free(MLP_layer *layer) {
    if (layer->bias)        free(layer->bias);
    if (layer->value)       free(layer->value);
    if (layer->weight)      free(layer->weight);
    if (layer->activated)   free(layer->activated);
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