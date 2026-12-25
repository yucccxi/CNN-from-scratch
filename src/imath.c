#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "imath.h"

float rand_uniform(void) {
    return ((float)rand() + 1.0f) / ((float)RAND_MAX + 2.0f);
}

float rand_normal(void) {
    float u1 = rand_uniform();
    float u2 = rand_uniform();
    return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * PI * u2);
}

float he_init(size_t fan_in) {
    return rand_normal() * sqrtf(2.0f / fan_in);
}

float cross_entropy_loss(const float *output, const float *label, size_t n) {
    float loss = 0.0f;
    for (size_t i = 0; i < n; i++) {
        if (label[i] != 0.0f) {
            float p = output[i];
            if (p < IMATH_EPS) {
                p = IMATH_EPS;
            }
            loss -= label[i] * logf(p);
        }
    }
    return loss;
}

void cross_entropy_grad(const float *output, const float *label,
                        float *delta, size_t n) {
    for (size_t i = 0; i < n; i++) {
        float p = output[i];
        if (p < IMATH_EPS) {
            p = IMATH_EPS;
        }
        delta[i] = -label[i] / p;
    }
}

float binary_cross_entropy_loss(const float *output, const float *label, size_t n) {
    float loss = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float p = output[i];
        if (p < IMATH_EPS) p = IMATH_EPS;
        if (p > 1.0f - IMATH_EPS) p = 1.0f - IMATH_EPS;
        loss -= label[i] * logf(p) + (1.0f - label[i]) * logf(1.0f - p);
    }
    return loss;
}

void binary_cross_entropy_grad(const float *output, const float *label,
                               float *delta, size_t n) {
    for (size_t i = 0; i < n; i++) {
        float p = output[i];
        if (p < IMATH_EPS) p = IMATH_EPS;
        if (p > 1.0f - IMATH_EPS) p = 1.0f - IMATH_EPS;
        delta[i] = -label[i] / p + (1.0f - label[i]) / (1.0f - p);
    }
}

float mean_squared_error_loss(const float *output, const float *label, size_t n) {
    if (n == 0) return 0.0f;
    float loss = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = output[i] - label[i];
        loss += d * d;
    }
    return loss / (float)n;
}

void mean_squared_error_grad(const float *output, const float *label,
                             float *delta, size_t n) {
    if (n == 0) return;
    float scale = 2.0f / (float)n;
    for (size_t i = 0; i < n; i++) {
        delta[i] = scale * (output[i] - label[i]);
    }
}

float mean_absolute_error_loss(const float *output, const float *label, size_t n) {
    if (n == 0) return 0.0f;
    float loss = 0.0f;
    for (size_t i = 0; i < n; i++) {
        loss += fabsf(output[i] - label[i]);
    }
    return loss / (float)n;
}

void mean_absolute_error_grad(const float *output, const float *label,
                              float *delta, size_t n) {
    if (n == 0) return;
    float inv_n = 1.0f / (float)n;
    for (size_t i = 0; i < n; i++) {
        float d = output[i] - label[i];
        if (d > 0.0f) {
            delta[i] = inv_n;
        } else if (d < 0.0f) {
            delta[i] = -inv_n;
        } else {
            delta[i] = 0.0f;
        }
    }
}

typedef struct loss_entry {
    const char *name;
    loss_fn loss;
    loss_grad_fn loss_grad;
} loss_entry;

static const loss_entry loss_table[] = {
    { "cross_entropy",         cross_entropy_loss,         cross_entropy_grad         },
    { "binary_cross_entropy",  binary_cross_entropy_loss,  binary_cross_entropy_grad  },
    { "mean_squared_error",    mean_squared_error_loss,    mean_squared_error_grad    },
    { "mean_absolute_error",   mean_absolute_error_loss,   mean_absolute_error_grad   },
};

const char *loss_name(loss_fn loss, loss_grad_fn loss_grad) {
    size_t count = sizeof(loss_table) / sizeof(loss_table[0]);
    for (size_t i = 0; i < count; i++) {
        if (loss_table[i].loss == loss &&
            loss_table[i].loss_grad == loss_grad) {
            return loss_table[i].name;
        }
    }
    return NULL;
}

int loss_lookup(const char *name, loss_fn *loss, loss_grad_fn *loss_grad) {
    if (name == NULL || loss == NULL || loss_grad == NULL)
        return -1;
    size_t count = sizeof(loss_table) / sizeof(loss_table[0]);
    for (size_t i = 0; i < count; i++) {
        if (strcmp(loss_table[i].name, name) == 0) {
            *loss = loss_table[i].loss;
            *loss_grad = loss_table[i].loss_grad;
            return 0;
        }
    }
    return -1;
}
