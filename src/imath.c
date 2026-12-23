#include <math.h>
#include <stdlib.h>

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

static float sigmoid_scalar(float z) {
    if (z >= 0.0f) {
        return 1.0f / (1.0f + expf(-z));
    } else {
        float e = expf(z);
        return e / (1.0f + e);
    }
}

void relu_activate(const float *value, float *activated, size_t n) {
    for (size_t i = 0; i < n; i++) {
        activated[i] = value[i] > 0.0f ? value[i] : 0.0f;
    }
}

void relu_grad(const float *value, const float *activated,
               float *output_grad, size_t n) {
    (void)activated;
    for (size_t i = 0; i < n; i++) {
        if (value[i] <= 0.0f) {
            output_grad[i] = 0.0f;
        }
    }
}

void sigmoid_activate(const float *value, float *activated, size_t n) {
    for (size_t i = 0; i < n; i++) {
        activated[i] = sigmoid_scalar(value[i]);
    }
}

void sigmoid_grad(const float *value, const float *activated,
                  float *output_grad, size_t n) {
    (void)value;
    for (size_t i = 0; i < n; i++) {
        float s = activated[i];
        output_grad[i] *= s * (1.0f - s);
    }
}

void softmax_activate(const float *value, float *activated, size_t n) {
    if (n == 0) {
        return;
    }

    float m = value[0];
    for (size_t i = 1; i < n; i++) {
        if (value[i] > m) {
            m = value[i];
        }
    }

    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float e = expf(value[i] - m);
        activated[i] = e;
        sum += e;
    }

    for (size_t i = 0; i < n; i++) {
        activated[i] /= sum;
    }

    float total = 0.0f;
    for (size_t i = 0; i < n; i++) {
        if (activated[i] < IMATH_EPS) {
            activated[i] = IMATH_EPS;
        }
        total += activated[i];
    }
    for (size_t i = 0; i < n; i++) {
        activated[i] /= total;
    }
}

void softmax_grad(const float *value, const float *activated,
                  float *output_grad, size_t n) {
    (void)value;
    float dot = 0.0f;
    for (size_t i = 0; i < n; i++) {
        dot += activated[i] * output_grad[i];
    }
    for (size_t i = 0; i < n; i++) {
        output_grad[i] = activated[i] * (output_grad[i] - dot);
    }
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