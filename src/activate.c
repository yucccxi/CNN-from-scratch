#include <math.h>
#include <string.h>

#include "activate.h"
#include "imath.h"

static float sigmoid_scalar(float z) {
    if (z >= 0.0f) {
        return 1.0f / (1.0f + expf(-z));
    } else {
        float e = expf(z);
        return e / (1.0f + e);
    }
}

void identity_activate(const float *value, float *activated, size_t n) {
    for (size_t i = 0; i < n; i++) {
        activated[i] = value[i];
    }
}

void relu_activate(const float *value, float *activated, size_t n) {
    for (size_t i = 0; i < n; i++) {
        activated[i] = value[i] > 0.0f ? value[i] : 0.0f;
    }
}

void identity_grad(const float *value, const float *activated,
                   float *output_grad, size_t n) {
    (void)value;
    (void)activated;
    (void)output_grad;
    (void)n;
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

typedef struct activate_entry {
    const char *name;
    activate_fn activate;
    activate_grad_fn activate_grad;
} activate_entry;

static const activate_entry activate_table[] = {
    { "identity", identity_activate, identity_grad },
    { "relu",     relu_activate,     relu_grad     },
    { "sigmoid",  sigmoid_activate,  sigmoid_grad  },
    { "softmax",  softmax_activate,  softmax_grad  },
};

const char *activate_name(activate_fn activate, activate_grad_fn activate_grad) {
    size_t count = sizeof(activate_table) / sizeof(activate_table[0]);
    for (size_t i = 0; i < count; i++) {
        if (activate_table[i].activate == activate &&
            activate_table[i].activate_grad == activate_grad) {
            return activate_table[i].name;
        }
    }
    return NULL;
}

int activate_lookup(const char *name, activate_fn *activate,
                    activate_grad_fn *activate_grad) {
    if (name == NULL || activate == NULL || activate_grad == NULL)
        return -1;
    size_t count = sizeof(activate_table) / sizeof(activate_table[0]);
    for (size_t i = 0; i < count; i++) {
        if (strcmp(activate_table[i].name, name) == 0) {
            *activate = activate_table[i].activate;
            *activate_grad = activate_table[i].activate_grad;
            return 0;
        }
    }
    return -1;
}
