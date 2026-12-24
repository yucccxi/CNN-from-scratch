#ifndef ACTIVATE_H
#define ACTIVATE_H

#include <stddef.h>

typedef void (*activate_fn)(const float *value, float *activated, size_t n);
// in-place update gradients
typedef void (*activate_grad_fn)(const float *value, const float *activated, float *grad, size_t n);

void identity_activate(const float *value, float *activated, size_t n);
void relu_activate(const float *value, float *activated, size_t n);
void sigmoid_activate(const float *value, float *activated, size_t n);
void softmax_activate(const float *value, float *activated, size_t n);

void identity_grad(const float *value, const float *activated,
                    float *output_grad, size_t n);
void relu_grad(const float *value, const float *activated,
                    float *output_grad, size_t n);
void sigmoid_grad(const float *value, const float *activated,
                    float *output_grad, size_t n);
void softmax_grad(const float *value, const float *activated,
                    float *output_grad, size_t n);

#endif
