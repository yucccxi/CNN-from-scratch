#ifndef IMATH_H
#define IMATH_H

#include <stddef.h>

#define max(a, b) ((a) > (b) ? (a) : (b))
#define min(a, b) ((a) < (b) ? (a) : (b))
#define PI 3.14159265358979323846f

#define IMATH_EPS 1e-12f

float rand_uniform(void);
float rand_normal(void);
float he_init(size_t fan_in);

void relu_activate(const float *value, float *activated, size_t n);
void sigmoid_activate(const float *value, float *activated, size_t n);
void softmax_activate(const float *value, float *activated, size_t n);

void relu_grad(const float *value, const float *activated,
                    float *output_grad, size_t n);
void sigmoid_grad(const float *value, const float *activated,
                    float *output_grad, size_t n);
void softmax_grad(const float *value, const float *activated,
                    float *output_grad, size_t n);

float cross_entropy_loss(const float *output, const float *label, size_t n);
void  cross_entropy_grad(const float *output, const float *label,
                            float *delta, size_t n);

#endif