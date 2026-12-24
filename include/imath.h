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

typedef float (*MLP_loss_fn)(const float *output, const float *label, size_t n);
// in-place update gradients
typedef void  (*MLP_loss_grad_fn)(const float *output, const float *label, float *grad, size_t n);

float cross_entropy_loss(const float *output, const float *label, size_t n);
void  cross_entropy_grad(const float *output, const float *label,
                            float *delta, size_t n);

float binary_cross_entropy_loss(const float *output, const float *label, size_t n);
void  binary_cross_entropy_grad(const float *output, const float *label,
                                    float *delta, size_t n);

float mean_squared_error_loss(const float *output, const float *label, size_t n);
void  mean_squared_error_grad(const float *output, const float *label,
                                  float *delta, size_t n);

float mean_absolute_error_loss(const float *output, const float *label, size_t n);
void  mean_absolute_error_grad(const float *output, const float *label,
                                   float *delta, size_t n);

#endif
