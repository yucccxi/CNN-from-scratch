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

typedef float (*loss_fn)(const float *output, const float *label, size_t n);
// in-place update gradients
typedef void  (*loss_grad_fn)(const float *output, const float *label, float *grad, size_t n);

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

/**
 * Return the serialized name of a loss function pair.
 * 
 * @param loss Forward loss function pointer.
 * @param loss_grad Corresponding gradient function pointer.
 * @return Static name string on match, or NULL if the pair is unknown.
 */
const char *loss_name(loss_fn loss, loss_grad_fn loss_grad);

/**
 * Resolve a loss name to its forward and gradient function pair.
 * 
 * @param name Serialized loss name.
 * @param loss Output for the forward loss function pointer.
 * @param loss_grad Output for the gradient function pointer.
 * @return 0 on success, -1 on invalid arguments or unknown name.
 */
int loss_lookup(const char *name, loss_fn *loss, loss_grad_fn *loss_grad);

#endif
