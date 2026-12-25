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

/**
 * Return the serialized name of an activation function pair.
 * 
 * @param activate Forward activation function pointer.
 * @param activate_grad Corresponding gradient function pointer.
 * @return Static name string on match, or NULL if the pair is unknown.
 */
const char *activate_name(activate_fn activate, activate_grad_fn activate_grad);

/**
 * Resolve an activation name to its forward and gradient function pair.
 * 
 * @param name Serialized activation name.
 * @param activate Output for the forward activation function pointer.
 * @param activate_grad Output for the gradient function pointer.
 * @return 0 on success, -1 on invalid arguments or unknown name.
 */
int activate_lookup(const char *name, activate_fn *activate,
                    activate_grad_fn *activate_grad);

#endif
