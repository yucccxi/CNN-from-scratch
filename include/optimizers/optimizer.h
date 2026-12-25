#ifndef OPTIMIZER_H
#define OPTIMIZER_H

#include <stddef.h>

#include "tools/serialize.h"

typedef struct optimizer optimizer;
typedef struct optimizer_ops optimizer_ops;

struct optimizer_ops {
    const char *(*name)(const optimizer *opt);

    /**
     * Write all optimizer config hyperparameters to the writer.
     * @param opt Optimizer whose config is serialized.
     * @param w Writer receiving the config bytes.
     * @return 0 on success, -1 on failure.
     */
    int (*serialize_config)(const optimizer *opt, ser_writer *w);

    /**
     * Create a new optimizer and read its config from the reader.
     * @param r Reader positioned at the optimizer config.
     * @return New optimizer on success, NULL on failure.
     */
    optimizer *(*deserialize_config)(ser_reader *r);

    /**
     * Write one optimizer state object for a parameter group.
     * @param opt Optimizer owning the state format.
     * @param state Non-null optimizer state object to serialize.
     * @param param_count Number of parameters in the corresponding group.
     * @param w Writer receiving the state bytes.
     * @return 0 on success, -1 on failure.
     */
    int (*serialize_state)(const optimizer *opt, const void *state,
                           size_t param_count, ser_writer *w);

    /**
     * Allocate and read one optimizer state object for a parameter group.
     * @param opt Optimizer owning the state format.
     * @param state Output pointer receiving the allocated state.
     * @param param_count Number of parameters in the corresponding group.
     * @param r Reader positioned at the state bytes.
     * @return 0 on success, -1 on failure.
     */
    int (*deserialize_state)(const optimizer *opt, void **state,
                             size_t param_count, ser_reader *r);

    void (*update)(optimizer *opt, float *param, const float *grad,
                   size_t n, void **state);

    void (*free_state)(optimizer *opt, void *state);

    void (*destroy)(optimizer *opt);
};

struct optimizer {
    const optimizer_ops *ops;
    void *config;
};

/**
 * Look up registered optimizer ops by optimizer type name.
 * @param name Registered name such as "momentum".
 * @return Matching ops table, or NULL if not found.
 */
const optimizer_ops *optimizer_ops_lookup(const char *name);

static inline const char *optimizer_name(const optimizer *opt) {
    if (opt == NULL || opt->ops == NULL || opt->ops->name == NULL)
        return NULL;
    return opt->ops->name(opt);
}

/**
 * Serialize the optimizer config through its ops callback.
 * @param opt Optimizer whose config is serialized.
 * @param w Writer receiving the config bytes.
 * @return 0 on success, -1 on invalid optimizer or serialization failure.
 */
static inline int optimizer_serialize_config(const optimizer *opt, ser_writer *w) {
    if (opt == NULL || opt->ops == NULL || opt->ops->serialize_config == NULL)
        return -1;
    return opt->ops->serialize_config(opt, w);
}

/**
 * Create an optimizer by deserializing config through the selected ops.
 * @param ops Optimizer ops table providing the config factory.
 * @param r Reader positioned at the optimizer config.
 * @return New optimizer on success, NULL on invalid ops or parse failure.
 */
static inline optimizer *optimizer_deserialize_config(const optimizer_ops *ops,
                                                       ser_reader *r) {
    if (ops == NULL || ops->deserialize_config == NULL)
        return NULL;
    return ops->deserialize_config(r);
}

/**
 * Serialize one optimizer state object through its ops callback.
 * @param opt Optimizer owning the state format.
 * @param state Non-null state object to serialize.
 * @param param_count Number of parameters in the corresponding group.
 * @param w Writer receiving the state bytes.
 * @return 0 on success, -1 on invalid arguments or serialization failure.
 */
static inline int optimizer_serialize_state(const optimizer *opt, const void *state,
                                            size_t param_count, ser_writer *w) {
    if (opt == NULL || opt->ops == NULL || opt->ops->serialize_state == NULL)
        return -1;
    return opt->ops->serialize_state(opt, state, param_count, w);
}

/**
 * Deserialize one optimizer state object through its ops callback.
 * @param opt Optimizer owning the state format.
 * @param state Output receiving the allocated state object.
 * @param param_count Number of parameters in the corresponding group.
 * @param r Reader positioned at the state bytes.
 * @return 0 on success, -1 on invalid arguments or parse failure.
 */
static inline int optimizer_deserialize_state(const optimizer *opt, void **state,
                                              size_t param_count, ser_reader *r) {
    if (opt == NULL || opt->ops == NULL || opt->ops->deserialize_state == NULL)
        return -1;
    return opt->ops->deserialize_state(opt, state, param_count, r);
}

static inline void optimizer_update(optimizer *opt, float *param, const float *grad,
                                    size_t n, void **state) {
    opt->ops->update(opt, param, grad, n, state);
}

static inline void optimizer_free_state(optimizer *opt, void *state) {
    if (state != NULL) {
        opt->ops->free_state(opt, state);
    }
}

static inline void optimizer_free(optimizer *opt) {
    if (opt != NULL) {
        opt->ops->destroy(opt);
    }
}

#endif
