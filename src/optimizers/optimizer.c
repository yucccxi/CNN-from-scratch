#include <string.h>

#include "optimizers/optimizer.h"

extern const optimizer_ops momentum_ops;
extern const optimizer_ops sgd_ops;

typedef struct optimizer_registry_entry {
    const char *name;
    const optimizer_ops *ops;
} optimizer_registry_entry;

static const optimizer_registry_entry optimizer_registry[] = {
    { "momentum", &momentum_ops },
    { "sgd", &sgd_ops },
};

const optimizer_ops *optimizer_ops_lookup(const char *name) {
    if (name == NULL) return NULL;
    size_t count = sizeof(optimizer_registry) / sizeof(optimizer_registry[0]);
    for (size_t i = 0; i < count; i++) {
        if (strcmp(optimizer_registry[i].name, name) == 0) {
            return optimizer_registry[i].ops;
        }
    }
    return NULL;
}
