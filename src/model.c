#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "model.h"
#include "tools/log.h"

#define MODEL_FILE_VERSION 1u

/**
 * Maximum byte capacity of buffers used to read serialized loss, optimizer
 * and component type names, including the terminating null character.
 * Names longer than or equal to this limit are rejected during loading.
 */
#define MODEL_NAME_MAX 64

static const unsigned char MODEL_FILE_MAGIC[4] = { 'C', 'N', 'N', 'F' };

static void shape_to_string(const component_shape *shape, char *buf, size_t cap) {
    if (cap == 0) return;
    size_t pos = 0;
    int n = snprintf(buf, cap, "[");
    if (n < 0) { buf[0] = '\0'; return; }
    pos = ((size_t)n < cap) ? (size_t)n : cap - 1;

    for (size_t i = 0; i < shape->rank && pos + 1 < cap; i++) {
        n = snprintf(buf + pos, cap - pos, "%s%zu", i ? "x" : "", shape->dims[i]);
        if (n < 0) break;
        pos += (size_t)n;
        if (pos >= cap) {
            pos = cap - 1;
            break;
        }
    }
    snprintf(buf + pos, cap - pos, "]");
}

static int shape_compatible(const component_shape *prev_out, const component_shape *next_in) {
    if (prev_out->count != next_in->count)
        return 0;
    // a rank-1 input is a flat vector and accepts any previous layout
    if (next_in->rank == 1)
        return 1;
    if (prev_out->rank != next_in->rank)
        return 0;
    for (size_t i = 0; i < next_in->rank; i++) {
        if (prev_out->dims[i] != next_in->dims[i])
            return 0;
    }
    return 1;
}

model *model_create(optimizer *opt, loss_fn loss_func, loss_grad_fn loss_grad_func) {
    if (opt == NULL || loss_func == NULL || loss_grad_func == NULL)
        return NULL;

    model *m = calloc(1, sizeof(model));
    m->opt = opt;
    m->loss_func = loss_func;
    m->loss_grad_func = loss_grad_func;
    return m;
}

int model_add_component(model *m, component *c) {
    if (m == NULL || c == NULL || c->ops == NULL) {
        LOG_ERROR("model_add_component: null argument");
        return -1;
    }

    const char *name = component_name(c);
    if (name == NULL) name = "unknown";

    if (m->tail != NULL && !shape_compatible(&m->tail->output_shape, &c->input_shape)) {
        char prev_buf[64];
        char in_buf[64];
        shape_to_string(&m->tail->output_shape, prev_buf, sizeof(prev_buf));
        shape_to_string(&c->input_shape, in_buf, sizeof(in_buf));
        LOG_ERROR("component '%s': input shape %s does not match previous output shape %s",
                  name, in_buf, prev_buf);
        return -1;
    }

    size_t param_group_count = component_param_group_count(c);
    if (c->opt_states != NULL || c->opt_state_count != 0) {
        if (c->opt_state_count != param_group_count) {
            LOG_ERROR("component '%s': inconsistent optimizer state slots", name);
            return -1;
        }
    }

    float *output_grad = calloc(c->output_shape.count, sizeof(float));
    if (output_grad == NULL) {
        LOG_ERROR("component '%s': failed to allocate output gradient buffer", name);
        return -1;
    }

    if (c->opt_states == NULL && param_group_count > 0) {
        c->opt_states = calloc(param_group_count, sizeof(void *));
        if (c->opt_states == NULL) {
            LOG_ERROR("component '%s': failed to allocate optimizer states", name);
            free(output_grad);
            return -1;
        }
        c->opt_state_count = param_group_count;
    } else if (c->opt_states == NULL) {
        c->opt_state_count = 0;
    }
    
    free(m->output_grad);
    m->output_grad = output_grad;

    c->prev = m->tail;
    c->next = NULL;
    if (m->tail != NULL) {
        m->tail->next = c;
    } else {
        m->head = c;
    }
    m->tail = c;

    char in_buf[64];
    char out_buf[64];
    shape_to_string(&c->input_shape, in_buf, sizeof(in_buf));
    shape_to_string(&c->output_shape, out_buf, sizeof(out_buf));
    LOG_INFO("added component '%s': %s -> %s (%zu parameter groups)",
             name, in_buf, out_buf, param_group_count);

    return 0;
}

float model_loss(model *m, const float *label) {
    if (m == NULL || m->tail == NULL)
        return 0.0f;
    component *tail = m->tail;

    return m->loss_func(component_get_output(tail), label, tail->output_shape.count);
}

void model_input(model *m, const float *input) {
    if (m == NULL || m->head == NULL)
        return;
    component_set_input(m->head, input);
}

void model_forward_propagate(model *m) {
    if (m == NULL)
        return;

    for (component *c = m->head; c != NULL; c = c->next) {
        if (c->prev != NULL) {
            const float *input = component_get_output(c->prev);
            component_set_input(c, input);
        }
        component_forward(c);
    }
}

void model_back_propagate(model *m, const float *label) {
    if (m == NULL || m->tail == NULL)
        return;

    for (component *c = m->tail; c != NULL; c = c->prev) {
        if (c == m->tail) {
            const float *output = component_get_output(c);
            m->loss_grad_func(output, label, m->output_grad, c->output_shape.count);
            component_set_output_grad(c, m->output_grad);
        } else {
            const float *grad = component_get_input_grad(c->next);
            component_set_output_grad(c, grad);
        }
        component_backward(c);
    }
}

void model_step(model *m) {
    if (m == NULL || m->opt == NULL)
        return;

    for (component *c = m->head; c != NULL; c = c->next) {
        for (size_t i = 0; i < c->opt_state_count; i++) {
            component_param param = component_get_param(c, i);
            optimizer_update(m->opt, param.value, param.grad, param.count,
                             &c->opt_states[i]);
        }
    }
}

int model_save(const model *m, const char *path) {
    if (m == NULL || path == NULL) {
        LOG_ERROR("model_save: null argument");
        return -1;
    }

    ser_writer w;
    ser_writer_init(&w);

    size_t component_count = 0;
    for (const component *c = m->head; c != NULL; c = c->next) {
        component_count++;
    }

    if (component_count > UINT32_MAX) {
        LOG_ERROR("model_save: too many components");
        goto fail;
    }

    const char *loss = loss_name(m->loss_func, m->loss_grad_func);
    if (loss == NULL) {
        LOG_ERROR("model_save: unknown loss function");
        goto fail;
    }

    const char *opt_name = optimizer_name(m->opt);
    if (opt_name == NULL) {
        LOG_ERROR("model_save: optimizer cannot be serialized");
        goto fail;
    }

    ser_writer config_w;
    ser_writer_init(&config_w);
    if (optimizer_serialize_config(m->opt, &config_w) != 0 ||
        config_w.size > UINT32_MAX) {
        LOG_ERROR("model_save: failed to serialize optimizer config");
        ser_writer_free(&config_w);
        goto fail;
    }

    int meta_failed = 0;
    if (ser_write_bytes(&w, MODEL_FILE_MAGIC, sizeof(MODEL_FILE_MAGIC)) != 0) meta_failed = 1;
    if (!meta_failed && ser_write_u32(&w, MODEL_FILE_VERSION) != 0) meta_failed = 1;
    if (!meta_failed && ser_write_u32(&w, (uint32_t)component_count) != 0) meta_failed = 1;
    if (!meta_failed && ser_write_string(&w, loss) != 0) meta_failed = 1;
    if (!meta_failed && ser_write_string(&w, opt_name) != 0) meta_failed = 1;
    if (!meta_failed && ser_write_u32(&w, (uint32_t)config_w.size) != 0) meta_failed = 1;
    if (!meta_failed && ser_write_bytes(&w, config_w.data, config_w.size) != 0) meta_failed = 1;
    ser_writer_free(&config_w);
    if (meta_failed) {
        LOG_ERROR("model_save: failed to write metadata");
        goto fail;
    }

    for (const component *c = m->head; c != NULL; c = c->next) {
        if (component_serialize(c, m->opt, &w) != 0) {
            LOG_ERROR("model_save: failed to serialize component");
            goto fail;
        }
    }

    FILE *fp = fopen(path, "wb");
    if (fp == NULL) {
        LOG_ERROR("model_save: cannot open '%s' for writing", path);
        goto fail;
    }

    size_t written = fwrite(w.data, 1, w.size, fp);
    if (written != w.size) {
        LOG_ERROR("model_save: failed to write '%s'", path);
        fclose(fp);
        remove(path);
        goto fail;
    }

    if (fclose(fp) != 0) {
        LOG_ERROR("model_save: failed to close '%s'", path);
        remove(path);
        goto fail;
    }

    ser_writer_free(&w);

    return 0;

fail:
    ser_writer_free(&w);
    return -1;
}

/**
 * Read an entire file into a newly allocated memory buffer.
 *
 * @param path Path to the file to read; must be non-NULL and refer to a
 *             readable, seekable regular file.
 * @param out Non-NULL output pointer receiving the allocated buffer; the
 *            caller owns the buffer and must release it with free().
 * @param out_size Non-NULL output pointer receiving the file size in bytes.
 * @return 0 on success, -1 on open, seek, allocation, read or close failure.
 *
 * @note Precondition: the model checkpoint is small enough to fit comfortably
 *       in memory, since the entire file is buffered at once.
 * @note Used only by model_load() to buffer the checkpoint before creating
 *       ser_reader slices for metadata, optimizer config and component blocks.
 *       On failure, *out is NULL and *out_size is 0.
 */
static int read_entire_file(const char *path, unsigned char **out, size_t *out_size) {
    *out = NULL;
    *out_size = 0;

    FILE *fp = fopen(path, "rb");
    if (fp == NULL) {
        LOG_ERROR("model_load: cannot open '%s'", path);
        return -1;
    }

    if (fseek(fp, 0, SEEK_END) != 0) {
        LOG_ERROR("model_load: failed to seek '%s'", path);
        fclose(fp);
        return -1;
    }

    long end = ftell(fp);
    if (end < 0) {
        LOG_ERROR("model_load: failed to get size of '%s'", path);
        fclose(fp);
        return -1;
    }

    if (fseek(fp, 0, SEEK_SET) != 0) {
        LOG_ERROR("model_load: failed to rewind '%s'", path);
        fclose(fp);
        return -1;
    }

    size_t size = (size_t)end;
    unsigned char *buf = malloc(size > 0 ? size : 1);
    if (buf == NULL) {
        LOG_ERROR("model_load: failed to allocate file buffer");
        fclose(fp);
        return -1;
    }

    if (size > 0 && fread(buf, 1, size, fp) != size) {
        LOG_ERROR("model_load: failed to read '%s'", path);
        free(buf);
        fclose(fp);
        return -1;
    }

    if (fclose(fp) != 0) {
        LOG_ERROR("model_load: failed to close '%s'", path);
        free(buf);
        return -1;
    }

    *out = buf;
    *out_size = size;

    return 0;
}

model *model_load(const char *path) {
    if (path == NULL) {
        LOG_ERROR("model_load: null path");
        return NULL;
    }

    unsigned char *buf = NULL;
    size_t buf_size = 0;
    optimizer *opt = NULL;
    model *m = NULL;

    if (read_entire_file(path, &buf, &buf_size) != 0) {
        return NULL;
    }

    ser_reader r;
    ser_reader_init(&r, buf, buf_size);

    unsigned char magic[4];
    if (ser_read_bytes(&r, magic, sizeof(magic)) != 0 ||
        memcmp(magic, MODEL_FILE_MAGIC, sizeof(MODEL_FILE_MAGIC)) != 0) {
        LOG_ERROR("model_load: invalid file magic");
        goto fail;
    }

    uint32_t version;
    if (ser_read_u32(&r, &version) != 0 || version != MODEL_FILE_VERSION) {
        LOG_ERROR("model_load: unsupported file version");
        goto fail;
    }

    uint32_t component_count;
    if (ser_read_u32(&r, &component_count) != 0) {
        LOG_ERROR("model_load: truncated metadata");
        goto fail;
    }

    char loss_buf[MODEL_NAME_MAX];
    if (ser_read_string(&r, loss_buf, sizeof(loss_buf)) != 0) {
        LOG_ERROR("model_load: invalid loss name");
        goto fail;
    }

    loss_fn loss;
    loss_grad_fn loss_grad;

    if (loss_lookup(loss_buf, &loss, &loss_grad) != 0) {
        LOG_ERROR("model_load: unknown loss function '%s'", loss_buf);
        goto fail;
    }

    char opt_buf[MODEL_NAME_MAX];
    if (ser_read_string(&r, opt_buf, sizeof(opt_buf)) != 0) {
        LOG_ERROR("model_load: invalid optimizer name");
        goto fail;
    }

    const optimizer_ops *opt_ops = optimizer_ops_lookup(opt_buf);
    if (opt_ops == NULL) {
        LOG_ERROR("model_load: unknown optimizer '%s'", opt_buf);
        goto fail;
    }

    uint32_t config_size;
    if (ser_read_u32(&r, &config_size) != 0) {
        LOG_ERROR("model_load: truncated optimizer config size");
        goto fail;
    }

    ser_reader config_r;
    if (ser_reader_slice(&r, config_size, &config_r) != 0) {
        LOG_ERROR("model_load: truncated optimizer config");
        goto fail;
    }

    opt = optimizer_deserialize_config(opt_ops, &config_r);
    if (opt == NULL || ser_reader_remaining(&config_r) != 0) {
        LOG_ERROR("model_load: invalid optimizer config");
        if (opt != NULL) optimizer_free(opt);
        opt = NULL;
        goto fail;
    }

    m = model_create(opt, loss, loss_grad);
    if (m == NULL) {
        LOG_ERROR("model_load: failed to create model");
        optimizer_free(opt);
        opt = NULL;
        goto fail;
    }

    opt = NULL;

    for (uint32_t i = 0; i < component_count; i++) {
        char type_name[MODEL_NAME_MAX];
        if (ser_read_string(&r, type_name, sizeof(type_name)) != 0) {
            LOG_ERROR("model_load: invalid component type name");
            goto fail;
        }
        const component_ops *cops = component_ops_lookup(type_name);
        if (cops == NULL) {
            LOG_ERROR("model_load: unknown component type '%s'", type_name);
            goto fail;
        }
        component *c = component_deserialize(cops, m->opt, &r);
        if (c == NULL) {
            LOG_ERROR("model_load: failed to deserialize component '%s'", type_name);
            goto fail;
        }
        if (model_add_component(m, c) != 0) {
            LOG_ERROR("model_load: failed to add component '%s'", type_name);
            component_free(c, m->opt);
            goto fail;
        }
    }

    if (ser_reader_remaining(&r) != 0) {
        LOG_ERROR("model_load: unexpected trailing data");
        goto fail;
    }

    free(buf);
    
    return m;

fail:
    free(buf);
    if (m != NULL) {
        model_free(m);
    } else if (opt != NULL) {
        optimizer_free(opt);
    }

    return NULL;
}

void model_free(model *m) {
    if (m == NULL)
        return;

    component *c = m->head;
    while (c != NULL) {
        component *next = c->next;
        component_free(c, m->opt);
        c = next;
    }
    free(m->output_grad);
    optimizer_free(m->opt);
    free(m);
}
