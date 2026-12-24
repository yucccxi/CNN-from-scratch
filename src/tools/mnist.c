#include <stdio.h>

#include "tools/mnist.h"

static uint32_t rev(uint32_t in) {
    uint32_t ret = 0;
    ret |= (in & 0x000000FF) << 24;
    ret |= (in & 0x0000FF00) <<  8;
    ret |= (in & 0x00FF0000) >>  8;
    ret |= (in & 0xFF000000) >> 24;
    return ret;
}

mnist_image_handle mnist_load_images(const char *path) {
    mnist_image_handle handle;

    handle.fp = fopen(path, "rb");
    if (handle.fp == NULL) {
        handle.magic_number = 0;
        handle.nr_images = 0;
        handle.rows = 0;
        handle.cols = 0;
        return handle;
    }

    uint32_t magic, nr_images, rows, cols;
    fread(&magic, sizeof(uint32_t), 1, handle.fp);
    fread(&nr_images, sizeof(uint32_t), 1, handle.fp);
    fread(&rows, sizeof(uint32_t), 1, handle.fp);
    fread(&cols, sizeof(uint32_t), 1, handle.fp);

    handle.magic_number = rev(magic);
    handle.nr_images = rev(nr_images);
    handle.rows = rev(rows);
    handle.cols = rev(cols);

    return handle;
}

mnist_label_handle mnist_load_labels(const char *path) {
    mnist_label_handle handle;

    handle.fp = fopen(path, "rb");
    if (handle.fp == NULL) {
        handle.magic_number = 0;
        handle.nr_labels = 0;
        return handle;
    }

    uint32_t magic, nr_labels;
    fread(&magic, sizeof(uint32_t), 1, handle.fp);
    fread(&nr_labels, sizeof(uint32_t), 1, handle.fp);

    handle.magic_number = rev(magic);
    handle.nr_labels = rev(nr_labels);

    return handle;
}

void mnist_next_image(mnist_image_handle *handle, mnist_image *ret) {
    fread(ret->image, sizeof(ret->image), 1, handle->fp);
}

void mnist_next_label(mnist_label_handle *handle, mnist_label *ret) {
    fread(&ret->value, sizeof(ret->value), 1, handle->fp);
}

void mnist_rewind_image(mnist_image_handle *handle) {
    if (handle->fp != NULL) {
        fseek(handle->fp, (long)(4 * sizeof(uint32_t)), SEEK_SET);
    }
}

void mnist_rewind_label(mnist_label_handle *handle) {
    if (handle->fp != NULL) {
        fseek(handle->fp, (long)(2 * sizeof(uint32_t)), SEEK_SET);
    }
}

void mnist_close_images(mnist_image_handle *handle) {
    if (handle->fp != NULL) {
        fclose(handle->fp);
        handle->fp = NULL;
    }
}

void mnist_close_labels(mnist_label_handle *handle) {
    if (handle->fp != NULL) {
        fclose(handle->fp);
        handle->fp = NULL;
    }
}