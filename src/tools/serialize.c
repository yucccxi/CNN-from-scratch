#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "tools/serialize.h"

void ser_writer_init(ser_writer *w) {
    if (w == NULL) return;
    w->data = NULL;
    w->size = 0;
    w->capacity = 0;
}

void ser_writer_free(ser_writer *w) {
    if (w == NULL) return;
    free(w->data);
    w->data = NULL;
    w->size = 0;
    w->capacity = 0;
}

static int ser_writer_reserve(ser_writer *w, size_t extra) {
    if (w == NULL) return -1;
    if (extra > SIZE_MAX - w->size) return -1;
    size_t need = w->size + extra;
    if (need <= w->capacity) return 0;

    size_t cap = (w->capacity == 0) ? 64 : w->capacity;
    while (cap < need) {
        if (cap > SIZE_MAX / 2) {
            cap = need;
            break;
        }
        cap *= 2;
    }

    unsigned char *data = realloc(w->data, cap);
    if (data == NULL) return -1;
    w->data = data;
    w->capacity = cap;
    return 0;
}

int ser_write_bytes(ser_writer *w, const void *data, size_t n) {
    if (w == NULL) return -1;
    if (n == 0) return 0;
    if (data == NULL) return -1;
    if (ser_writer_reserve(w, n) != 0) return -1;
    memcpy(w->data + w->size, data, n);
    w->size += n;
    return 0;
}

int ser_write_u8(ser_writer *w, unsigned char v) {
    return ser_write_bytes(w, &v, 1);
}

int ser_write_u32(ser_writer *w, uint32_t v) {
    unsigned char bytes[4];
    bytes[0] = (unsigned char)(v & 0xffu);
    bytes[1] = (unsigned char)((v >> 8) & 0xffu);
    bytes[2] = (unsigned char)((v >> 16) & 0xffu);
    bytes[3] = (unsigned char)((v >> 24) & 0xffu);
    return ser_write_bytes(w, bytes, sizeof(bytes));
}

int ser_write_f32(ser_writer *w, float v) {
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    return ser_write_u32(w, bits);
}

int ser_write_f32_array(ser_writer *w, const float *values, size_t count) {
    if (w == NULL) return -1;
    if (count == 0) return 0;
    if (values == NULL) return -1;
    if (count > SIZE_MAX / 4) return -1;
    if (ser_writer_reserve(w, count * 4) != 0) return -1;

    for (size_t i = 0; i < count; i++) {
        uint32_t bits;
        memcpy(&bits, &values[i], sizeof(bits));
        unsigned char *p = w->data + w->size;
        p[0] = (unsigned char)(bits & 0xffu);
        p[1] = (unsigned char)((bits >> 8) & 0xffu);
        p[2] = (unsigned char)((bits >> 16) & 0xffu);
        p[3] = (unsigned char)((bits >> 24) & 0xffu);
        w->size += 4;
    }
    return 0;
}

int ser_write_string(ser_writer *w, const char *s) {
    if (s == NULL) return -1;
    size_t len = strlen(s);
    if (len > UINT32_MAX) return -1;
    if (ser_write_u32(w, (uint32_t)len) != 0) return -1;
    return ser_write_bytes(w, s, len);
}

void ser_reader_init(ser_reader *r, const void *data, size_t size) {
    if (r == NULL) return;
    r->data = (const unsigned char *)data;
    r->size = size;
    r->pos = 0;
}

size_t ser_reader_remaining(const ser_reader *r) {
    if (r == NULL || r->pos > r->size) return 0;
    return r->size - r->pos;
}

int ser_read_bytes(ser_reader *r, void *out, size_t n) {
    if (r == NULL) return -1;
    if (n == 0) return 0;
    if (out == NULL) return -1;
    if (n > ser_reader_remaining(r)) return -1;
    memcpy(out, r->data + r->pos, n);
    r->pos += n;
    return 0;
}

int ser_read_u8(ser_reader *r, unsigned char *out) {
    if (out == NULL) return -1;
    return ser_read_bytes(r, out, 1);
}

int ser_read_u32(ser_reader *r, uint32_t *out) {
    if (out == NULL || r == NULL) return -1;
    if (ser_reader_remaining(r) < 4) return -1;
    const unsigned char *p = r->data + r->pos;
    *out = ((uint32_t)p[0])
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
    r->pos += 4;
    return 0;
}

int ser_read_f32(ser_reader *r, float *out) {
    if (out == NULL) return -1;
    uint32_t bits;
    if (ser_read_u32(r, &bits) != 0) return -1;
    memcpy(out, &bits, sizeof(*out));
    return 0;
}

int ser_read_f32_array(ser_reader *r, float *values, size_t count) {
    if (r == NULL) return -1;
    if (count == 0) return 0;
    if (values == NULL) return -1;
    if (count > ser_reader_remaining(r) / 4) return -1;

    const unsigned char *p = r->data + r->pos;
    for (size_t i = 0; i < count; i++) {
        uint32_t bits = ((uint32_t)p[0])
                      | ((uint32_t)p[1] << 8)
                      | ((uint32_t)p[2] << 16)
                      | ((uint32_t)p[3] << 24);
        memcpy(&values[i], &bits, sizeof(values[i]));
        p += 4;
    }
    r->pos += count * 4;
    return 0;
}

int ser_read_string(ser_reader *r, char *out, size_t capacity) {
    if (out == NULL || capacity == 0) return -1;
    uint32_t len;
    if (ser_read_u32(r, &len) != 0) return -1;
    if ((size_t)len >= capacity) return -1;
    if ((size_t)len > ser_reader_remaining(r)) return -1;
    if (len > 0) {
        memcpy(out, r->data + r->pos, len);
        r->pos += len;
    }
    out[len] = '\0';
    return 0;
}

int ser_reader_slice(ser_reader *r, size_t n, ser_reader *sub) {
    if (r == NULL || sub == NULL) return -1;
    if (n > ser_reader_remaining(r)) return -1;
    sub->data = r->data + r->pos;
    sub->size = n;
    sub->pos = 0;
    r->pos += n;
    return 0;
}
