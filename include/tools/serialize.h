#ifndef SERIALIZE_H
#define SERIALIZE_H

#include <stddef.h>
#include <stdint.h>

typedef struct ser_writer {
    unsigned char *data;
    size_t size;
    size_t capacity;
} ser_writer;

typedef struct ser_reader {
    const unsigned char *data;
    size_t size;
    size_t pos;
} ser_reader;

/**
 * Initialize an empty writer with no owned buffer.
 * 
 * @param w Writer to initialize.
 * @return Nothing.
 */
void ser_writer_init(ser_writer *w);

/**
 * Release the buffer owned by a writer and reset its fields.
 * 
 * @param w Writer to free.
 * @return Nothing.
 */
void ser_writer_free(ser_writer *w);

/**
 * Append raw bytes to the writer's buffer, growing it as needed.
 * 
 * @param w Writer to append to.
 * @param data Pointer to the bytes to append.
 * @param n Number of bytes to append.
 * @return 0 on success, -1 on allocation failure or invalid arguments.
 */
int ser_write_bytes(ser_writer *w, const void *data, size_t n);

/**
 * Append an unsigned 8-bit integer.
 * 
 * @param w Writer to append to.
 * @param v Value to write.
 * @return 0 on success, -1 on failure.
 */
int ser_write_u8(ser_writer *w, unsigned char v);

/**
 * Append a little-endian unsigned 32-bit integer.
 * 
 * @param w Writer to append to.
 * @param v Value to write.
 * @return 0 on success, -1 on failure.
 */
int ser_write_u32(ser_writer *w, uint32_t v);

/**
 * Append a little-endian IEEE-754 32-bit float.
 * 
 * @param w Writer to append to.
 * @param v Value to write.
 * @return 0 on success, -1 on failure.
 */
int ser_write_f32(ser_writer *w, float v);

/**
 * Append an array of little-endian 32-bit floats.
 * 
 * @param w Writer to append to.
 * @param values Pointer to the float array.
 * @param count Number of floats to write.
 * @return 0 on success, -1 on failure.
 */
int ser_write_f32_array(ser_writer *w, const float *values, size_t count);

/**
 * Append a length-prefixed string without its null terminator.
 * 
 * @param w Writer to append to.
 * @param s Null-terminated string to write.
 * @return 0 on success, -1 on failure or if the length exceeds u32.
 */
int ser_write_string(ser_writer *w, const char *s);

/**
 * Initialize a reader over an external buffer without taking ownership.
 * 
 * @param r Reader to initialize.
 * @param data Buffer to read from.
 * @param size Size of the buffer in bytes.
 * @return Nothing.
 */
void ser_reader_init(ser_reader *r, const void *data, size_t size);

/**
 * Return the number of bytes not yet consumed by the reader.
 * 
 * @param r Reader to inspect.
 * @return Remaining byte count, or 0 for a null reader.
 */
size_t ser_reader_remaining(const ser_reader *r);

/**
 * Read raw bytes from the reader and advance its position.
 * 
 * @param r Reader to consume from.
 * @param out Destination buffer.
 * @param n Number of bytes to read.
 * @return 0 on success, -1 on invalid arguments or insufficient data.
 */
int ser_read_bytes(ser_reader *r, void *out, size_t n);

/**
 * Read an unsigned 8-bit integer.
 * 
 * @param r Reader to consume from.
 * @param out Destination for the value.
 * @return 0 on success, -1 on failure.
 */
int ser_read_u8(ser_reader *r, unsigned char *out);

/**
 * Read a little-endian unsigned 32-bit integer.
 * 
 * @param r Reader to consume from.
 * @param out Destination for the value.
 * @return 0 on success, -1 on failure.
 */
int ser_read_u32(ser_reader *r, uint32_t *out);

/**
 * Read a little-endian IEEE-754 32-bit float.
 * 
 * @param r Reader to consume from.
 * @param out Destination for the value.
 * @return 0 on success, -1 on failure.
 */
int ser_read_f32(ser_reader *r, float *out);

/**
 * Read an array of little-endian 32-bit floats.
 * 
 * @param r Reader to consume from.
 * @param values Destination array.
 * @param count Number of floats to read.
 * @return 0 on success, -1 on failure or insufficient data.
 */
int ser_read_f32_array(ser_reader *r, float *values, size_t count);

/**
 * Read a length-prefixed string into a null-terminated buffer.
 * 
 * @param r Reader to consume from.
 * @param out Destination character buffer.
 * @param capacity Capacity of the destination buffer in bytes.
 * @return 0 on success, -1 on failure, truncation risk, or insufficient data.
 */
int ser_read_string(ser_reader *r, char *out, size_t capacity);

/**
 * Consume the next n bytes from the reader and expose them as a sub-reader.
 * 
 * @param r Parent reader whose position is advanced.
 * @param n Number of bytes for the sub-reader.
 * @param sub Output sub-reader spanning the consumed bytes.
 * @return 0 on success, -1 on invalid arguments or insufficient data.
 */
int ser_reader_slice(ser_reader *r, size_t n, ser_reader *sub);

#endif
