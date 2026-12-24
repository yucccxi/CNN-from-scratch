#include <stdarg.h>
#include <stdio.h>
#include <time.h>

#include "tools/log.h"

static log_level current_level = LOG_LEVEL_INFO;
static FILE *log_stream = NULL;
static int show_time = 1;

static const char *level_name(log_level level) {
    switch (level) {
        case LOG_LEVEL_DEBUG: return "DEBUG";
        case LOG_LEVEL_INFO:  return "INFO";
        case LOG_LEVEL_WARN:  return "WARN";
        case LOG_LEVEL_ERROR: return "ERROR";
        default:              return "LOG";
    }
}

void log_set_level(log_level level) {
    current_level = level;
}

void log_set_stream(FILE *stream) {
    log_stream = stream;
}

void log_set_show_time(int enabled) {
    show_time = enabled;
}

void log_write(log_level level, const char *file, int line,
               const char *fmt, ...) {
    if (level < current_level)
        return;

    FILE *stream = (log_stream != NULL) ? log_stream : stderr;

    if (show_time) {
        time_t now = time(NULL);
        struct tm *tm = localtime(&now);
        char time_buf[32];
        if (tm != NULL && strftime(time_buf, sizeof(time_buf),
                                   "%Y-%m-%d %H:%M:%S", tm) > 0) {
            fprintf(stream, "[%s] ", time_buf);
        }
    }

    fprintf(stream, "[%s] ", level_name(level));

    va_list args;
    va_start(args, fmt);
    vfprintf(stream, fmt, args);
    va_end(args);

    fprintf(stream, " (%s:%d)\n", file, line);
    fflush(stream);
}
