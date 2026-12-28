/*
 * qrng_fwht.h — Single-header C11 client for the qrng-fwht QEaaS daemon.
 *
 * Zero external HTTP dependencies (uses POSIX TCP sockets).
 * Features:
 *   - Fetches audited quantum random bytes (/v1/random) and fresh RBG3 seeds (/v1/seed)
 *   - Optional Bearer token authentication (Authorization: Bearer ...)
 *   - Extracts the cryptographic audit receipt SHA-256 (X-QRNG-Receipt-SHA256)
 *   - Provides qrng_secure_zero() to scrub sensitive buffers from RAM after use
 *
 * Usage:
 *   #define QRNG_FWHT_IMPLEMENTATION
 *   #include "qrng_fwht.h"
 *
 * License: MIT (Hamza Iraqi Houssaini / qrng-fwht)
 */
#ifndef QRNG_FWHT_H
#define QRNG_FWHT_H

#if !defined(_DEFAULT_SOURCE)
#define _DEFAULT_SOURCE
#endif
#if !defined(_POSIX_C_SOURCE) || (_POSIX_C_SOURCE < 200809L)
#undef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char *host;      /* Default: "127.0.0.1" */
    uint16_t port;         /* Default: 8742 */
    const char *api_key;   /* Optional Bearer token (NULL if none) */
    int timeout_sec;       /* Socket read/write timeout in seconds (default: 10) */
} qrng_client_t;

typedef enum {
    QRNG_OK = 0,
    QRNG_ERR_ARGS = -1,
    QRNG_ERR_CONNECT = -2,
    QRNG_ERR_IO = -3,
    QRNG_ERR_HTTP_STATUS = -4,
    QRNG_ERR_POOL_EXHAUSTED = -5,  /* HTTP 503 Fail-Closed */
    QRNG_ERR_UNAUTHORIZED = -6,    /* HTTP 401 */
    QRNG_ERR_PARSE = -7,
    QRNG_ERR_ALLOC = -8
} qrng_status_t;

/* Initialize client config with safe localhost defaults. */
static inline void qrng_client_init(qrng_client_t *client, const char *host, uint16_t port, const char *api_key) {
    if (!client) return;
    client->host = (host && host[0] != '\0') ? host : "127.0.0.1";
    client->port = (port != 0) ? port : 8742;
    client->api_key = api_key;
    client->timeout_sec = 10;
}

/* Best-effort non-optimizable memory zeroing for secret key / seed buffers. */
void qrng_secure_zero(void *ptr, size_t len);

/* Fetch `nbytes` audited quantum-hybrid bytes from GET /v1/random?n=<n>&format=hex.
 * Optionally writes the 64-char receipt SHA-256 hex string into receipt_out (if non-NULL). */
qrng_status_t qrng_fetch_bytes(
    const qrng_client_t *client,
    uint8_t *out,
    size_t nbytes,
    char *receipt_out,
    size_t receipt_out_cap
);

/* Fetch `nbytes` fresh RBG3 seed bytes (forces fresh reseed) from GET /v1/seed?n=<n>. */
qrng_status_t qrng_fetch_seed(
    const qrng_client_t *client,
    uint8_t *out,
    size_t nbytes,
    char *receipt_out,
    size_t receipt_out_cap
);

/* Human-readable error string for a qrng_status_t code. */
const char *qrng_strerror(qrng_status_t status);

#ifdef __cplusplus
}
#endif

/* ============================= IMPLEMENTATION ============================= */
#ifdef QRNG_FWHT_IMPLEMENTATION

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <netdb.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

void qrng_secure_zero(void *ptr, size_t len) {
    if (!ptr || len == 0) return;
#if defined(__APPLE__) && defined(__STDC_LIB_EXT1__)
    (void)memset_s(ptr, len, 0, len);
#elif defined(__GLIBC__) && defined(_DEFAULT_SOURCE) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 25))
    explicit_bzero(ptr, len);
#else
    volatile uint8_t *p = (volatile uint8_t *)ptr;
    while (len--) {
        *p++ = 0;
    }
#endif
}

static int qrng__has_crlf(const char *s) {
    if (!s) return 0;
    for (; *s != '\0'; ++s) {
        if (*s == '\r' || *s == '\n') return 1;
    }
    return 0;
}

const char *qrng_strerror(qrng_status_t status) {
    switch (status) {
        case QRNG_OK: return "ok";
        case QRNG_ERR_ARGS: return "invalid arguments";
        case QRNG_ERR_CONNECT: return "could not connect to qrng serve daemon";
        case QRNG_ERR_IO: return "socket I/O error";
        case QRNG_ERR_HTTP_STATUS: return "unexpected HTTP status";
        case QRNG_ERR_POOL_EXHAUSTED: return "quantum pool exhausted (HTTP 503 fail-closed)";
        case QRNG_ERR_UNAUTHORIZED: return "unauthorized (HTTP 401 — check Bearer api_key)";
        case QRNG_ERR_PARSE: return "failed to parse JSON/hex response";
        case QRNG_ERR_ALLOC: return "out of memory";
        default: return "unknown error";
    }
}

static int qrng__hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static int qrng__decode_hex(const char *hex, size_t hex_len, uint8_t *out, size_t expected_bytes) {
    if (hex_len != expected_bytes * 2) return -1;
    for (size_t i = 0; i < expected_bytes; ++i) {
        int hi = qrng__hex_val(hex[2 * i]);
        int lo = qrng__hex_val(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return -1;
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return 0;
}

static int qrng__extract_json_string(const char *json, const char *key, char *dst, size_t dst_cap) {
    char pattern[96];
    int plen = snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    if (plen <= 0 || (size_t)plen >= sizeof(pattern)) return -1;

    const char *pos = strstr(json, pattern);
    if (!pos) return -1;
    pos += plen;
    while (*pos && (*pos == ' ' || *pos == '\t' || *pos == '\r' || *pos == '\n')) pos++;
    if (*pos != ':') return -1;
    pos++;
    while (*pos && (*pos == ' ' || *pos == '\t' || *pos == '\r' || *pos == '\n')) pos++;
    if (*pos != '"') return -1;
    pos++;

    const char *end = strchr(pos, '"');
    if (!end) return -1;
    size_t slen = (size_t)(end - pos);
    if (slen + 1 > dst_cap) return -1;
    memcpy(dst, pos, slen);
    dst[slen] = '\0';
    return (int)slen;
}

static qrng_status_t qrng__http_get_hex_field(
    const qrng_client_t *client,
    const char *path,
    const char *json_hex_key,
    uint8_t *out,
    size_t nbytes,
    char *receipt_out,
    size_t receipt_out_cap
) {
    if (!client || !out || nbytes == 0 || nbytes > (1u << 20)) return QRNG_ERR_ARGS;

    const char *host = (client->host && client->host[0]) ? client->host : "127.0.0.1";
    if (qrng__has_crlf(host) || qrng__has_crlf(client->api_key)) return QRNG_ERR_ARGS;
    uint16_t port = client->port ? client->port : 8742;
    int timeout = client->timeout_sec > 0 ? client->timeout_sec : 10;

    char port_str[16];
    snprintf(port_str, sizeof(port_str), "%u", (unsigned)port);

    struct addrinfo hints;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;

    struct addrinfo *res = NULL;
    if (getaddrinfo(host, port_str, &hints, &res) != 0 || !res) {
        return QRNG_ERR_CONNECT;
    }

    int fd = -1;
    for (struct addrinfo *ai = res; ai != NULL; ai = ai->ai_next) {
        fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;

        struct timeval tv;
        tv.tv_sec = timeout;
        tv.tv_usec = 0;
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

        if (connect(fd, ai->ai_addr, ai->ai_addrlen) == 0) {
            break;
        }
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    if (fd < 0) return QRNG_ERR_CONNECT;

    char req[1024];
    int req_len = 0;
    if (client->api_key && client->api_key[0] != '\0') {
        req_len = snprintf(
            req,
            sizeof(req),
            "GET %s HTTP/1.1\r\n"
            "Host: %s:%u\r\n"
            "Authorization: Bearer %s\r\n"
            "Connection: close\r\n\r\n",
            path, host, (unsigned)port, client->api_key
        );
    } else {
        req_len = snprintf(
            req,
            sizeof(req),
            "GET %s HTTP/1.1\r\n"
            "Host: %s:%u\r\n"
            "Connection: close\r\n\r\n",
            path, host, (unsigned)port
        );
    }
    if (req_len <= 0 || (size_t)req_len >= sizeof(req)) {
        close(fd);
        return QRNG_ERR_ARGS;
    }

    size_t sent = 0;
    while (sent < (size_t)req_len) {
        ssize_t w = send(fd, req + sent, (size_t)req_len - sent, 0);
        if (w <= 0) {
            close(fd);
            return QRNG_ERR_IO;
        }
        sent += (size_t)w;
    }

    size_t max_resp = nbytes * 2 + 65536;
    size_t cap = nbytes * 2 + 4096;
    char *buf = (char *)malloc(cap);
    if (!buf) {
        close(fd);
        return QRNG_ERR_ALLOC;
    }
    size_t total = 0;
    for (;;) {
        if (total >= max_resp) {
            qrng_secure_zero(buf, total);
            free(buf);
            close(fd);
            return QRNG_ERR_PARSE;
        }
        if (total + 1024 >= cap) {
            size_t new_cap = cap * 2;
            if (new_cap > max_resp + 1) new_cap = max_resp + 1;
            char *grown = (char *)realloc(buf, new_cap);
            if (!grown) {
                qrng_secure_zero(buf, total);
                free(buf);
                close(fd);
                return QRNG_ERR_ALLOC;
            }
            buf = grown;
            cap = new_cap;
        }
        ssize_t r = recv(fd, buf + total, cap - total - 1, 0);
        if (r < 0) {
            qrng_secure_zero(buf, total);
            free(buf);
            close(fd);
            return QRNG_ERR_IO;
        }
        if (r == 0) break;
        total += (size_t)r;
    }
    close(fd);
    buf[total] = '\0';

    int http_status = 0;
    if (sscanf(buf, "HTTP/%*d.%*d %d", &http_status) != 1) {
        qrng_secure_zero(buf, total);
        free(buf);
        return QRNG_ERR_PARSE;
    }
    if (http_status == 503) {
        qrng_secure_zero(buf, total);
        free(buf);
        return QRNG_ERR_POOL_EXHAUSTED;
    }
    if (http_status == 401) {
        qrng_secure_zero(buf, total);
        free(buf);
        return QRNG_ERR_UNAUTHORIZED;
    }
    if (http_status != 200) {
        qrng_secure_zero(buf, total);
        free(buf);
        return QRNG_ERR_HTTP_STATUS;
    }

    const char *body = strstr(buf, "\r\n\r\n");
    if (!body) {
        qrng_secure_zero(buf, total);
        free(buf);
        return QRNG_ERR_PARSE;
    }
    body += 4;

    if (receipt_out && receipt_out_cap > 0) {
        receipt_out[0] = '\0';
        (void)qrng__extract_json_string(body, "receipt_sha256", receipt_out, receipt_out_cap);
    }

    size_t hex_cap = nbytes * 2 + 16;
    char *hex_buf = (char *)malloc(hex_cap);
    if (!hex_buf) {
        qrng_secure_zero(buf, total);
        free(buf);
        return QRNG_ERR_ALLOC;
    }
    int hex_len = qrng__extract_json_string(body, json_hex_key, hex_buf, hex_cap);
    qrng_status_t st = QRNG_OK;
    if (hex_len < 0 || qrng__decode_hex(hex_buf, (size_t)hex_len, out, nbytes) != 0) {
        st = QRNG_ERR_PARSE;
    }

    qrng_secure_zero(hex_buf, hex_cap);
    free(hex_buf);
    qrng_secure_zero(buf, total);
    free(buf);
    return st;
}

qrng_status_t qrng_fetch_bytes(
    const qrng_client_t *client,
    uint8_t *out,
    size_t nbytes,
    char *receipt_out,
    size_t receipt_out_cap
) {
    char path[128];
    snprintf(path, sizeof(path), "/v1/random?bytes=%zu&format=hex", nbytes);
    return qrng__http_get_hex_field(client, path, "value", out, nbytes, receipt_out, receipt_out_cap);
}

qrng_status_t qrng_fetch_seed(
    const qrng_client_t *client,
    uint8_t *out,
    size_t nbytes,
    char *receipt_out,
    size_t receipt_out_cap
) {
    char path[128];
    snprintf(path, sizeof(path), "/v1/seed?bytes=%zu", nbytes);
    return qrng__http_get_hex_field(client, path, "seed_hex", out, nbytes, receipt_out, receipt_out_cap);
}

#endif /* QRNG_FWHT_IMPLEMENTATION */
#endif /* QRNG_FWHT_H */
