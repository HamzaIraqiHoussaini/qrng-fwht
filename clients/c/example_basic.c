/*
 * Minimal zero-dependency C11 example fetching 32 audited quantum bytes
 * and a fresh 64-byte RBG3 seed from a local `qrng serve` daemon.
 */
#define QRNG_FWHT_IMPLEMENTATION
#include "qrng_fwht.h"

#include <stdio.h>
#include <stdlib.h>

static void print_hex(const uint8_t *buf, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        printf("%02x", buf[i]);
    }
    printf("\n");
}

int main(void) {
    const char *host = getenv("QRNG_HOST");
    const char *port_env = getenv("QRNG_PORT");
    const char *api_key = getenv("QRNG_API_KEY");
    uint16_t port = port_env ? (uint16_t)atoi(port_env) : 8742;

    qrng_client_t client;
    qrng_client_init(&client, host, port, api_key);

    uint8_t key[32];
    char receipt[128];
    qrng_status_t st = qrng_fetch_bytes(&client, key, sizeof(key), receipt, sizeof(receipt));
    if (st != QRNG_OK) {
        fprintf(stderr, "qrng_fetch_bytes failed: %s\n", qrng_strerror(st));
        return 1;
    }

    printf("Quantum 256-bit key : ");
    print_hex(key, sizeof(key));
    printf("Audit receipt SHA256: %s\n", receipt);

    /* Always scrub secret material from RAM when done. */
    qrng_secure_zero(key, sizeof(key));
    return 0;
}
