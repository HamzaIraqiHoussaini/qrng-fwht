/*
 * Constant-time OpenSSL 3 RSA-2048/4096 keygen seeded directly from `qrng serve` (/v1/seed).
 *
 * Build (macOS Homebrew OpenSSL or Linux libssl-dev):
 *   cc -std=c11 -O2 -Wall -Wextra -Werror example_openssl_rsa.c $(pkg-config --cflags --libs openssl) -o example_openssl_rsa
 */
#define QRNG_FWHT_IMPLEMENTATION
#include "qrng_fwht.h"

#include <openssl/evp.h>
#include <openssl/pem.h>
#include <openssl/rand.h>
#include <openssl/rsa.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    unsigned int bits = (argc > 1) ? (unsigned int)atoi(argv[1]) : 2048;
    if (bits < 2048) bits = 2048;

    const char *host = getenv("QRNG_HOST");
    const char *port_env = getenv("QRNG_PORT");
    const char *api_key = getenv("QRNG_API_KEY");
    uint16_t port = port_env ? (uint16_t)atoi(port_env) : 8742;

    qrng_client_t client;
    qrng_client_init(&client, host, port, api_key);

    uint8_t quantum_seed[64];
    char receipt[128];
    qrng_status_t st = qrng_fetch_seed(&client, quantum_seed, sizeof(quantum_seed), receipt, sizeof(receipt));
    if (st != QRNG_OK) {
        fprintf(stderr, "ERROR: Failed to fetch audited quantum seed: %s\n", qrng_strerror(st));
        return 1;
    }

    /* Mix 512 bits of FWHT-audited quantum entropy into OpenSSL's CSPRNG, then wipe RAM. */
    RAND_add(quantum_seed, (int)sizeof(quantum_seed), (double)sizeof(quantum_seed));
    qrng_secure_zero(quantum_seed, sizeof(quantum_seed));

    EVP_PKEY *pkey = EVP_RSA_gen(bits);
    if (!pkey) {
        fprintf(stderr, "ERROR: EVP_RSA_gen(%u) failed.\n", bits);
        return 1;
    }

    EVP_PKEY_CTX *check_ctx = EVP_PKEY_CTX_new(pkey, NULL);
    int valid = (check_ctx && EVP_PKEY_check(check_ctx) == 1);
    EVP_PKEY_CTX_free(check_ctx);
    if (!valid) {
        fprintf(stderr, "ERROR: Generated RSA key failed EVP_PKEY_check.\n");
        EVP_PKEY_free(pkey);
        return 1;
    }

    printf("Generated constant-time OpenSSL RSA-%u keypair [EVP_PKEY_check=PASS]\n", bits);
    printf("Quantum audit receipt SHA-256: %s\n", receipt);
    EVP_PKEY_free(pkey);
    return 0;
}
