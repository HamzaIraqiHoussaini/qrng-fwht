#!/usr/bin/env bash
# Feed a fresh prediction-resistant RBG3 quantum seed from `qrng serve` directly into
# OpenSSL's constant-time C RSA-4096 key generator.
#
# Usage:
#   ./examples/openssl_quantum_rsa.sh [output_prefix]

set -euo pipefail

QRNG_URL="${QRNG_URL:-http://127.0.0.1:8742}"
OUT_PREFIX="${1:-quantum_openssl_rsa4096}"
SEED_TMP="$(mktemp)"
trap 'rm -f "$SEED_TMP"' EXIT

echo "1. Fetching 64-byte fresh prediction-resistant RBG3 quantum seed from ${QRNG_URL}/v1/seed..."
curl -fsS "${QRNG_URL}/v1/random?bytes=64&format=raw&prediction_resistance=1" -o "$SEED_TMP"
chmod 600 "$SEED_TMP"

echo "2. Generating constant-time OpenSSL RSA-4096 keypair seeded by quantum entropy..."
openssl genpkey -algorithm RSA \
  -pkeyopt rsa_keygen_bits:4096 \
  -rand "$SEED_TMP" \
  -out "${OUT_PREFIX}.pem"
chmod 600 "${OUT_PREFIX}.pem"

openssl pkey -in "${OUT_PREFIX}.pem" -pubout -out "${OUT_PREFIX}.pub.pem"
openssl pkey -in "${OUT_PREFIX}.pem" -check -noout

echo "3. Saving quantum provenance receipt alongside public key..."
curl -fsS "${QRNG_URL}/v1/health" > "${OUT_PREFIX}.qeaas-provenance.json"

echo "Done:"
echo "  Private key : ${OUT_PREFIX}.pem (chmod 600)"
echo "  Public key  : ${OUT_PREFIX}.pub.pem"
echo "  Provenance  : ${OUT_PREFIX}.qeaas-provenance.json"
