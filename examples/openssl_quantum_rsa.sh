#!/usr/bin/env bash
# Feed a fresh prediction-resistant RBG3 quantum seed from `qrng serve` directly into
# OpenSSL's constant-time C RSA-4096 key generator.
#
# Usage:
#   ./examples/openssl_quantum_rsa.sh [output_prefix]

set -euo pipefail
umask 077

QRNG_URL="${QRNG_URL:-http://127.0.0.1:8742}"
OUT_PREFIX="${1:-quantum_openssl_rsa4096}"
SEED_TMP="$(mktemp)"

cleanup() {
  if [ -f "$SEED_TMP" ]; then
    dd if=/dev/zero of="$SEED_TMP" bs=64 count=1 conv=notrunc 2>/dev/null || true
    rm -f "$SEED_TMP"
  fi
}
trap cleanup EXIT

AUTH_ARGS=()
if [ -n "${QRNG_API_KEY:-}" ]; then
  AUTH_ARGS=(-H "Authorization: Bearer ${QRNG_API_KEY}")
fi

echo "1. Fetching 64-byte fresh prediction-resistant RBG3 quantum seed from ${QRNG_URL}/v1/random..."
curl -fsS "${AUTH_ARGS[@]}" "${QRNG_URL}/v1/random?bytes=64&format=raw&prediction_resistance=1" -o "$SEED_TMP"

echo "2. Generating constant-time OpenSSL RSA-4096 keypair seeded by quantum entropy..."
openssl genpkey -algorithm RSA \
  -pkeyopt rsa_keygen_bits:4096 \
  -rand "$SEED_TMP" \
  -out "${OUT_PREFIX}.pem"

openssl pkey -in "${OUT_PREFIX}.pem" -pubout -out "${OUT_PREFIX}.pub.pem"
chmod 644 "${OUT_PREFIX}.pub.pem"
openssl pkey -in "${OUT_PREFIX}.pem" -check -noout

echo "3. Saving quantum provenance receipt alongside public key..."
curl -fsS "${QRNG_URL}/v1/health" > "${OUT_PREFIX}.qeaas-provenance.json"
chmod 644 "${OUT_PREFIX}.qeaas-provenance.json"

echo "Done:"
echo "  Private key : ${OUT_PREFIX}.pem (chmod 600, created under umask 077)"
echo "  Public key  : ${OUT_PREFIX}.pub.pem"
echo "  Provenance  : ${OUT_PREFIX}.qeaas-provenance.json"
