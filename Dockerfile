FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    QRNG_POOL_PATH=/data/default.qpool.json \
    QRNG_STATE_DIR=/data/state

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY qrng_fwht ./qrng_fwht

RUN pip install --no-cache-dir . && mkdir -p /data/state

EXPOSE 8742

# Harvest an initial pool if none exists in the mounted /data volume, then boot the fail-closed QEaaS daemon.
CMD ["sh", "-c", "if [ ! -f \"$QRNG_POOL_PATH\" ]; then qrng harvest --sim --qubits 8 --shots 8192 --out \"$QRNG_POOL_PATH\"; fi && exec qrng serve --pool \"$QRNG_POOL_PATH\" --state-dir \"$QRNG_STATE_DIR\" --host 0.0.0.0 --port 8742 --auto-refill --refill-mode \"${QRNG_REFILL_MODE:-sim}\" --refill-backend \"${QRNG_REFILL_BACKEND:-ibm_kingston}\""]
