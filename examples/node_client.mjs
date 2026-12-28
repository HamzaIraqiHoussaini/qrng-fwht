// Zero-dependency Node.js (v18+) client for a running `qrng serve` QEaaS daemon.
// Run: node examples/node_client.mjs

const BASE_URL = process.env.QRNG_URL || "http://127.0.0.1:8742";
const HEADERS = { Accept: "application/json", "Content-Type": "application/json" };
if (process.env.QRNG_API_KEY) {
  HEADERS.Authorization = `Bearer ${process.env.QRNG_API_KEY}`;
}

async function main() {
  const health = await fetch(`${BASE_URL}/v1/health`, { headers: HEADERS }).then((r) => r.json());
  console.log("QEaaS Health :", {
    status: health.status,
    backend: health.backend_name,
    ibmJobId: health.ibm_job_id,
    poolRemainingBytes: health.pool_remaining_bytes,
  });

  const rand = await fetch(`${BASE_URL}/v1/random?bytes=32&format=hex`, { headers: HEADERS }).then((r) => r.json());
  console.log("32B Quantum  :", rand.value, `(epoch=${rand.reseed_epoch})`);

  const key = await fetch(`${BASE_URL}/v1/keygen/api-key`, {
    method: "POST",
    headers: HEADERS,
    body: JSON.stringify({ prefix: "node_live_", bytes: 32 }),
  }).then((r) => r.json());
  console.log("API Token    :", key.token, `(key_id=${key.key_id})`);

  const dp = await fetch(`${BASE_URL}/v1/dp/laplace`, {
    method: "POST",
    headers: HEADERS,
    body: JSON.stringify({ value: 1420, sensitivity: 1.0, epsilon: 0.5, count: 1 }),
  }).then((r) => r.json());
  console.log("DP Laplace   :", dp.results[0]);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
