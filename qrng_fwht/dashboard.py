"""Self-contained live web dashboard HTML for the `qrng serve` QEaaS daemon."""

from __future__ import annotations

DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>qrng-fwht — Quantum Entropy Control Panel</title>
<style>
  :root {
    --bg: #0b0e14;
    --surface: #121722;
    --surface-2: #181f2e;
    --border: #242e42;
    --text: #e6edf7;
    --muted: #8b9bb4;
    --accent: #38bdf8;
    --green: #22c55e;
    --amber: #f59e0b;
    --red: #ef4444;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    font-size: 14px;
    line-height: 1.5;
  }
  header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 16px 24px;
    border-bottom: 1px solid var(--border);
    background: var(--surface);
    position: sticky;
    top: 0;
    z-index: 10;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .brand h1 { margin: 0; font-size: 16px; font-weight: 600; letter-spacing: -0.01em; }
  .brand .sub { font-size: 12px; color: var(--muted); font-family: var(--mono); }
  .pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600;
    font-family: var(--mono); border: 1px solid var(--border);
  }
  .pill.ok { color: var(--green); border-color: rgba(34,197,94,0.35); background: rgba(34,197,94,0.1); }
  .pill.warn { color: var(--amber); border-color: rgba(245,158,11,0.35); background: rgba(245,158,11,0.1); }
  .pill.err { color: var(--red); border-color: rgba(239,68,68,0.35); background: rgba(239,68,68,0.1); }
  .dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; }
  main { max-width: 1180px; margin: 0 auto; padding: 24px; display: grid; gap: 20px; }
  .grid-4 { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px; }
  @media (max-width: 900px) { .grid-4, .grid-2 { grid-template-columns: 1fr; } }
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 18px;
  }
  .card h2 {
    margin: 0 0 12px 0; font-size: 13px; text-transform: uppercase;
    letter-spacing: 0.06em; color: var(--muted); font-weight: 600;
    display: flex; justify-content: space-between; align-items: center;
  }
  .kpi-val { font-family: var(--mono); font-size: 24px; font-weight: 700; color: var(--text); }
  .kpi-sub { font-family: var(--mono); font-size: 12px; color: var(--muted); margin-top: 4px; }
  .bar-track {
    height: 8px; background: var(--surface-2); border-radius: 999px;
    overflow: hidden; margin-top: 10px; border: 1px solid var(--border);
  }
  .bar-fill { height: 100%; background: var(--accent); transition: width 0.3s ease; }
  .row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin-bottom: 10px; }
  button {
    background: var(--surface-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 7px 12px; font-size: 13px; font-weight: 500;
    cursor: pointer; transition: border-color 0.15s, background 0.15s;
  }
  button:hover { border-color: var(--accent); background: #1e283b; }
  button.primary { background: rgba(56,189,248,0.16); border-color: rgba(56,189,248,0.5); color: #7dd3fc; }
  button.primary:hover { background: rgba(56,189,248,0.26); }
  input, select {
    background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 6px 10px; font-size: 13px; font-family: var(--mono);
  }
  pre {
    margin: 10px 0 0 0; padding: 12px; border-radius: 8px;
    background: var(--bg); border: 1px solid var(--border);
    font-family: var(--mono); font-size: 12px; color: #cbd5e1;
    overflow-x: auto; white-space: pre-wrap; word-break: break-all;
    max-height: 280px; overflow-y: auto;
  }
  table { width: 100%; border-collapse: collapse; font-family: var(--mono); font-size: 12px; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; }
  .auth-bar { display: flex; align-items: center; gap: 8px; }
  .small { font-size: 11px; color: var(--muted); font-family: var(--mono); }
</style>
</head>
<body>
<header>
  <div class="brand">
    <div>
      <h1>qrng-fwht &mdash; Quantum Entropy-as-a-Service</h1>
      <div class="sub">NIST SP 800-90A/B/C RBG3 &bull; FWHT Crosstalk Audit &bull; HKDF Host-Conditioned &bull; Fail-Closed</div>
    </div>
  </div>
  <div class="auth-bar">
    <input id="apiKeyInput" type="password" placeholder="Optional Bearer token" style="width:170px" onchange="refreshAll()" />
    <span id="statusPill" class="pill warn"><span class="dot"></span>CONNECTING</span>
  </div>
</header>

<main>
  <section class="grid-4">
    <div class="card">
      <h2>Quantum Pool</h2>
      <div class="kpi-val" id="kpiPool">--</div>
      <div class="kpi-sub" id="kpiReseeds">-- fresh 256-bit reseeds</div>
      <div class="bar-track"><div id="poolBar" class="bar-fill" style="width:0%"></div></div>
    </div>
    <div class="card">
      <h2>Hardware Provenance</h2>
      <div class="kpi-val" id="kpiBackend" style="font-size:18px">--</div>
      <div class="kpi-sub" id="kpiJob">job_id: --</div>
      <div class="kpi-sub" id="kpiReceipt">receipt: --</div>
    </div>
    <div class="card">
      <h2>RBG3 Engine</h2>
      <div class="kpi-val" id="kpiEpoch">Epoch --</div>
      <div class="kpi-sub" id="kpiServed">-- reqs / -- B served</div>
      <div class="kpi-sub" id="kpiRefill">auto-refill: --</div>
    </div>
    <div class="card">
      <h2>Attestation &amp; Audit</h2>
      <div class="kpi-val" id="kpiLedgerBadge" style="font-size:18px">--</div>
      <div class="kpi-sub" id="kpiEd25519">Ed25519: --</div>
      <div class="kpi-sub" id="kpiHealth90b">SP 800-90B: --</div>
    </div>
  </section>

  <section class="grid-2">
    <div class="card">
      <h2>
        <span>Everyday Quantum Keygen &amp; Tokens</span>
        <span class="small" id="genLatency"></span>
      </h2>
      <div class="row">
        <button class="primary" onclick="genRandom(32, false)">32B Hex Token</button>
        <button onclick="genRandom(32, true)">32B Fresh RBG3 Seed</button>
        <button onclick="genUuid()">UUID v4</button>
        <button onclick="genKey('ssh-ed25519')">SSH Ed25519</button>
        <button onclick="genKey('wireguard')">WireGuard X25519</button>
        <button onclick="genKey('rsa')">RSA-2048</button>
        <button onclick="genKey('ml-kem')">ML-KEM-768 (PQC)</button>
        <button onclick="genKey('api-key')">API Key</button>
        <button onclick="genKey('passphrase')">128-bit Passphrase</button>
      </div>
      <div class="row">
        <button onclick="copyOut('genOutput')">Copy Output</button>
        <button id="refillBtn" onclick="triggerRefill()">Trigger Background Refill</button>
      </div>
      <pre id="genOutput">Click any generator above to request live quantum-seeded output with cryptographic provenance.</pre>
    </div>

    <div class="card">
      <h2>
        <span>Quantum Differential Privacy Playground</span>
        <span class="small">53-bit open-interval (0,1)</span>
      </h2>
      <div class="row">
        <label class="small">Mechanism
          <select id="dpMech">
            <option value="laplace">Laplace (&epsilon;-DP)</option>
            <option value="gaussian">Gaussian (&epsilon;,&delta;-DP)</option>
          </select>
        </label>
        <label class="small">True Value <input id="dpVal" type="number" step="any" value="1420" style="width:90px" /></label>
        <label class="small">Sensitivity <input id="dpSens" type="number" step="any" value="1.0" style="width:70px" /></label>
        <label class="small">&epsilon; <input id="dpEps" type="number" step="any" value="0.5" style="width:65px" /></label>
        <label class="small">&delta; <input id="dpDelta" type="number" step="any" value="0.00001" style="width:85px" /></label>
      </div>
      <div class="row">
        <button class="primary" onclick="runDP()">Privatize Value</button>
        <button onclick="copyOut('dpOutput')">Copy JSON</button>
      </div>
      <pre id="dpOutput">Enter an aggregate count or metric and click "Privatize Value" to add quantum-seeded DP noise.</pre>
    </div>
  </section>

  <section class="card">
    <h2>
      <span>Ed25519-Signed Hash-Chained Reseed Ledger (/v1/ledger)</span>
      <button onclick="refreshAll()">Refresh</button>
    </h2>
    <div style="overflow-x:auto">
      <table>
        <thead>
          <tr>
            <th>Epoch</th>
            <th>Timestamp (UTC)</th>
            <th>Reason</th>
            <th>Backend</th>
            <th>Pool Left</th>
            <th>Entry SHA-256</th>
            <th>Ed25519 Sig</th>
          </tr>
        </thead>
        <tbody id="ledgerBody">
          <tr><td colspan="7" class="small">Loading ledger...</td></tr>
        </tbody>
      </table>
    </div>
  </section>
</main>

<script>
function authHeaders() {
  const tok = document.getElementById('apiKeyInput').value.trim();
  const h = { 'Accept': 'application/json' };
  if (tok) h['Authorization'] = 'Bearer ' + tok;
  return h;
}

async function apiFetch(path, opts = {}) {
  const t0 = performance.now();
  const headers = Object.assign(authHeaders(), opts.headers || {});
  const res = await fetch(path, Object.assign({}, opts, { headers }));
  const ms = (performance.now() - t0).toFixed(2);
  const text = await res.text();
  let data;
  try { data = JSON.parse(text); } catch { data = { raw: text }; }
  return { ok: res.ok, status: res.status, ms, data };
}

function setPill(cls, text) {
  const el = document.getElementById('statusPill');
  el.className = 'pill ' + cls;
  el.innerHTML = '<span class="dot"></span>' + text;
}

async function refreshAll() {
  const h = await apiFetch('/v1/health');
  if (!h.data || !h.data.service) {
    setPill('err', 'OFFLINE');
    return;
  }
  const d = h.data;
  if (d.status === 'ok') setPill('ok', 'HEALTHY (RBG3)');
  else setPill('err', 'DEPLETED (FAIL-CLOSED 503)');

  document.getElementById('kpiPool').textContent = (d.pool_remaining_bytes || 0).toLocaleString() + ' B';
  const reseeds = Math.floor((d.pool_remaining_bytes || 0) / (d.reseed_bytes_required || 32));
  document.getElementById('kpiReseeds').textContent = reseeds.toLocaleString() + ' fresh 256-bit reseeds left';
  const initB = d.pool_initial_bytes || Math.max(d.pool_remaining_bytes || 1, 1);
  const pct = Math.min(100, Math.round(100 * (d.pool_remaining_bytes || 0) / initB));
  document.getElementById('poolBar').style.width = pct + '%';

  document.getElementById('kpiBackend').textContent = d.backend_name || 'unknown';
  document.getElementById('kpiJob').textContent = 'job_id: ' + (d.ibm_job_id || 'local-sim');
  document.getElementById('kpiReceipt').textContent = 'receipt: ' + (d.receipt_sha256 ? d.receipt_sha256.slice(0, 16) + '...' : 'n/a') + (d.receipt_verified ? ' [OK]' : '');

  document.getElementById('kpiEpoch').textContent = 'Epoch #' + d.reseed_epoch;
  document.getElementById('kpiServed').textContent = (d.requests_served || 0).toLocaleString() + ' reqs / ' + (d.bytes_served || 0).toLocaleString() + ' B';
  const rf = d.auto_refill || {};
  document.getElementById('kpiRefill').textContent = 'auto-refill: ' + (rf.enabled ? (rf.in_progress ? 'RUNNING...' : 'ON (<' + rf.threshold_bytes + ' B)') : 'OFF');

  document.getElementById('kpiEd25519').textContent = 'Ed25519: ' + (d.attestation_key_fingerprint || '--') + '...';

  const rec = await apiFetch('/v1/receipt');
  if (rec.ok && rec.data && rec.data.metadata && rec.data.metadata.sp800_90b_health_tests) {
    const ht = rec.data.metadata.sp800_90b_health_tests;
    document.getElementById('kpiHealth90b').textContent = 'SP 800-90B: ' + (ht.passed ? 'PASS' : 'FAIL') + ' (' + (ht.passed_channels ? ht.passed_channels.length : '?') + '/' + ht.num_channels + ' ch)';
  } else {
    document.getElementById('kpiHealth90b').textContent = 'SP 800-90B: receipt v1';
  }

  const led = await apiFetch('/v1/ledger');
  if (led.ok && led.data && Array.isArray(led.data.entries)) {
    document.getElementById('kpiLedgerBadge').textContent = led.data.chain_verified ? 'CHAIN VERIFIED' : 'CHAIN ERROR';
    document.getElementById('kpiLedgerBadge').style.color = led.data.chain_verified ? 'var(--green)' : 'var(--red)';
    const rows = led.data.entries.slice(-12).reverse().map(e => `
      <tr>
        <td>#${e.epoch}</td>
        <td>${e.timestamp_utc}</td>
        <td>${e.reason}</td>
        <td>${e.backend_name}</td>
        <td>${Number(e.pool_remaining_bytes).toLocaleString()} B</td>
        <td>${String(e.entry_hash).slice(0, 16)}...</td>
        <td>${String(e.ed25519_signature_b64).slice(0, 14)}...</td>
      </tr>
    `).join('');
    document.getElementById('ledgerBody').innerHTML = rows || '<tr><td colspan="7" class="small">No entries yet.</td></tr>';
  }
}

async function genRandom(bytes, pr) {
  const path = pr ? `/v1/seed?bytes=${bytes}` : `/v1/random?bytes=${bytes}&format=hex`;
  const r = await apiFetch(path);
  document.getElementById('genLatency').textContent = `HTTP ${r.status} in ${r.ms} ms`;
  document.getElementById('genOutput').textContent = JSON.stringify(r.data, null, 2);
  refreshAll();
}

async function genUuid() {
  const r = await apiFetch('/v1/uuid?count=3');
  document.getElementById('genLatency').textContent = `HTTP ${r.status} in ${r.ms} ms`;
  document.getElementById('genOutput').textContent = JSON.stringify(r.data, null, 2);
  refreshAll();
}

async function genKey(kind) {
  document.getElementById('genLatency').textContent = 'Generating ' + kind + '...';
  document.getElementById('genOutput').textContent = 'Sampling audited quantum entropy & generating ' + kind + '...';
  const r = await apiFetch(`/v1/keygen/${kind}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ comment: 'dashboard@qrng-fwht', prefix: 'qrng_live_', words: 16 })
  });
  document.getElementById('genLatency').textContent = `HTTP ${r.status} in ${r.ms} ms`;
  document.getElementById('genOutput').textContent = JSON.stringify(r.data, null, 2);
  refreshAll();
}

async function runDP() {
  const mech = document.getElementById('dpMech').value;
  const payload = {
    value: parseFloat(document.getElementById('dpVal').value),
    sensitivity: parseFloat(document.getElementById('dpSens').value),
    epsilon: parseFloat(document.getElementById('dpEps').value),
    delta: parseFloat(document.getElementById('dpDelta').value),
    count: 3
  };
  const r = await apiFetch(`/v1/dp/${mech}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
  document.getElementById('dpOutput').textContent = JSON.stringify(r.data, null, 2);
  refreshAll();
}

async function triggerRefill() {
  const r = await apiFetch('/v1/refill', { method: 'POST' });
  document.getElementById('genLatency').textContent = `Refill HTTP ${r.status} in ${r.ms} ms`;
  document.getElementById('genOutput').textContent = JSON.stringify(r.data, null, 2);
  setTimeout(refreshAll, 1500);
}

function copyOut(id) {
  const text = document.getElementById(id).textContent;
  navigator.clipboard.writeText(text);
}

refreshAll();
setInterval(refreshAll, 5000);
</script>
</body>
</html>
"""
