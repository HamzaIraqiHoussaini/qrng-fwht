# `qrng-fwht` — Quantum True RNG, FWHT Weight-3 Crosstalk Auditor & Hybrid CSPRNG

[![CI](https://github.com/HamzaIraqiHoussaini/qrng-fwht/actions/workflows/ci.yml/badge.svg)](https://github.com/HamzaIraqiHoussaini/qrng-fwht/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An end-to-end **Quantum True Random Number Generator (QRNG)**, **Fast Walsh-Hadamard Transform (FWHT) multi-qubit crosstalk auditor**, and **NIST SP 800-90B/C RBG3 Hybrid Quantum Entropy Daemon** validated on IBM’s 156-qubit Heron r2 processors (`ibm_kingston` & `ibm_fez`).

![Audited Quantum Entropy Extraction & Multi-Chip Crosstalk Spectroscopy on IBM Heron QPUs](docs/figures/qrng_fwht_fig1.png)

---

## For Cybersecurity Practitioners & Cryptographic Engineers

### Does `qrng-fwht` replace RSA?
**Short answer — be precise about the layer:**
- **Algorithm layer:** `qrng-fwht` does **not** replace the RSA mathematical primitive itself; **Post-Quantum Cryptography (NIST FIPS 203 ML-KEM / Kyber, FIPS 204 ML-DSA)** replaces RSA against future quantum computers running Shor’s algorithm.
- **Entropy / Key-Generation layer (what `qrng-fwht` replaces & hardens):** Every classical **RSA-2048/4096**, **TLS/X.509**, **SSH Ed25519**, **WireGuard**, and **Post-Quantum ML-KEM** key is only as strong as the randomness that generated it. Weak, biased, or cloned-VM RNGs cause catastrophic real-world breaks (e.g. [Heninger et al. 2012](https://factorable.net/) Batch-GCD shared-prime RSA factoring, or distorted LWE error polynomials in ML-KEM). `qrng-fwht` replaces unaudited RNG seeding with **physically audited, Toeplitz-extracted quantum entropy mixed with your OS CSPRNG**.

| Security Threat | Raw / Unaudited RNG (or Raw QPU) | `qrng-fwht` (`SP 800-90B/C RBG3`) |
| :--- | :--- | :--- |
| **Shared-prime RSA factoring (Batch-GCD)** | Vulnerable under low-entropy / VM-snapshot RNGs | **Immune** (`0%` factored in live lab) — atomic zero-reuse pool + `HKDF(Q \|\| OS \|\| K_host)` |
| **Biased QPU readout hurting PQC (ML-KEM $\text{CBD}_2$)** | **FAIL** ($\chi^2 = 634.7, p = 4.8\times 10^{-136}$ at $p_1 = 0.646$) | **PASS** ($\chi^2 = 3.13, p = 0.54$) via disjoint FWHT + FFT Toeplitz ($\varepsilon \le 2^{-64}$) |
| **Cloud QPU provider logs / compromises shots** | Cloud operator can replay raw measurements | **Mitigated** — `K_host` (`chmod 0600`) + OS CSPRNG never leave your host; security never drops below OS CSPRNG |
| **Stuck / degraded hardware channel** | Silent biased output | **Fail-closed** — SP 800-90B RCT/APT auto-drops degraded qubits (79/80 pass on `ibm_kingston`) & returns `HTTP 503` if pool empties |
| **Audit / compliance provenance** | "Trust the black box" | **Verifiable** — SHA-256 hardware receipts + Ed25519 hash-chained `/v1/ledger` + `.keyreceipt.json` (public fingerprints only) |

![Classical PRNG vs Raw QPU vs qrng-fwht Comparison](docs/figures/classical_vs_quantum_rng.png)

### 5 Practical Cybersecurity Workflows (Copy-Paste)

1. **Generate Quantum-Seeded RSA-4096 Keys with Constant-Time OpenSSL / Go / Rust / C**
   *(Uses production constant-time crypto libraries for prime/key math, seeded directly from `qrng-fwht` so there are zero timing side channels.)*
   ```bash
   # Start local fail-closed RBG3 daemon (supports QRNG_API_KEY Bearer auth)
   qrng serve --pool ~/.qrng_fwht/default.qpool.json --port 8742 --auto-refill

   # OpenSSL 3 RSA-4096 seeded via /v1/seed (writes encrypted/restricted key + scrubs seed)
   ./examples/openssl_quantum_rsa.sh

   # Or C11 + OpenSSL EVP_RSA_gen / Go crypto/rsa / Rust rsa crate:
   # See clients/c/example_openssl_rsa.c, examples/go_rsa_client.go, clients/rust/examples/rsa_keygen.rs
   ```

2. **Generate Post-Quantum (NIST FIPS 203 ML-KEM-768/1024), SSH, WireGuard & API Keys**
   ```bash
   qrng keygen ml-kem      --server http://127.0.0.1:8742 --param-set 768
   qrng keygen ssh-ed25519 --server http://127.0.0.1:8742 --out ~/.ssh/id_ed25519_quantum
   qrng keygen wireguard   --server http://127.0.0.1:8742
   qrng keygen rsa         --server http://127.0.0.1:8742 --bits 4096 --out ./ca_root_rsa4096
   qrng keygen api-key     --server http://127.0.0.1:8742 --prefix prod_sec_
   ```

3. **Run the Interactive Weak-RNG Attack Lab (Red/Blue Team Demo)**
   ```bash
   # Live demo: factors weak-RNG RSA keys via Batch-GCD in milliseconds while qrng-fwht keys resist,
   # and measures raw biased QPU vs. Toeplitz-extracted NIST FIPS 203 ML-KEM CBD_2 chi-square failure:
   qrng crypto-lab --server http://127.0.0.1:8742
   ```

4. **Verify Hardware Receipts & Ed25519 Hash-Chained Reseed Ledger (Forensics / Compliance)**
   ```bash
   qrng verify ~/.qrng_fwht/default.qreceipt.json
   curl -s http://127.0.0.1:8742/v1/ledger | python3 -m json.tool
   ```

5. **Run as a Hardened Container / Sidecar Daemon**
   ```bash
   # Runs as non-root `qrng` user, strict `chmod 0700 /data`, POSIX flock zero-reuse locking,
   # CSP/nosniff/DENY headers, fail-closed HTTP 503 on pool exhaustion
   QRNG_API_KEY="$(openssl rand -hex 32)" docker compose up -d
   ```

---

## Key Capabilities

1. **Exact FWHT & Connected Cumulant Crosstalk Auditing (`qrng_fwht/fwht_audit.py`)**
   - Decomposes $n$-qubit measurement probabilities on $\{0,1\}^n$ into Walsh-Fourier Hamming-weight bands: **weight-1** (single-qubit readout / dynamic $Z$ Stark shifts), **weight-2** ($ZZ$ crosstalk), and **weight-3** ($ZZZ$ crosstalk).
   - Computes exact **2nd and 3rd connected cumulants** ($\kappa_2(a,b)$ and Ursell function $\kappa_3(a,b,c)$) directly from the Walsh spectrum to separate true irreducible multi-qubit crosstalk from factorizable single-qubit phase products.
   - Certifies a conservative **Clopper-Pearson upper bound** on $p_{\max}$ yielding an unconditional min-entropy lower bound $H_\infty^{\text{lower}}$ alongside Parseval Rényi-2 collision entropy $H_2$.

2. **4-Frame Walsh-Hadamard Weight-3 Crosstalk Filter (`run_ibm_weight3_filter.py`)**
   - A global Hahn echo ($X^{\otimes n}$) cancels all *odd*-weight $Z$ errors—eliminating both weight-1 $Z$ *and* weight-3 $ZZZ$.
   - Wrapping $(CZ)^2 = I$ blocks in the 4-frame Walsh-Hadamard sequence $(I, X_a X_b, X_b X_c, X_a X_c)$ on contiguous physical triples cancels **every weight-1 $Z$ and weight-2 $ZZ$ error to exact zero** while **coherently amplifying pure weight-3 $Z_a Z_b Z_c$ by $4\times$**.

3. **FFT-Accelerated Toeplitz Randomness Extraction (`qrng_fwht/toeplitz_fft.py`)**
   - Computes $y = (Tx) \bmod 2$ over $\mathrm{GF}(2)$ in $O((m+N)\log(m+N))$ via real FFT convolution (verified bit-for-bit against direct $\mathrm{GF}(2)$ matrix multiplication), applying the Leftover Hash Lemma with statistical distance $\varepsilon \le 2^{-64}$.

4. **Drop-In Python Generators, Audit Receipts & CLI (`qrng_fwht/quantum_random.py`, `csprng.py`, `cli.py`)**
   - `QuantumRandom(random.Random)`: Strict information-theoretic quantum bits only (blocks `.seed()`/`.getstate()`/`.setstate()`, raises `QuantumPoolExhaustedError` when empty).
   - `QuantumCSPRNG(random.Random)`: NIST SP 800-90A **HMAC-SHA256-DRBG** seeded with $\ge 256$ bits of certified quantum entropy + optional defense-in-depth OS mixing, forward secrecy (key ratcheting on every call), and helpers (`token_hex`, `token_urlsafe`, `password`, `uuid4`).
   - `QuantumAuditReceipt`: Canonical SHA-256 tamper-evident receipt binding pool bytes, Toeplitz seed hash, IBM `job_id`, FWHT/cumulant stats, and $H_\infty$ certification.
   - `qrng` CLI: `harvest`, `verify`, `status`, and `gen` with **atomic zero-reuse disk consumption** (`chmod 0600`).

---

## Real Hardware Results on IBM 156-Qubit Heron r2 Processors (`ibm_kingston` & `ibm_fez`)

### 1. Chip-Wide Parallel Walsh-Hadamard Weight-3 Spectroscopy & Active Spectator Stress (80 Qubits, Two QPUs)

We tiled both **`ibm_kingston`** and **`ibm_fez`** with **8 disjoint 5-qubit heavy-hex T-junction probes** (`40` parallel qubits per chip = **`80` physical qubits total**, **zero SWAPs**). Each tile pairs a target triple `(a, b, c)` wrapped in the 4-frame Walsh-Hadamard W3 filter with an adjacent spectator coupler `(s1, s2)` toggled between quiet `|00⟩` and `256` simultaneous active `CZ` stress gates across the chip, plus per-tile in-situ `0.045 rad/block` $ZZZ$ calibration:

| IBM Heron r2 QPU | Job ID (QPU time) | Parallel Tiles (Qubits) | Median W1 Energy Suppression | Mean In-Situ W3 Visibility | Quiet $\max\|\kappa_3\|$ (sig) | Active 256-CZ $\max\|\kappa_3\|$ (sig) | Spectator $\max\|\Delta\kappa_3\|$ (sig) | Median 95% $\|\theta_{ZZZ}\|$ Bound (Quiet / Active) |
| --- | --- | --- | ---: | ---: | --- | --- | --- | --- |
| **`ibm_kingston`** | `dcp9mm4s3rfc73biv6pg` (20s) | 8 tiles (40q) | **`296.9×`** (`0.432` $\to$ `0.036`) | **`76.6%`** (`64.7%–96.0%`) | `0.0221` ($2.83\sigma$, **0/8**) | `0.0092` ($1.18\sigma$, **0/8**) | `0.0131` ($1.19\sigma$, **0/8**) | **`≤ 1.52`** / **`≤ 1.82` mrad/CZ** |
| **`ibm_fez`** | `dcp9mtm3bgfs73e16iug` (20s) | 8 tiles (40q) | **`102.7×`** (`0.359` $\to$ `0.039`) | **`73.3%`** (`61.0%–86.7%`) | `0.0130` ($1.66\sigma$, **0/8**) | `0.0090` ($1.16\sigma$, **0/8**) | `0.0207` ($1.88\sigma$, **0/8**) | **`≤ 1.76`** / **`≤ 1.93` mrad/CZ** |

- Across **16 spatially distributed degree-3 heavy-hex junctions on two independent Heron r2 chips**, tunable couplers suppress both static and active-spectator-driven coherent weight-3 $ZZZ$ crosstalk below **~1.5–1.9 mrad per parallel CZ layer** (0/16 detections above Bonferroni $\alpha = 0.01$ with 73–77% verified local detector visibility), while unfiltered echo sequences exhibit large (`0.36–0.43`) dynamic $Z$ Stark shifts that the Walsh W3 filter suppresses by **103×–297×**.
- Full reproducible datasets (including per-qubit $T_1, T_2$, readout/CZ calibration snapshots, and OpenQASM 3 circuits) are archived in [`experiments/chip_wide_w3/`](experiments/chip_wide_w3/).

![Chip-Wide Parallel Walsh-Hadamard Weight-3 Spectroscopy across ibm_kingston and ibm_fez](experiments/chip_wide_w3/chip_wide_w3_comparison.png)

### 2. Single-Patch 8-Qubit Walsh-Hadamard W3 Filter & Milliradian Calibration (`ibm_kingston`, `job_id=dcp785e3bgfs73e13220`)

| Circuit (16,384 shots each, 16s total QPU time) | Native CZs | Weight-1 $\max\|c\|$ (unbiased energy) | Raw W2 $\max\|c\|$ | Connected $\max\|\kappa_2\|$ | Connected $\max\|\kappa_3\|$ | Parseval $H_2$ | Certified $H_\infty$ |
| --- | ---: | --- | --- | --- | --- | ---: | ---: |
| **Unfiltered 56-CZ Echo** | 56 | `0.4014` ($51.4\sigma$, `0.3212`) | `0.1438` ($18.4\sigma$, 4 sig) | `0.0165` ($2.1\sigma$, **0 sig**) | `0.0174` ($2.4\sigma$, **0 sig**) | `7.563 / 8` | `5.955` (74.4%) |
| **Walsh-Hadamard W3 Filter (native)** | 56 | **`0.0607`** ($7.8\sigma$, **`0.0056`**) | `0.0153` ($2.0\sigma$, **0 sig**) | `0.0150` ($1.9\sigma$, **0 sig**) | `0.0180` ($2.3\sigma$, **0 sig**) | **`7.990 / 8`** | **`6.671`** (83.4%) |
| **Walsh W3 Filter + Cal `0.045`/blk $ZZZ$** | 72 | `0.0693` ($8.9\sigma$, `0.0110`) | `0.0229` ($2.9\sigma$, **0 sig**) | `0.0230` ($2.9\sigma$, **0 sig**) | **`-0.1504` ($19.25\sigma$, 1 sig)** | `7.955 / 8` | `6.560` (82.0%) |

- **Factorizable illusion caught:** The $18.4\sigma$ raw weight-2 mode on `q[0,4]` vanished completely in connected $\kappa_2$ (`0 sig`), proving it was a product of single-qubit Stark shifts.
- **$57.8\times$ Stark-shift suppression:** The 4-frame Walsh filter dropped weight-1 spectral energy from `0.3212` $\to$ `0.0056` and pushed $H_2$ to **`7.990 / 8.000` bits/shot** despite 56 entangling CZ gates.
- **Calibrated weight-3 crosstalk bound:** In-situ injection of `0.045 rad/block` $Z_0 Z_3 Z_6$ on physical triple `(3, 16, 23)` produced $\kappa_3 = -0.1504$ ($19.25\sigma$, **~84–88% coherent visibility** through 72 CZs), giving a **calibrated 95% upper bound of $|\theta_{ZZZ}| \le 0.0066\text{ rad}$ per 14-CZ block ($\le 1.1\text{ mrad}$ per parallel CZ layer)**.

![Walsh-Hadamard Weight-3 Crosstalk Filter on ibm_kingston](ibm_weight3_filter.png)

### 3. Active CZ Stress & Porter-Thomas Random Circuit Sampling (`ibm_kingston`, `job_id=dcp64s4s3rfc73biqjv0`)

| Batched Circuit (16,384 shots each, 20s QPU time) | Native CZs | Linear XEB $F_{\text{XEB}}$ (Ideal) | TVD from Ideal | Key Result |
| --- | ---: | --- | ---: | --- |
| **Idle $Y$-basis QRNG baseline** | 0 | — | — | 0 significant leaks, $H_2 = 7.995/8$, certified $H_\infty = 6.718$ bits/shot |
| **RCS Depth 9 (Porter-Thomas)** | 21 | **`0.767`** (`0.984`) | `0.096` | Extracted **40,176 certified uniform bits** ($\varepsilon \le 2^{-64}$) from non-uniform Porter-Thomas speckles |
| **RCS Depth 18 (Porter-Thomas)** | 42 | **`0.642`** (`0.959`) | `0.142` | FWHT residual decomposition shows depolarizing decay across weight 1–4+ bands |

![Active CZ Echo and Porter-Thomas RCS on ibm_kingston](ibm_physics_experiment.png)

---

## Installation & Quickstart

```bash
git clone https://github.com/HamzaIraqiHoussaini/qrng-fwht.git
cd qrng-fwht
python3 -m venv .venv
source .venv/bin/activate
pip install -e . pytest
pytest -v
```

### CLI Usage (`qrng`)

```bash
# Harvest using local Qiskit Aer simulator (no IBM account required)
qrng harvest --sim --qubits 8 --shots 16384

# Or harvest live quantum entropy from IBM Quantum hardware (after saving credentials)
qrng harvest --backend ibm_kingston --qubits 8 --shots 16384

# Verify the tamper-evident SHA-256 receipt & inspect pool status
qrng verify
qrng status

# Generate real-world outputs (hybrid HMAC-SHA256-DRBG by default; atomically consumes seed bytes)
qrng gen hex --bytes 32
qrng gen password --length 24
qrng gen uuid
qrng gen shuffle --items alice,bob,carol,dave

# Pure raw quantum bits only (no DRBG stretching)
qrng gen int --min 1 --max 100 --count 5 --strict
```

### Python API (`QuantumCSPRNG` & `QuantumRandom`)

```python
from pathlib import Path
from qrng_fwht import QuantumAuditReceipt, QuantumCSPRNG

pool_path = Path.home() / ".qrng_fwht/default.qpool.json"
receipt_path = Path.home() / ".qrng_fwht/default.qreceipt.json"

assert QuantumAuditReceipt.load(receipt_path).verify().ok

rng = QuantumCSPRNG.from_pool_file(pool_path, seed_bytes=32, consume=True)
api_key = rng.token_hex(32)
password = rng.password(24)
uid = rng.uuid4()
sample = rng.sample(range(1000), 10)
```

### Reproducing the Experiments

```bash
# 1. Local Aer demo with injected weight-3 ZZZ crosstalk
python run_demo.py

# 2. IBM Quantum idle Y-basis QRNG + temporal lag-1 audit
python run_ibm_hardware.py --backend ibm_kingston --qubits 8 --shots 16384

# 3. IBM Quantum 4-circuit active CZ + Porter-Thomas RCS experiment
python run_ibm_physics_experiment.py --backend ibm_kingston --shots 16384

# 4. IBM Quantum 4-frame Walsh-Hadamard Weight-3 Filter + in-situ calibration (8 qubits)
python run_ibm_weight3_filter.py --backend ibm_kingston --shots 16384

# 5. Chip-wide 40-qubit parallel Walsh-W3 spectroscopy + active spectator stress across 2 QPUs
python run_chip_wide_spectroscopy.py --backends ibm_kingston ibm_fez --max-tiles 8 --shots 16384
```

*(To run on IBM Quantum hardware, save your IBM Cloud Quantum Platform credentials once via `QiskitRuntimeService.save_account(channel="ibm_quantum_platform", token="...", instance="...", set_as_default=True)`.)*

---

## Everyday Deployment: NIST SP 800-90C QEaaS Daemon & Crypto / Privacy Toolkit

Built directly on 2025–2026 standards and hardware security findings (NIST SP 800-90B/C, *Nature* CURBy 2025, *Nature Reviews Physics* 2025, `arXiv:2612.06168`, `doi:10.5281/zenodo.25155601`), `qrng-fwht` ships with a production-pattern local **Quantum Entropy-as-a-Service (QEaaS)** daemon and everyday developer utilities:

1. **NIST SP 800-90B §4.4 Continuous Health Tests (`health_tests.py`):** Every `qrng harvest` runs per-qubit Repetition Count Tests (RCT) and Adaptive Proportion Tests (APT) with a fail-closed 10% channel gate, catching stuck or crosstalk-starved qubits before extraction.
2. **Fail-Closed NIST SP 800-90C RBG3 Daemon (`qrng serve`):**
   - Mixes atomic quantum pool slices with OS entropy and a **never-exported local 256-bit HKDF host secret key (`chmod 0600`)**, closing the cloud-retention threat (even raw IBM job logs cannot recompute served bytes).
   - Appends every reseed epoch to an **Ed25519-signed SHA-256 hash-chained ledger** (`/v1/ledger`), verifiable offline via `verify_ledger_chain()`.
   - **Fails closed with `HTTP 503` + `Retry-After: 60`** if the quantum pool runs dry — never silently falling back to a classical PRNG.
3. **Everyday Key Generation (`qrng keygen`) & Differential Privacy (`qrng dp`):**
   - Generate real **OpenSSH Ed25519 keys**, **WireGuard Curve25519 VPN keypairs**, **AES-256 / API keys**, and **checksummed quantum recovery passphrases**, each with a `.keyreceipt.json` binding only the public fingerprint to the hardware audit receipt.
   - Add quantum-seeded **Laplace ($\varepsilon$-DP)** and **Gaussian ($(\varepsilon,\delta)$-DP)** differential privacy noise.

```bash
# 1. Start the fail-closed local QEaaS daemon + Live Web Dashboard (http://127.0.0.1:8742/)
qrng serve --pool ~/.qrng_fwht/default.qpool.json --port 8742 --auto-refill

# 2. Or run in Docker Compose (1 command, persists pool & Ed25519 ledger in a volume)
docker compose up -d

# 3. Or install as a background service (macOS LaunchAgent / Linux systemd --user)
qrng install-service --auto-refill

# 4. Consume quantum-seeded entropy from any language / app / container
curl -s "http://127.0.0.1:8742/v1/health"
curl -s "http://127.0.0.1:8742/v1/random?bytes=32&format=hex"
curl -s "http://127.0.0.1:8742/v1/seed?bytes=32"           # forces fresh RBG3 reseed
curl -s "http://127.0.0.1:8742/v1/ledger"                  # Ed25519-signed hash chain

# 5. Generate everyday & Post-Quantum keys, Differential Privacy noise, or run the Crypto Attack Lab
qrng keygen ssh-ed25519 --server http://127.0.0.1:8742 --out ~/.ssh/id_ed25519_quantum
qrng keygen wireguard   --server http://127.0.0.1:8742
qrng keygen rsa         --server http://127.0.0.1:8742 --bits 2048 --out ./quantum_rsa2048
qrng keygen ml-kem      --server http://127.0.0.1:8742 --param-set 768
qrng keygen api-key     --server http://127.0.0.1:8742 --prefix myapp_live_
qrng keygen passphrase  --server http://127.0.0.1:8742 --words 16
qrng dp laplace         --server http://127.0.0.1:8742 --value 1420 --sensitivity 1 --epsilon 0.5
qrng dp gaussian        --server http://127.0.0.1:8742 --value 1420 --sensitivity 1 --epsilon 0.5 --delta 1e-5
qrng crypto-lab         --server http://127.0.0.1:8742     # RSA Batch-GCD attack + ML-KEM CBD_2 bias audit
```

See runnable production client examples in:
- [`examples/python_app.py`](examples/python_app.py) — auto-reseeding `QuantumCSPRNG`, WireGuard & Differential Privacy
- [`clients/c/`](clients/c/) — single-header POSIX C11 client (`qrng_fwht.h`) with explicit RAM zeroing (`qrng_secure_zero`) + OpenSSL 3 constant-time `EVP_RSA_gen` example
- [`clients/cpp/`](clients/cpp/) — header-only C++17 `UniformRandomBitGenerator` (`qrng::QuantumEngine`) for `<random>` + Monte Carlo example
- [`clients/rust/`](clients/rust/) — `qrng-fwht-client` crate implementing `rand_core::RngCore + CryptoRng` + `ZeroizeOnDrop` + constant-time `rsa` RSA-2048 example
- [`examples/go_rsa_client.go`](examples/go_rsa_client.go) — plugs `qrng serve` directly into Go's constant-time `crypto/rsa.GenerateKey(qrngReader, 4096)` via `io.Reader`
- [`examples/openssl_quantum_rsa.sh`](examples/openssl_quantum_rsa.sh) — seeds OpenSSL's constant-time C `genpkey` RSA-4096 from `/v1/seed`
- [`examples/node_client.mjs`](examples/node_client.mjs) — zero-dependency Node.js (`fetch`) client

### Developer 3-Command Quickstart (`pip` + IBM Quantum)

```bash
# 1. Install directly from GitHub via pip
pip install "git+https://github.com/HamzaIraqiHoussaini/qrng-fwht.git"

# 2. Link your free IBM Quantum Platform account (interactive, hides token)
qrng setup

# 3. Harvest wide-chip parallel quantum entropy (up to 120 qubits x 3 reset rounds) & boot the live UI
qrng harvest --wide --qubits 80 --rounds 3 --shots 32768 --audit-fraction 0.1 --backend ibm_kingston
qrng serve --auto-refill --refill-mode ibm
# -> Open http://127.0.0.1:8742/ or plug Go / OpenSSL / Python / Node.js into http://127.0.0.1:8742

# Check your 10-minute free IBM Open Plan throughput & yield estimate:
qrng budget --minutes 10
```

### Live Measured Wide-Chip Hardware Benchmark (`ibm_kingston`, Job `dcpcmhss3rfc73bj2t6g`)

A single **80-qubit × 3 mid-circuit reset rounds × 32,768 shots** wide-chip job on IBM Heron R2 (`ibm_kingston`, selecting the 80 lowest-readout-error physical qubits + real heavy-hex coupling subsets) produced:

| Metric | Live Measured Result (`ibm_kingston`) |
| :--- | :--- |
| **Raw quantum bits harvested** | **7,864,320 bits** (1 job) |
| **IBM billed QPU time (`qpu_charge_time_seconds`)** | **11.0 s** (`8.848 s` raw silicon circuit time) |
| **Local FWHT + SP 800-90B + FFT Toeplitz time** | **0.538 s** |
| **Cross-block pairwise crosstalk flagged** | **0 pairs** (`max|r| = 0.0422`) |
| **NIST SP 800-90B continuous health gate** | **PASS (`79/80` channels)** — 1 noisy qubit auto-excluded |
| **Certified min-entropy rate** | **88.67%** (`0.88673` certified bits / raw bit) |
| **Extracted certified entropy (\(\varepsilon \le 2^{-64}\))** | **6,182,799 bits (772,849 bytes / 754.7 KiB)** |
| **Measured certified throughput** | **562,073 bits / billed QPU-sec** (**698,748 bits / silicon-sec**) |
| **10 free IBM QPU minutes (600 s) yield** | **40.20 MiB** pure certified quantum entropy (**1,317,357** fresh 256-bit RBG3 reseeds = **80.4 GiB** RBG3 output) |

Full reproducible benchmark summary & public receipt (no private entropy): [`experiments/wide_chip_benchmark/`](experiments/wide_chip_benchmark/).

---

## Repository Structure

```text
qrng_fwht/
├── fwht_audit.py       # Exact O(n 2^n) FWHT, connected cumulants κ2/κ3, Clopper-Pearson H∞
├── wide_harvest.py     # Wide-chip (80-120q x R rounds) partitioned FWHT + vectorized cross-block audit
├── health_tests.py     # NIST SP 800-90B §4.4 continuous RCT & APT health tests + channel gating
├── spectroscopy.py     # Chip-wide heavy-hex T-junction tiler & parallel Walsh-W3 spectroscopy
├── toeplitz_fft.py     # O(N log N) FFT Toeplitz extractor over GF(2) (Leftover Hash Lemma)
├── quantum_source.py   # Y-basis QRNG, Porter-Thomas RCS, Linear XEB, Aer & IBM SamplerV2
├── quantum_random.py   # Strict QuantumRandom(random.Random) drop-in replacement
├── csprng.py           # Hybrid QuantumCSPRNG (NIST HMAC-SHA256-DRBG), flock atomic pool & Receipts
├── server.py           # Fail-closed RBG3 QEaaS HTTP daemon, HKDF, auto-refill & Ed25519 ledger
├── dashboard.py        # Self-contained live local Web Dashboard UI served at GET /
├── everyday.py         # Everyday SSH Ed25519, WireGuard, AES-256, passphrases & DP mechanisms
├── crypto_lab.py       # Audited RSA-2048/4096, NIST FIPS 203 ML-KEM & Batch-GCD / CBD bias lab
└── cli.py              # `qrng` CLI: setup, budget, harvest, verify, status, gen, serve, keygen, dp, crypto-lab
clients/
├── c/                  # Single-header POSIX C11 SDK (qrng_fwht.h) + OpenSSL 3 EVP_RSA_gen example
├── cpp/                # Header-only C++17 UniformRandomBitGenerator (qrng_fwht.hpp)
└── rust/               # `qrng-fwht-client` crate (RngCore + CryptoRng + ZeroizeOnDrop + RSA example)
examples/
├── python_app.py       # Drop-in Python client (CSPRNG + WireGuard + Differential Privacy)
├── go_rsa_client.go    # Constant-time Go crypto/rsa.GenerateKey(qrngReader, 4096) via io.Reader
├── openssl_quantum_rsa.sh # OpenSSL 3 constant-time RSA-4096 seeded via /v1/seed (umask 077 + scrub)
└── node_client.mjs     # Zero-dependency Node.js client (native fetch)
docs/figures/
├── qrng_fwht_fig1.png  # 5-panel publication overview figure (architecture, W3/W1, scaling, ML-KEM)
└── classical_vs_quantum_rng.png # Live MT19937 crack, RSA/ML-KEM breakdown & 64x64 bitfield comparison
Dockerfile              # Hardened non-root containerized fail-closed QEaaS daemon
docker-compose.yml      # One-command local / sidecar deployment
experiments/
├── chip_wide_w3/       # Reproducible ibm_kingston & ibm_fez datasets, calibration snapshots & QASM3
└── wide_chip_benchmark/# Live 80q x 3r ibm_kingston benchmark summary & public audit receipt
tests/
└── test_pipeline.py    # 25 unit, security & integration tests (FWHT, SP 800-90B, RBG3, RSA/ML-KEM, CLI)
```

## License

MIT — see [LICENSE](LICENSE).
