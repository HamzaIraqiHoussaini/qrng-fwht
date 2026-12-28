# `qrng-fwht` — Quantum True RNG, FWHT Weight-3 Crosstalk Auditor & Hybrid CSPRNG

[![CI](https://github.com/HamzaIraqiHoussaini/qrng-fwht/actions/workflows/ci.yml/badge.svg)](https://github.com/HamzaIraqiHoussaini/qrng-fwht/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An end-to-end **Quantum True Random Number Generator (QRNG)**, **Fast Walsh-Hadamard Transform (FWHT) multi-qubit crosstalk auditor**, and **NIST SP 800-90A Hybrid Quantum CSPRNG** validated on IBM’s 156-qubit Heron r2 processor (`ibm_kingston`).

```text
IBM Quantum QPU (Y-basis / Walsh-W3 Filter / Porter-Thomas RCS)
       │
       ▼  Disjoint 50/50 split (prevents audit-reuse bias)
┌──────────────────────────────┐     ┌──────────────────────────────────┐
│ Audit Split                  │     │ Production Split                 │
│ • Exact O(n 2^n) FWHT        │────▶│ • FFT Toeplitz GF(2) Extractor   │
│ • Connected Cumulants κ2, κ3 │     │   (Leftover Hash Lemma ε ≤ 2^-64)│
│ • Clopper-Pearson H∞ bound   │     │ • SHA-256 Tamper-Evident Receipt │
└──────────────────────────────┘     └──────────────┬───────────────────┘
                                                    ▼
                       QuantumRandom (strict) / QuantumCSPRNG (HMAC-SHA256-DRBG)
                       Drop-in Python `random.Random` replacement + `qrng` CLI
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

## Real Hardware Results on `ibm_kingston` (156-Qubit Heron r2)

All hardware experiments ran on a connected 8-qubit degree-3 heavy-hex T-junction (`physical_qubits = [3, 2, 4, 16, 1, 5, 23, 0]`, hub = `q3`, **zero SWAP overhead**).

### 1. Walsh-Hadamard Weight-3 Filter & In-Situ Milliradian Calibration (`job_id=dcp785e3bgfs73e13220`)

| Circuit (16,384 shots each, 16s total QPU time) | Native CZs | Weight-1 $\max\|c\|$ (unbiased energy) | Raw W2 $\max\|c\|$ | Connected $\max\|\kappa_2\|$ | Connected $\max\|\kappa_3\|$ | Parseval $H_2$ | Certified $H_\infty$ |
| --- | ---: | --- | --- | --- | --- | ---: | ---: |
| **Unfiltered 56-CZ Echo** | 56 | `0.4014` ($51.4\sigma$, `0.3212`) | `0.1438` ($18.4\sigma$, 4 sig) | `0.0165` ($2.1\sigma$, **0 sig**) | `0.0174` ($2.4\sigma$, **0 sig**) | `7.563 / 8` | `5.955` (74.4%) |
| **Walsh-Hadamard W3 Filter (native)** | 56 | **`0.0607`** ($7.8\sigma$, **`0.0056`**) | `0.0153` ($2.0\sigma$, **0 sig**) | `0.0150` ($1.9\sigma$, **0 sig**) | `0.0180` ($2.3\sigma$, **0 sig**) | **`7.990 / 8`** | **`6.671`** (83.4%) |
| **Walsh W3 Filter + Cal `0.045`/blk $ZZZ$** | 72 | `0.0693` ($8.9\sigma$, `0.0110`) | `0.0229` ($2.9\sigma$, **0 sig**) | `0.0230` ($2.9\sigma$, **0 sig**) | **`-0.1504` ($19.25\sigma$, 1 sig)** | `7.955 / 8` | `6.560` (82.0%) |

- **Factorizable illusion caught:** The $18.4\sigma$ raw weight-2 mode on `q[0,4]` vanished completely in connected $\kappa_2$ (`0 sig`), proving it was a product of single-qubit Stark shifts.
- **$57.8\times$ Stark-shift suppression:** The 4-frame Walsh filter dropped weight-1 spectral energy from `0.3212` $\to$ `0.0056` and pushed $H_2$ to **`7.990 / 8.000` bits/shot** despite 56 entangling CZ gates.
- **Calibrated weight-3 crosstalk bound:** In-situ injection of `0.045 rad/block` $Z_0 Z_3 Z_6$ on physical triple `(3, 16, 23)` produced $\kappa_3 = -0.1504$ ($19.25\sigma$, **~84–88% coherent visibility** through 72 CZs), giving a **calibrated 95% upper bound of $|\theta_{ZZZ}| \le 0.0066\text{ rad}$ per 14-CZ block ($\le 1.1\text{ mrad}$ per parallel CZ layer)**.

![Walsh-Hadamard Weight-3 Crosstalk Filter on ibm_kingston](ibm_weight3_filter.png)

### 2. Active CZ Stress & Porter-Thomas Random Circuit Sampling (`job_id=dcp64s4s3rfc73biqjv0`)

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

# 4. IBM Quantum 4-frame Walsh-Hadamard Weight-3 Filter + in-situ calibration
python run_ibm_weight3_filter.py --backend ibm_kingston --shots 16384
```

*(To run on IBM Quantum hardware, save your IBM Cloud Quantum Platform credentials once via `QiskitRuntimeService.save_account(channel="ibm_quantum_platform", token="...", instance="...", set_as_default=True)`.)*

---

## Repository Structure

```text
qrng_fwht/
├── fwht_audit.py       # Exact O(n 2^n) FWHT, connected cumulants κ2/κ3, Clopper-Pearson H∞
├── toeplitz_fft.py     # O(N log N) FFT Toeplitz extractor over GF(2) (Leftover Hash Lemma)
├── quantum_source.py   # Y-basis QRNG, Porter-Thomas RCS, Linear XEB, Aer & IBM SamplerV2
├── quantum_random.py   # Strict QuantumRandom(random.Random) drop-in replacement
├── csprng.py           # Hybrid QuantumCSPRNG (NIST HMAC-SHA256-DRBG) & SHA-256 Audit Receipts
└── cli.py              # `qrng` CLI with atomic zero-reuse pool consumption
tests/
└── test_pipeline.py    # 14 unit & integration tests (FWHT, cumulants, W3 filter, DRBG, receipts, CLI)
```

## License

MIT — see [LICENSE](LICENSE).
