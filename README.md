# qrng-fwht

Turn IBM quantum computers into an audited random number generator which identifies noise associated with qubits prior to producing encryption keys.

True randomness can be obtained from qubits in superposition. However, real quantum devices suffer from qubit drift and biased measurement results, and neighbouring qubits interfere with each other (crosstalk). If raw quantum data is used to produce encryption keys, then these keys may fail simple tests for randomness.

`qrng-fwht` operates on IBM's 156-qubit `ibm_kingston` and `ibm_fez` quantum devices, analyses raw quantum data to identify single-, double-, and triple-qubit interference, removes bias from the data, and combines this certified quantum data with your computer's random number generator to produce secure RSA, SSH, WireGuard, and/or post-quantum ML-KEM encryption keys.

> **Input:** Raw quantum data (from an IBM quantum device or a local quantum simulator)  
> **Output:** An analysed report on quantum noise and crosstalk, a SHA-256 receipt, and secure encryption keys

![Audited Quantum Entropy Extraction and Multi-Chip Crosstalk Spectroscopy on IBM Heron QPUs](docs/figures/qrng_fwht_fig1.png)

## Strength of encryption keys

The strength of encryption keys depends on the randomness used to produce them. Even a slight bias in raw device data can compromise modern encryption. Raw data from quantum devices failed post-quantum ML-KEM tests for randomness (`p ≈ 4.8 × 10⁻¹³⁶`), but data from the same device passed these tests following processing by `qrng-fwht` (`p = 0.54`).

Even if cloud-based quantum service providers stored your raw quantum data, `qrng-fwht` combines this data alongside a local secret key and your computer's OS random number generator on your local machine. Therefore, security cannot be worse than that provided by your computer's random number generator.

![Classical PRNG vs Raw QPU vs qrng-fwht Comparison](docs/figures/classical_vs_quantum_rng.png)

## Four-stage process

1. **Measure** – Run quantum circuits (on real IBM Heron qubits, or locally using Qiskit Aer) to obtain quantum data.
2. **Audit** – Analyse the raw bit-strings using a Fast Walsh-Hadamard Transform to identify single-qubit drift, double-qubit crosstalk, and rare triple-qubit `ZZZ` crosstalk.
3. **Clean** – Process the data using an FFT-Toeplitz method to remove all remaining device bias so that only the certified amount of quantum randomness is used.
4. **Mix and serve** – Initialise a local hybrid random number generator (combining quantum data, OS random data, and a host secret key) and produce RSA, SSH, WireGuard, and/or ML-KEM encryption keys with a receipt for verification.

## Hardware results (`ibm_kingston` & `ibm_fez`)

I ran `qrng-fwht` on 80 qubits across two 156-qubit Heron r2 IBM devices (`ibm_kingston` and `ibm_fez`) with no SWAP overhead:

- Single-qubit Z-drift was reduced **296.9×** (`ibm_kingston`) and **102.7×** (`ibm_fez`), and output data achieved **7.990 / 8.000 bits** of randomness per 8-qubit shot even after 56 entangling gates were applied.
- An apparent **18.4σ** double-qubit correlation was reduced to zero real crosstalk once single-qubit drift had been separated out.
- Across 16 triple-qubit junctions under high neighbour gate activity (256 concurrent `CZ` gates), true triple-qubit `ZZZ` crosstalk remained below **~1.5–1.9 milliradians** per gate-layer on both devices.
- I also extracted **40,176 clean (uniform) bits** from non-uniform outputs of randomly sampled circuits on `ibm_kingston`.

All device snapshots, calibration data, and OpenQASM 3 code are stored in this repository (`experiments/chip_wide_w3/`).

## Requirements & quick start

Python 3.10+ is required. An IBM Quantum account is optional as there is a local simulator mode for running the software.

```bash
git clone https://github.com/HamzaIraqiHoussaini/qrng-fwht.git
cd qrng-fwht
python3 -m venv .venv && source .venv/bin/activate
pip install -e . pytest
```

Collect simulated shots, verify a receipt, or launch the local key server:

```bash
qrng harvest --sim --qubits 8 --shots 16384
qrng verify
qrng serve --pool ~/.qrng_fwht/default.qpool.json --port 8742 --auto-refill
```

Or direct the shot collector to a real IBM quantum device:

```bash
qrng harvest --backend ibm_kingston --qubits 8 --shots 16384
```

## Licence

MIT
