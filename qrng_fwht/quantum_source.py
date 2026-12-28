"""Quantum circuit builders and shot acquisition for Qiskit Aer and IBM Quantum hardware."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error, pauli_error


@dataclass
class QuantumShotBatch:
    """Raw shot-by-shot bit matrix returned by a quantum backend."""

    shots: np.ndarray  # shape (num_shots, num_qubits), dtype uint8, values in {0, 1}
    backend_name: str
    circuit_type: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_shots(self) -> int:
        return int(self.shots.shape[0])

    @property
    def num_qubits(self) -> int:
        return int(self.shots.shape[1])

    def split(self, audit_fraction: float = 0.5) -> tuple["QuantumShotBatch", "QuantumShotBatch"]:
        """Split shots into disjoint audit and production batches (prevents reuse bias)."""
        if not 0.0 < audit_fraction < 1.0:
            raise ValueError("audit_fraction must be strictly between 0 and 1.")
        cut = int(self.num_shots * audit_fraction)
        if cut < 1 or cut >= self.num_shots:
            raise ValueError("Not enough shots to split into non-empty audit and production sets.")
        audit_batch = QuantumShotBatch(
            shots=self.shots[:cut].copy(),
            backend_name=self.backend_name,
            circuit_type=self.circuit_type,
            metadata={**self.metadata, "split": "audit"},
        )
        prod_batch = QuantumShotBatch(
            shots=self.shots[cut:].copy(),
            backend_name=self.backend_name,
            circuit_type=self.circuit_type,
            metadata={**self.metadata, "split": "production"},
        )
        return audit_batch, prod_batch


@dataclass
class PorterThomasAnalysis:
    """Comparison of empirical RCS output probabilities against the ideal Porter-Thomas law."""

    num_qubits: int
    ideal_probs: np.ndarray
    empirical_probs: np.ndarray
    linear_xeb: float
    ideal_xeb: float
    tvd_from_ideal: float


def _apply_zzz_rotation(qc: QuantumCircuit, q0: int, q1: int, q2: int, theta: float) -> None:
    """Apply coherent exp(-i * (theta / 2) * Z_q0 Z_q1 Z_q2) using native CX + RZ gates."""
    qc.cx(q0, q1)
    qc.cx(q1, q2)
    qc.rz(theta, q2)
    qc.cx(q1, q2)
    qc.cx(q0, q1)


def _apply_zz_rotation(qc: QuantumCircuit, q0: int, q1: int, theta: float) -> None:
    """Apply coherent exp(-i * (theta / 2) * Z_q0 Z_q1) using native CX + RZ gates."""
    qc.cx(q0, q1)
    qc.rz(theta, q1)
    qc.cx(q0, q1)


def build_y_basis_qrng_circuit(
    num_qubits: int,
    *,
    zzz_couplings: Sequence[tuple[int, int, int, float]] = (),
    zz_couplings: Sequence[tuple[int, int, float]] = (),
    z_drifts: Sequence[tuple[int, float]] = (),
    include_idle_barrier: bool = True,
) -> QuantumCircuit:
    """Build a Y-basis QRNG circuit sensitive to Z / ZZ / weight-3 ZZZ crosstalk.

    Physics:
      1. Prepare |+>^n via Hadamard gates.
      2. Optional crosstalk/phase layer (on real hardware, residual crosstalk acts here).
      3. Measure in the Y basis (Sdg -> H -> Z-measure).

    Ideally, every qubit measures 0 or 1 with exact probability 1/2 and zero correlations.
    A coherent weight-3 term exp(-i (theta/2) Z_a Z_b Z_c) anti-commutes with Y_a Y_b Y_c
    while commuting with all lower-weight Y observables, producing:
        <Y_a> = 0,  <Y_a Y_b> = 0,  <Y_a Y_b Y_c> = -sin(theta).
    Thus weight-3 crosstalk hides from naive 1-bit and 2-bit checks but shows up cleanly
    as a sharp spike in the weight-3 band of the Walsh-Hadamard transform.
    """
    qc = QuantumCircuit(num_qubits, num_qubits)
    qc.h(range(num_qubits))
    if include_idle_barrier:
        qc.barrier()

    for q, theta in z_drifts:
        qc.rz(theta, q)

    for q0, q1, theta in zz_couplings:
        _apply_zz_rotation(qc, q0, q1, theta)

    for q0, q1, q2, theta in zzz_couplings:
        _apply_zzz_rotation(qc, q0, q1, q2, theta)

    # Identity anchor so Qiskit Aer noise models can attach noise even when no coherent
    # crosstalk gates are explicitly injected.
    qc.id(range(num_qubits))

    if include_idle_barrier:
        qc.barrier()

    qc.sdg(range(num_qubits))
    qc.h(range(num_qubits))
    qc.measure(range(num_qubits), range(num_qubits))
    return qc


def build_rcs_circuit(
    num_qubits: int,
    depth: int = 8,
    *,
    seed: int = 42,
    zzz_couplings_per_layer: Sequence[tuple[int, int, int, float]] = (),
    measure: bool = True,
) -> QuantumCircuit:
    """Build a layered Random Circuit Sampling (RCS) circuit exhibiting Porter-Thomas statistics.

    Each layer applies random single-qubit rotations from {SX, RZ(random), RX(pi/2), RY(pi/2)}
    followed by alternating brick-wall CZ entanglers and optional coherent weight-3 ZZZ crosstalk.
    """
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(num_qubits, num_qubits if measure else 0)

    for d in range(depth):
        for q in range(num_qubits):
            gate_choice = int(rng.integers(0, 3))
            angle = float(rng.uniform(0.0, 2.0 * np.pi))
            if gate_choice == 0:
                qc.rx(np.pi / 2.0, q)
                qc.rz(angle, q)
            elif gate_choice == 1:
                qc.ry(np.pi / 2.0, q)
                qc.rz(angle, q)
            else:
                qc.sx(q)
                qc.rz(angle, q)

        offset = d % 2
        for q in range(offset, num_qubits - 1, 2):
            qc.cz(q, q + 1)

        for q0, q1, q2, theta in zzz_couplings_per_layer:
            _apply_zzz_rotation(qc, q0, q1, q2, theta)

    if measure:
        qc.measure(range(num_qubits), range(num_qubits))
    return qc


def build_crosstalk_noise_model(
    num_qubits: int,
    *,
    readout_p0_given_1: float = 0.03,
    readout_p1_given_0: float = 0.01,
    depol_1q: float = 0.002,
    depol_2q: float = 0.01,
    pauli_weight3_triples: Sequence[tuple[int, int, int, float]] = (),
) -> NoiseModel:
    """Construct a Qiskit Aer NoiseModel with asymmetric readout, 1Q/2Q depol, and weight-3 Pauli errors.

    Asymmetric readout (p(0|1) > p(1|0)) mimics T1 decay during superconducting measurement and
    produces weight-1 bias; weight-3 Pauli errors (XXX/ZZZ) on specified qubit triples mimic
    incoherent dressed crosstalk.
    """
    noise_model = NoiseModel()

    if depol_1q > 0:
        err_1q = depolarizing_error(depol_1q, 1)
        noise_model.add_all_qubit_quantum_error(err_1q, ["id", "h", "sx", "rx", "ry", "rz", "sdg"])

    if depol_2q > 0:
        err_2q = depolarizing_error(depol_2q, 2)
        noise_model.add_all_qubit_quantum_error(err_2q, ["cx", "cz"])

    if readout_p0_given_1 > 0 or readout_p1_given_0 > 0:
        ro_err = ReadoutError(
            [
                [1.0 - readout_p1_given_0, readout_p1_given_0],
                [readout_p0_given_1, 1.0 - readout_p0_given_1],
            ]
        )
        noise_model.add_all_qubit_readout_error(ro_err)

    for q0, q1, q2, p_w3 in pauli_weight3_triples:
        if p_w3 > 0:
            # Attach correlated 3-qubit Pauli error onto a custom 3-qubit barrier/gate if present.
            w3_err = pauli_error([("XXX", p_w3 / 2.0), ("YYY", p_w3 / 2.0), ("III", 1.0 - p_w3)])
            noise_model.add_quantum_error(w3_err, ["w3_crosstalk"], [q0, q1, q2])

    return noise_model


def _bitstrings_to_matrix(bitstrings: Sequence[str], num_qubits: int) -> np.ndarray:
    """Convert Qiskit bitstrings (little-endian 'q_{n-1}...q_0') to (M, n) uint8 array indexed by qubit."""
    num_shots = len(bitstrings)
    out = np.empty((num_shots, num_qubits), dtype=np.uint8)
    for i, s in enumerate(bitstrings):
        cleaned = s.replace(" ", "")
        # Reverse so column j corresponds directly to qubit q_j.
        for j in range(num_qubits):
            out[i, j] = 1 if cleaned[num_qubits - 1 - j] == "1" else 0
    return out


def sample_aer(
    qc: QuantumCircuit,
    num_shots: int = 16384,
    *,
    noise_model: NoiseModel | None = None,
    seed_simulator: int | None = None,
    circuit_type: str = "qrng",
) -> QuantumShotBatch:
    """Execute a circuit on Qiskit AerSimulator and preserve exact shot-by-shot bit order."""
    sim = AerSimulator(noise_model=noise_model)
    compiled = transpile(qc, sim, optimization_level=0)
    run_kwargs: dict[str, Any] = {"shots": num_shots, "memory": True}
    if seed_simulator is not None:
        run_kwargs["seed_simulator"] = seed_simulator
    result = sim.run(compiled, **run_kwargs).result()
    memory = result.get_memory(compiled)
    num_bits = qc.num_clbits if qc.num_clbits > 0 else qc.num_qubits
    shots = _bitstrings_to_matrix(memory, num_bits)
    return QuantumShotBatch(
        shots=shots,
        backend_name="aer_simulator" + ("_noisy" if noise_model is not None else "_ideal"),
        circuit_type=circuit_type,
        metadata={"num_shots": num_shots, "noisy": noise_model is not None},
    )


def sample_ibm_hardware(
    qc: QuantumCircuit,
    num_shots: int = 16384,
    *,
    backend_name: str | None = None,
    instance: str | None = None,
    optimization_level: int = 1,
    circuit_type: str = "qrng",
) -> QuantumShotBatch:
    """Execute a circuit on a real IBM Quantum QPU via Qiskit Runtime SamplerV2.

    Requires saved IBM Quantum credentials via `QiskitRuntimeService.save_account(...)`
    or standard IBM Quantum environment variables.
    """
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

    service = QiskitRuntimeService(instance=instance) if instance else QiskitRuntimeService()
    if backend_name:
        backend = service.backend(backend_name)
    else:
        backend = service.least_busy(operational=True, simulator=False, min_num_qubits=qc.num_qubits)

    pm = generate_preset_pass_manager(backend=backend, optimization_level=optimization_level)
    isa_circuit = pm.run(qc)
    phys_qubits = list(isa_circuit.layout.initial_index_layout(filter_ancillas=True))

    sampler = SamplerV2(mode=backend)
    job = sampler.run([isa_circuit], shots=num_shots)
    pub_result = job.result()[0]

    # SamplerV2 stores classical register data under the register name (default 'c').
    creg_name = next(iter(pub_result.data.keys()))
    bit_array = getattr(pub_result.data, creg_name)
    bitstrings = bit_array.get_bitstrings()
    num_bits = qc.num_clbits if qc.num_clbits > 0 else qc.num_qubits
    shots = _bitstrings_to_matrix(bitstrings, num_bits)

    return QuantumShotBatch(
        shots=shots,
        backend_name=backend.name,
        circuit_type=circuit_type,
        metadata={
            "job_id": job.job_id(),
            "num_shots": num_shots,
            "optimization_level": optimization_level,
            "physical_qubits": phys_qubits,
            "hardware": True,
        },
    )


def compute_porter_thomas_xeb(
    ideal_circuit_no_meas: QuantumCircuit,
    shot_batch: QuantumShotBatch,
) -> PorterThomasAnalysis:
    """Compute exact statevector probabilities, empirical probabilities, and Linear XEB.

    Linear XEB is defined as:
        F_XEB = 2^n * E_{x ~ empirical}[p_ideal(x)] - 1
    For a deep Haar-random ideal circuit, F_XEB ~ 1 (Porter-Thomas); for uniform white noise,
    F_XEB = 0.
    """
    n = ideal_circuit_no_meas.num_qubits
    dim = 1 << n
    sv = Statevector.from_instruction(ideal_circuit_no_meas)
    ideal_probs = np.abs(sv.data) ** 2

    # Convert shots (q_0 at col 0 -> bit 0, matching Qiskit little-endian Statevector indexing).
    weights = (1 << np.arange(n, dtype=np.int64))
    indices = shot_batch.shots.astype(np.int64) @ weights
    counts = np.bincount(indices, minlength=dim)
    empirical_probs = counts / float(shot_batch.num_shots)

    linear_xeb = float(dim * np.sum(empirical_probs * ideal_probs) - 1.0)
    ideal_xeb = float(dim * np.sum(ideal_probs * ideal_probs) - 1.0)
    tvd = float(0.5 * np.sum(np.abs(empirical_probs - ideal_probs)))

    return PorterThomasAnalysis(
        num_qubits=n,
        ideal_probs=ideal_probs,
        empirical_probs=empirical_probs,
        linear_xeb=linear_xeb,
        ideal_xeb=ideal_xeb,
        tvd_from_ideal=tvd,
    )
