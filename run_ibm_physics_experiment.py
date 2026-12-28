"""Active Heavy-Hex Crosstalk Echo & Porter-Thomas RCS Physics Experiment on IBM Quantum.

Runs 4 matched circuits in a single batched SamplerV2 job on a connected 8-qubit degree-3
heavy-hex T-junction (zero SWAP overhead):
  1. y_basis_idle           : Baseline Y-basis QRNG (no active 2Q gates).
  2. y_basis_active_cz_echo : 56 native CZ gates arranged as 4 cycles of (CZ · CZ = I) across
                              3 parallel edge layers. Ideally exact 1/256 uniform; on real
                              hardware, coherently amplifies dynamic Z and weight-3 ZZZ
                              crosstalk 8x while measuring purely in the FWHT spectrum.
  3. rcs_depth_4            : Native heavy-hex Random Circuit Sampling (depth 4).
  4. rcs_depth_10           : Native heavy-hex Random Circuit Sampling (depth 10).

Analyzes:
  - Active vs idle FWHT weight-1/2/3 crosstalk spectra on real superconducting hardware.
  - Real Porter-Thomas speckle distributions and Linear XEB decay (depth 4 -> depth 10).
  - Exact Walsh-Hadamard decomposition of the Porter-Thomas residual FWHT(p_hw - p_ideal)
    grouped by Hamming weight (weight-1, weight-2, weight-3, weight >= 4).
  - FFT Toeplitz extraction (eps = 2^-64) from BOTH active-crosstalk-stressed shots and
    Porter-Thomas RCS shots, proving true uniform randomness recovery.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

from qrng_fwht import (
    QuantumRandom,
    QuantumShotBatch,
    ToeplitzFFTExtractor,
    audit_shots_fwht,
    compute_porter_thomas_xeb,
    fwht,
)
from qrng_fwht.fwht_audit import _popcount_array
from qrng_fwht.quantum_source import _bitstrings_to_matrix

# Default 8-qubit branched heavy-hex T-junction on ibm_kingston (hub = physical qubit 3).
# Logical indices 0..7 map to physical qubits [3, 2, 4, 16, 1, 5, 23, 0].
KINGSTON_PATCH = [3, 2, 4, 16, 1, 5, 23, 0]

# Exact 3-edge-coloring of the 7 physical edges inside KINGSTON_PATCH (zero SWAPs):
#   Layer A: (3,2), (4,5), (16,23)
#   Layer B: (3,4), (2,1)
#   Layer C: (3,16), (1,0)
NATIVE_CZ_LAYERS: list[list[tuple[int, int]]] = [
    [(0, 1), (2, 5), (3, 6)],
    [(0, 2), (1, 4)],
    [(0, 3), (4, 7)],
]


def build_y_basis_idle(num_qubits: int = 8) -> QuantumCircuit:
    qc = QuantumCircuit(num_qubits, num_qubits, name="y_basis_idle")
    qc.h(range(num_qubits))
    qc.barrier()
    qc.id(range(num_qubits))
    qc.barrier()
    qc.sdg(range(num_qubits))
    qc.h(range(num_qubits))
    qc.measure(range(num_qubits), range(num_qubits))
    return qc


def build_y_basis_active_cz_echo(num_qubits: int = 8, cycles: int = 4) -> QuantumCircuit:
    """Apply `cycles` rounds of (Layer A)^2, (Layer B)^2, (Layer C)^2 inside a Y-basis QRNG.

    Because (CZ)^2 = I ideally, the noiseless unitary is identically I, yet any coherent
    Z, ZZ, or weight-3 ZZZ crosstalk commuting with CZ accumulates constructively across
    all 2 * cycles = 8 applications per edge!
    """
    qc = QuantumCircuit(num_qubits, num_qubits, name=f"y_basis_cz_echo_{cycles}c")
    qc.h(range(num_qubits))
    qc.barrier()
    for _ in range(cycles):
        for layer in NATIVE_CZ_LAYERS:
            for u, v in layer:
                qc.cz(u, v)
            qc.barrier()  # Prevent transpiler from cancelling CZ · CZ
            for u, v in layer:
                qc.cz(u, v)
            qc.barrier()
    qc.sdg(range(num_qubits))
    qc.h(range(num_qubits))
    qc.measure(range(num_qubits), range(num_qubits))
    return qc


def build_native_heavy_hex_rcs(
    depth: int,
    *,
    num_qubits: int = 8,
    seed: int = 2026,
    measure: bool = True,
) -> QuantumCircuit:
    """Build a native heavy-hex Random Circuit Sampling circuit with zero SWAP overhead."""
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(
        num_qubits,
        num_qubits if measure else 0,
        name=f"rcs_d{depth}" + ("" if measure else "_ideal"),
    )
    for d in range(depth):
        for q in range(num_qubits):
            choice = int(rng.integers(0, 3))
            angle = float(rng.uniform(0.0, 2.0 * np.pi))
            if choice == 0:
                qc.rx(np.pi / 2.0, q)
                qc.rz(angle, q)
            elif choice == 1:
                qc.ry(np.pi / 2.0, q)
                qc.rz(angle, q)
            else:
                qc.sx(q)
                qc.rz(angle, q)
        qc.barrier()
        for u, v in NATIVE_CZ_LAYERS[d % len(NATIVE_CZ_LAYERS)]:
            qc.cz(u, v)
        qc.barrier()
    if measure:
        qc.measure(range(num_qubits), range(num_qubits))
    return qc


def walsh_residual_by_weight(p_hw: np.ndarray, p_ideal: np.ndarray) -> dict[str, object]:
    """Decompose the Porter-Thomas residual (p_hw - p_ideal) in the Walsh-Hadamard basis."""
    diff = p_hw - p_ideal
    delta_c = fwht(diff)
    pop = _popcount_array(len(delta_c))
    energies: dict[int, float] = {}
    max_abs: dict[int, float] = {}
    for w in (1, 2, 3):
        vals = delta_c[pop == w]
        energies[w] = float(np.sum(vals ** 2))
        max_abs[w] = float(np.max(np.abs(vals)))
    higher = delta_c[pop >= 4]
    energies[4] = float(np.sum(higher ** 2))
    max_abs[4] = float(np.max(np.abs(higher)))
    total_energy = sum(energies.values())
    fractions = {w: (energies[w] / total_energy if total_energy > 0 else 0.0) for w in (1, 2, 3, 4)}
    return {
        "delta_c": delta_c,
        "popcounts": pop,
        "energies": energies,
        "max_abs": max_abs,
        "fractions": fractions,
        "total_l2_sq_diff": float(np.sum(diff ** 2)),
    }


def save_physics_figure(
    backend_name: str,
    job_id: str,
    patch: list[int],
    d_shallow: int,
    d_deep: int,
    idle_audit,
    echo_audit,
    echo_post_audit,
    pt_d4,
    pt_d10,
    res_d4: dict[str, object],
    res_d10: dict[str, object],
    out_path: Path,
) -> None:
    """Create a 6-panel physics report comparing active CZ crosstalk & Porter-Thomas RCS."""
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.5), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    colors_by_w = {1: "#2563eb", 2: "#d97706", 3: "#dc2626", 4: "#64748b"}

    def plot_fwht(ax, report, title: str, y_cap: float) -> None:
        coeffs = np.abs(report.walsh_coeffs[1:])
        weights = report.walsh_weights[1:]
        x = np.arange(1, len(coeffs) + 1)
        for w, label in [
            (1, "Weight-1"),
            (2, "Weight-2"),
            (3, "Weight-3"),
            (4, "Weight >= 4"),
        ]:
            mask = (weights == w) if w < 4 else (weights >= 4)
            if np.any(mask):
                ax.scatter(
                    x[mask],
                    coeffs[mask],
                    s=24 if w <= 3 else 12,
                    alpha=0.9 if w <= 3 else 0.55,
                    color=colors_by_w[w],
                    label=label,
                    zorder=5 - min(w, 4),
                )
        thr = report.weight_bands[3].bonferroni_threshold
        ax.axhline(thr, color="#111827", linestyle="--", linewidth=1.1, label=f"thr={thr:.3f}")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Walsh Mode s (1..255)")
        ax.set_ylabel("|c(s)|")
        ax.set_ylim(-0.005, y_cap)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.5, loc="upper right", ncol=2)

    y_cap = max(
        0.10,
        float(np.max(np.abs(echo_audit.walsh_coeffs[1:]))) * 1.2,
        float(np.max(np.abs(idle_audit.walsh_coeffs[1:]))) * 1.2,
    )
    plot_fwht(axes[0, 0], idle_audit, "1. Y-Basis Idle Baseline (0 CZ)", y_cap)
    plot_fwht(axes[0, 1], echo_audit, "2. Active Echo Stress (56 Native CZ, RAW)", y_cap)
    plot_fwht(axes[0, 2], echo_post_audit, "3. After FFT Toeplitz Extraction (eps=2^-64)", y_cap)

    # Panel 4: Real Hardware Porter-Thomas PDF (Depth 4 & Depth 10 vs Exact e^(-Np)).
    ax_pt = axes[1, 0]
    dim = 1 << pt_d4.num_qubits
    u_grid = np.linspace(0.0, 5.0, 200)
    ax_pt.plot(u_grid, np.exp(-u_grid), color="#111827", linewidth=2.0, label="Exact Porter-Thomas e^(-Np)")
    bins = np.linspace(0.0, 5.0, 24)
    ax_pt.hist(
        dim * pt_d4.empirical_probs,
        bins=bins,
        density=True,
        alpha=0.45,
        color="#2563eb",
        label=f"{backend_name} Depth {d_shallow} (XEB={pt_d4.linear_xeb:.2f})",
    )
    ax_pt.hist(
        dim * pt_d10.empirical_probs,
        bins=bins,
        density=True,
        alpha=0.45,
        color="#dc2626",
        label=f"{backend_name} Depth {d_deep} (XEB={pt_d10.linear_xeb:.2f})",
    )
    ax_pt.axvline(1.0, color="#64748b", linestyle=":", linewidth=1.4, label="Uniform White Noise")
    ax_pt.set_title("4. Real Hardware Porter-Thomas Fluctuations", fontsize=10.5, fontweight="bold")
    ax_pt.set_xlabel("Scaled Output Probability N * p(x)")
    ax_pt.set_ylabel("Density")
    ax_pt.grid(True, alpha=0.25)
    ax_pt.legend(fontsize=7.5)

    # Panel 5: Bitstring-by-bitstring speckle correlation (Ideal vs Real ibm_kingston).
    ax_sc = axes[1, 1]
    ax_sc.scatter(
        dim * pt_d4.ideal_probs,
        dim * pt_d4.empirical_probs,
        s=18,
        alpha=0.75,
        color="#2563eb",
        label=f"Depth {d_shallow} (TVD={pt_d4.tvd_from_ideal:.3f})",
    )
    ax_sc.scatter(
        dim * pt_d10.ideal_probs,
        dim * pt_d10.empirical_probs,
        s=18,
        alpha=0.75,
        color="#dc2626",
        label=f"Depth {d_deep} (TVD={pt_d10.tvd_from_ideal:.3f})",
    )
    lim = max(float(np.max(dim * pt_d4.ideal_probs)), float(np.max(dim * pt_d10.ideal_probs))) * 1.05
    ax_sc.plot([0, lim], [0, lim], color="#111827", linestyle="--", linewidth=1.2, label="Perfect Fidelity (y=x)")
    ax_sc.axhline(1.0, color="#64748b", linestyle=":", linewidth=1.2, label="Uniform Limit (y=1)")
    ax_sc.set_title("5. Real Speckle Fidelity: Ideal vs Hardware", fontsize=10.5, fontweight="bold")
    ax_sc.set_xlabel("Ideal N * p_ideal(x)")
    ax_sc.set_ylabel(f"Measured {backend_name} N * p_hw(x)")
    ax_sc.grid(True, alpha=0.25)
    ax_sc.legend(fontsize=7.5)

    # Panel 6: Walsh-Hadamard Residual Energy of (p_hw - p_ideal) grouped by error weight.
    ax_res = axes[1, 2]
    labels = ["Weight-1", "Weight-2", "Weight-3", "Weight >= 4"]
    x_pos = np.arange(4)
    w_keys = [1, 2, 3, 4]
    e_d4 = [res_d4["energies"][w] for w in w_keys]
    e_d10 = [res_d10["energies"][w] for w in w_keys]
    bw = 0.36
    ax_res.bar(x_pos - bw / 2, e_d4, width=bw, color="#2563eb", alpha=0.85, label=f"Depth {d_shallow} Residual")
    ax_res.bar(x_pos + bw / 2, e_d10, width=bw, color="#dc2626", alpha=0.85, label=f"Depth {d_deep} Residual")
    ax_res.set_xticks(x_pos)
    ax_res.set_xticklabels(labels)
    ax_res.set_title("6. FWHT Residual Energy of (p_hw - p_ideal)", fontsize=10.5, fontweight="bold")
    ax_res.set_ylabel("Sum |Delta c(s)|^2 by Hamming Weight")
    ax_res.grid(True, alpha=0.25, axis="y")
    ax_res.legend(fontsize=8)

    fig.suptitle(
        f"Active Heavy-Hex Crosstalk & Porter-Thomas Physics on {backend_name} "
        f"(job {job_id}, patch {patch})",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run batched active crosstalk & Porter-Thomas experiment on IBM Quantum.")
    parser.add_argument("--backend", type=str, default="ibm_kingston")
    parser.add_argument("--cycles", type=int, default=4, help="CZ echo cycles (4 cycles = 56 native CZ gates).")
    parser.add_argument("--shots-y", type=int, default=20000, help="Shots for each Y-basis circuit.")
    parser.add_argument("--shots-rcs", type=int, default=16384, help="Shots for each Porter-Thomas RCS circuit.")
    parser.add_argument("--dry-run", action="store_true", help="Only verify transpilation & ideal statevectors locally (0 QPU time).")
    parser.add_argument("--plot", type=Path, default=Path("ibm_physics_experiment.png"))
    parser.add_argument("--summary-json", type=Path, default=Path("ibm_physics_summary.json"))
    args = parser.parse_args()

    c_idle = build_y_basis_idle(8)
    c_echo = build_y_basis_active_cz_echo(8, cycles=args.cycles)
    d_shallow, d_deep = 9, 18
    c_rcs4_ideal = build_native_heavy_hex_rcs(d_shallow, seed=2026, measure=False)
    c_rcs4 = build_native_heavy_hex_rcs(d_shallow, seed=2026, measure=True)
    c_rcs10_ideal = build_native_heavy_hex_rcs(d_deep, seed=2027, measure=False)
    c_rcs10 = build_native_heavy_hex_rcs(d_deep, seed=2027, measure=True)

    # Local mathematical sanity verification before touching QPU!
    p_echo_ideal = np.abs(Statevector.from_instruction(c_echo.remove_final_measurements(inplace=False)).data) ** 2
    assert np.allclose(p_echo_ideal, 1.0 / 256.0, atol=1e-12), "Active CZ echo must ideally be exact 1/256!"
    p_rcs4_ideal = np.abs(Statevector.from_instruction(c_rcs4_ideal).data) ** 2
    p_rcs10_ideal = np.abs(Statevector.from_instruction(c_rcs10_ideal).data) ** 2
    xeb4_theory = float(256 * np.sum(p_rcs4_ideal ** 2) - 1.0)
    xeb10_theory = float(256 * np.sum(p_rcs10_ideal ** 2) - 1.0)

    service = QiskitRuntimeService()
    backend = service.backend(args.backend)
    pm = generate_preset_pass_manager(
        backend=backend,
        optimization_level=1,
        initial_layout=KINGSTON_PATCH,
    )

    circuits = [c_idle, c_echo, c_rcs4, c_rcs10]
    isa_circuits = [pm.run(c) for c in circuits]

    print(f"Pre-flight transpilation on {backend.name} (fixed degree-3 heavy-hex patch {KINGSTON_PATCH}):")
    for orig, isa in zip(circuits, isa_circuits):
        ops = dict(isa.count_ops())
        phys = list(isa.layout.initial_index_layout(filter_ancillas=True))
        print(f"  - {orig.name:20s}: depth={isa.depth():3d} | cz={ops.get('cz', 0):3d} | ops={ops} | phys={phys}")
    print(f"  Ideal echo max|p - 1/256| = {float(np.max(np.abs(p_echo_ideal - 1/256))):.2e}")
    print(f"  Ideal RCS XEB theory      : depth {d_shallow} = {xeb4_theory:.3f}, depth {d_deep} = {xeb10_theory:.3f}")

    if args.dry_run:
        print("\nDry run complete (0 QPU time consumed).")
        return

    print(
        f"\nSubmitting 1 batched SamplerV2 job to {backend.name} "
        f"({args.shots_y:,} x 2 Y-basis + {args.shots_rcs:,} x 2 RCS = {2 * args.shots_y + 2 * args.shots_rcs:,} total shots)..."
    )
    sampler = SamplerV2(mode=backend)
    pubs = [
        (isa_circuits[0], None, args.shots_y),
        (isa_circuits[1], None, args.shots_y),
        (isa_circuits[2], None, args.shots_rcs),
        (isa_circuits[3], None, args.shots_rcs),
    ]
    job = sampler.run(pubs)
    job_id = job.job_id()
    result = job.result()
    usage_s = job.usage()
    print(f"Completed job_id={job_id} on {backend.name} (QPU usage = {usage_s}s).")

    def extract_batch(pub_idx: int, name: str) -> QuantumShotBatch:
        pub = result[pub_idx]
        creg_name = next(iter(pub.data.keys()))
        bitstrings = getattr(pub.data, creg_name).get_bitstrings()
        mat = _bitstrings_to_matrix(bitstrings, 8)
        return QuantumShotBatch(shots=mat, backend_name=backend.name, circuit_type=name)

    b_idle = extract_batch(0, "y_basis_idle")
    b_echo = extract_batch(1, "y_basis_active_cz_echo")
    b_rcs4 = extract_batch(2, f"rcs_depth_{d_shallow}")
    b_rcs10 = extract_batch(3, f"rcs_depth_{d_deep}")

    # 1. Idle vs Active 56-CZ Echo FWHT comparison (using disjoint audit/prod split on echo).
    idle_audit = audit_shots_fwht(b_idle.shots, alpha=1e-4, confidence_delta=1e-6)
    echo_audit_batch, echo_prod_batch = b_echo.split(audit_fraction=0.5)
    echo_audit = audit_shots_fwht(echo_audit_batch.shots, alpha=1e-4, confidence_delta=1e-6)

    print("\n" + "=" * 78)
    print("EXPERIMENT A1: Y-BASIS IDLE BASELINE (0 CZ)")
    print("=" * 78)
    print(idle_audit.format_summary())

    print("\n" + "=" * 78)
    print(f"EXPERIMENT A2: ACTIVE CZ ECHO STRESS ({args.cycles * 14} NATIVE CZ GATES, RAW AUDIT SPLIT)")
    print("=" * 78)
    print(echo_audit.format_summary())

    # Extract purified true quantum bits from the active-CZ-stressed production split!
    extractor = ToeplitzFFTExtractor(security_epsilon=2.0 ** -64, max_block_bits=65536)
    echo_ext = extractor.extract(echo_prod_batch.shots, echo_audit.certified_entropy_rate)
    n_words = echo_ext.extracted_bits_produced // 8
    echo_post_audit = audit_shots_fwht(
        echo_ext.extracted_bits[: n_words * 8].reshape(n_words, 8),
        alpha=1e-4,
        confidence_delta=1e-6,
    )
    print("\n--- AFTER FFT TOEPLITZ EXTRACTION ON 56-CZ-STRESSED SHOTS (eps <= 2^-64) ---")
    print(
        f"  Extracted {echo_ext.extracted_bits_produced:,} true bits from {echo_ext.raw_bits_consumed:,} stressed bits "
        f"({100.0 * echo_ext.compression_ratio:.1f}% yield)"
    )
    print(echo_post_audit.format_summary())

    # 2. Real Porter-Thomas RCS & Walsh-Hadamard residual decomposition.
    pt_d4 = compute_porter_thomas_xeb(c_rcs4_ideal, b_rcs4)
    pt_d10 = compute_porter_thomas_xeb(c_rcs10_ideal, b_rcs10)
    res_d4 = walsh_residual_by_weight(pt_d4.empirical_probs, pt_d4.ideal_probs)
    res_d10 = walsh_residual_by_weight(pt_d10.empirical_probs, pt_d10.ideal_probs)

    cz_shallow = dict(isa_circuits[2].count_ops()).get("cz", 0)
    cz_deep = dict(isa_circuits[3].count_ops()).get("cz", 0)
    print("\n" + "=" * 78)
    print("EXPERIMENT B: REAL HARDWARE PORTER-THOMAS RCS & WALSH-HADAMARD RESIDUALS")
    print("=" * 78)
    print(
        f"  Depth {d_shallow:2d} ({cz_shallow:2d} native CZ): Linear XEB = {pt_d4.linear_xeb:.3f} (ideal {pt_d4.ideal_xeb:.3f}) | "
        f"TVD = {pt_d4.tvd_from_ideal:.3f}\n"
        f"    FWHT residual energy (p_hw - p_ideal): "
        f"w1={res_d4['energies'][1]:.4f} ({100*res_d4['fractions'][1]:.1f}%), "
        f"w2={res_d4['energies'][2]:.4f} ({100*res_d4['fractions'][2]:.1f}%), "
        f"w3={res_d4['energies'][3]:.4f} ({100*res_d4['fractions'][3]:.1f}%), "
        f"w>=4={res_d4['energies'][4]:.4f} ({100*res_d4['fractions'][4]:.1f}%)"
    )
    print(
        f"  Depth {d_deep:2d} ({cz_deep:2d} native CZ): Linear XEB = {pt_d10.linear_xeb:.3f} (ideal {pt_d10.ideal_xeb:.3f}) | "
        f"TVD = {pt_d10.tvd_from_ideal:.3f}\n"
        f"    FWHT residual energy (p_hw - p_ideal): "
        f"w1={res_d10['energies'][1]:.4f} ({100*res_d10['fractions'][1]:.1f}%), "
        f"w2={res_d10['energies'][2]:.4f} ({100*res_d10['fractions'][2]:.1f}%), "
        f"w3={res_d10['energies'][3]:.4f} ({100*res_d10['fractions'][3]:.1f}%), "
        f"w>=4={res_d10['energies'][4]:.4f} ({100*res_d10['fractions'][4]:.1f}%)"
    )

    # Also extract purified true uniform bits from the Depth-4 Porter-Thomas RCS speckles!
    rcs4_audit_b, rcs4_prod_b = b_rcs4.split(audit_fraction=0.5)
    rcs4_audit = audit_shots_fwht(rcs4_audit_b.shots, alpha=1e-4, confidence_delta=1e-6)
    rcs4_ext = extractor.extract(rcs4_prod_b.shots, rcs4_audit.certified_entropy_rate)
    rcs4_words = rcs4_ext.extracted_bits_produced // 8
    rcs4_post = audit_shots_fwht(
        rcs4_ext.extracted_bits[: rcs4_words * 8].reshape(rcs4_words, 8),
        alpha=1e-4,
        confidence_delta=1e-6,
    )
    print(f"\n--- BONUS: EXTRACTING TRUE UNIFORM BITS FROM REAL PORTER-THOMAS RCS SPECKLES (Depth {d_shallow}) ---")
    print(
        f"  Raw RCS certified min-entropy : {rcs4_audit.certified_entropy_per_shot:.3f} / 8 bits/shot "
        f"({100*rcs4_audit.certified_entropy_rate:.1f}%)\n"
        f"  Extracted uniform true bits   : {rcs4_ext.extracted_bits_produced:,} bits "
        f"({rcs4_ext.extracted_bits_produced // 8:,} bytes, eps <= 2^-64)\n"
        f"  Post-extraction FWHT leaks    : "
        f"w1={rcs4_post.weight_bands[1].num_significant}, "
        f"w2={rcs4_post.weight_bands[2].num_significant}, "
        f"w3={rcs4_post.weight_bands[3].num_significant} (Parseval H2={rcs4_post.h2_per_shot_unbiased:.3f}/8)"
    )

    # Save Porter-Thomas-sourced true quantum pool as well!
    qrand_pt = QuantumRandom(
        rcs4_ext.to_bytes(),
        certificate={
            "backend": backend.name,
            "job_id": job_id,
            "source": f"porter_thomas_rcs_depth{d_shallow}",
            "linear_xeb": pt_d4.linear_xeb,
            "security_epsilon": rcs4_ext.security_epsilon,
        },
    )
    pt_pool_path = Path("ibm_porter_thomas.qpool.json")
    qrand_pt.save_pool(pt_pool_path)

    save_physics_figure(
        backend_name=backend.name,
        job_id=job_id,
        patch=KINGSTON_PATCH,
        d_shallow=d_shallow,
        d_deep=d_deep,
        idle_audit=idle_audit,
        echo_audit=echo_audit,
        echo_post_audit=echo_post_audit,
        pt_d4=pt_d4,
        pt_d10=pt_d10,
        res_d4=res_d4,
        res_d10=res_d10,
        out_path=args.plot,
    )

    summary = {
        "backend": backend.name,
        "job_id": job_id,
        "qpu_usage_seconds": usage_s,
        "physical_patch": KINGSTON_PATCH,
        "idle_audit": idle_audit.to_dict(),
        "echo_audit_raw": echo_audit.to_dict(),
        "echo_audit_post": echo_post_audit.to_dict(),
        f"rcs_depth_{d_shallow}": {
            "cz_count": cz_shallow,
            "linear_xeb": pt_d4.linear_xeb,
            "ideal_xeb": pt_d4.ideal_xeb,
            "tvd": pt_d4.tvd_from_ideal,
            "fwht_residual_energies": res_d4["energies"],
            "fwht_residual_fractions": res_d4["fractions"],
            "extracted_bits": rcs4_ext.extracted_bits_produced,
        },
        f"rcs_depth_{d_deep}": {
            "cz_count": cz_deep,
            "linear_xeb": pt_d10.linear_xeb,
            "ideal_xeb": pt_d10.ideal_xeb,
            "tvd": pt_d10.tvd_from_ideal,
            "fwht_residual_energies": res_d10["energies"],
            "fwht_residual_fractions": res_d10["fractions"],
        },
    }
    args.summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved 6-panel physics figure : {args.plot.resolve()}")
    print(f"Saved JSON physics summary   : {args.summary_json.resolve()}")
    print(f"Saved Porter-Thomas QPool    : {pt_pool_path.resolve()} ({qrand_pt.remaining_bytes:,} bytes)")


if __name__ == "__main__":
    main()
