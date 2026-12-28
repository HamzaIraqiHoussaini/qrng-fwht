"""Walsh-Hadamard Weight-3 Crosstalk Filter & Connected Cumulant Experiment on IBM Quantum.

Compares 3 matched 56-CZ circuits in a single batched SamplerV2 job on a connected 8-qubit
degree-3 heavy-hex patch (zero SWAP overhead):
  1. plain_56cz_echo      : Unfiltered 4 cycles of (CZ · CZ = I) -> weight-1 Z Stark shifts
                            explode (Z > 30) and mask subtle multi-qubit crosstalk.
  2. walsh_w3_filter_56cz : Exact same 56 native CZ gates wrapped in the 4-frame Walsh-Hadamard
                            Weight-3 Filter on disjoint contiguous triples:
                              Triple 1: logical (0, 3, 6) = physical (3, 16, 23)
                              Triple 2: logical (1, 4, 7) = physical (2, 1, 0)
                            Cancels ALL weight-1 Z and weight-2 ZZ errors inside both triples
                            to exact zero while coherently amplifying pure weight-3 ZZZ by 4x!
  3. walsh_w3_cal_zzz     : Identical filtered 56-CZ circuit plus a weak calibrated reference
                            exp(-i (0.045/2) Z_0 Z_3 Z_6) per block (0.18 rad total) on Triple 1,
                            providing an in-situ sensitivity calibration in radians per CZ block.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

from qrng_fwht import QuantumShotBatch, audit_shots_fwht
from qrng_fwht.quantum_source import _apply_zz_rotation, _apply_zzz_rotation, _bitstrings_to_matrix

# Default 8-qubit branched heavy-hex T-junction on ibm_kingston (hub = physical qubit 3).
KINGSTON_PATCH = [3, 2, 4, 16, 1, 5, 23, 0]

# Exact 3-edge-coloring of the 7 physical edges inside KINGSTON_PATCH (zero SWAPs):
NATIVE_CZ_LAYERS: list[list[tuple[int, int]]] = [
    [(0, 1), (2, 5), (3, 6)],
    [(0, 2), (1, 4)],
    [(0, 3), (4, 7)],
]

# Two disjoint contiguous 3-qubit chains inside KINGSTON_PATCH:
#   Triple 1: logical (0, 3, 6) -> physical (3, 16, 23) [hub + Branch C]
#   Triple 2: logical (1, 4, 7) -> physical (2, 1, 0)   [Branch A]
TRIPLE_1 = (0, 3, 6)
TRIPLE_2 = (1, 4, 7)
SPECTATORS = (2, 5)

# 4-frame Walsh-Hadamard Weight-3 Filter:
# On each triple (a, b, c): frames (I, X_a X_b, X_b X_c, X_a X_c) give:
#   - Weight-1 Z_a, Z_b, Z_c           : sum of signs = 0 (cancelled)
#   - Weight-2 Z_a Z_b, Z_b Z_c, Z_aZ_c: sum of signs = 0 (cancelled)
#   - Weight-3 Z_a Z_b Z_c             : sum of signs = +4 (amplified 4x!)
# On spectators (2, 5): frames (I, X, I, X) cancel weight-1 Z drift.
WALSH_W3_FRAMES: list[tuple[int, ...]] = [
    (),
    (TRIPLE_1[0], TRIPLE_1[1], TRIPLE_2[0], TRIPLE_2[1], SPECTATORS[0], SPECTATORS[1]),
    (TRIPLE_1[1], TRIPLE_1[2], TRIPLE_2[1], TRIPLE_2[2]),
    (TRIPLE_1[0], TRIPLE_1[2], TRIPLE_2[0], TRIPLE_2[2], SPECTATORS[0], SPECTATORS[1]),
]


def _append_cz_echo_block(
    qc: QuantumCircuit,
    *,
    injected_z: Sequence[tuple[int, float]] = (),
    injected_zz: Sequence[tuple[int, int, float]] = (),
    injected_zzz: Sequence[tuple[int, int, int, float]] = (),
) -> None:
    """Append one 14-CZ echo block (all 3 native parallel CZ layers applied twice = I ideally)."""
    for layer in NATIVE_CZ_LAYERS:
        for u, v in layer:
            qc.cz(u, v)
        qc.barrier()
        for u, v in layer:
            qc.cz(u, v)
        qc.barrier()
    for q, theta in injected_z:
        qc.rz(theta, q)
    for u, v, theta in injected_zz:
        _apply_zz_rotation(qc, u, v, theta)
    for a, b, c, theta in injected_zzz:
        _apply_zzz_rotation(qc, a, b, c, theta)


def build_weight3_walsh_echo_circuit(
    *,
    filtered: bool = True,
    injected_z_per_block: Sequence[tuple[int, float]] = (),
    injected_zz_per_block: Sequence[tuple[int, int, float]] = (),
    injected_zzz_per_block: Sequence[tuple[int, int, int, float]] = (),
    name: str = "walsh_w3_filter_56cz",
    measure: bool = True,
) -> QuantumCircuit:
    """Build a 4-block (56 native CZ) Y-basis circuit with optional Walsh-Hadamard W3 filter."""
    qc = QuantumCircuit(8, 8 if measure else 0, name=name)
    qc.h(range(8))
    qc.barrier()

    frames = WALSH_W3_FRAMES if filtered else [(), (), (), ()]
    for frame in frames:
        for q in frame:
            qc.x(q)
        if frame:
            qc.barrier()

        _append_cz_echo_block(
            qc,
            injected_z=injected_z_per_block,
            injected_zz=injected_zz_per_block,
            injected_zzz=injected_zzz_per_block,
        )

        if frame:
            qc.barrier()
        for q in frame:
            qc.x(q)
        qc.barrier()

    qc.sdg(range(8))
    qc.h(range(8))
    if measure:
        qc.measure(range(8), range(8))
    return qc


def save_filter_figure(
    backend_name: str,
    job_id: str,
    patch: list[int],
    plain_audit,
    filt_audit,
    cal_audit,
    cal_theta_total: float,
    out_path: Path,
) -> None:
    """Plot a 4-panel comparison of unfiltered vs Walsh-Hadamard W3-filtered hardware spectra."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.2), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    # Panel 1: Weight-1 Z Stark shift suppression (Plain vs Walsh W3 Filter).
    ax1 = axes[0, 0]
    q_indices = np.arange(8)
    c1_plain = np.array([abs(plain_audit.walsh_coeffs[1 << q]) for q in range(8)])
    c1_filt = np.array([abs(filt_audit.walsh_coeffs[1 << q]) for q in range(8)])
    bw = 0.36
    ax1.bar(q_indices - bw / 2, c1_plain, width=bw, color="#dc2626", alpha=0.85, label="Unfiltered 56-CZ Echo")
    ax1.bar(q_indices + bw / 2, c1_filt, width=bw, color="#0d9488", alpha=0.90, label="Walsh-Hadamard W3 Filter")
    thr1 = plain_audit.weight_bands[1].bonferroni_threshold
    ax1.axhline(thr1, color="#111827", linestyle="--", linewidth=1.1, label=f"Bonferroni thr ({thr1:.3f})")
    ax1.set_xticks(q_indices)
    ax1.set_xticklabels([f"L{q}\n(q{patch[q]})" for q in range(8)], fontsize=8.5)
    ax1.set_title("1. Weight-1 Dynamic Z Stark Shift Suppression", fontsize=11, fontweight="bold")
    ax1.set_ylabel("|Weight-1 Walsh Coefficient c(q)|")
    ax1.grid(True, alpha=0.25, axis="y")
    ax1.legend(fontsize=8)

    # Panel 2: Connected 2-qubit cumulants kappa_2 (Plain vs Filtered).
    ax2 = axes[0, 1]
    k2_plain = plain_audit.connected_cumulants[2]
    k2_filt = filt_audit.connected_cumulants[2]
    k3_plain = plain_audit.connected_cumulants[3]
    k3_filt = filt_audit.connected_cumulants[3]
    k3_cal = cal_audit.connected_cumulants[3]

    metrics_labels = ["Weight-1\nmax|c1|", "Connected\nmax|kappa_2|", "Connected\nmax|kappa_3|"]
    x_m = np.arange(3)
    v_plain = [plain_audit.weight_bands[1].max_abs_coeff, k2_plain.max_abs_cumulant, k3_plain.max_abs_cumulant]
    v_filt = [filt_audit.weight_bands[1].max_abs_coeff, k2_filt.max_abs_cumulant, k3_filt.max_abs_cumulant]
    v_cal = [cal_audit.weight_bands[1].max_abs_coeff, cal_audit.connected_cumulants[2].max_abs_cumulant, k3_cal.max_abs_cumulant]
    w3_bar = 0.26
    ax2.bar(x_m - w3_bar, v_plain, width=w3_bar, color="#dc2626", alpha=0.85, label="Unfiltered 56-CZ")
    ax2.bar(x_m, v_filt, width=w3_bar, color="#0d9488", alpha=0.90, label="Walsh W3 Filter (native)")
    ax2.bar(x_m + w3_bar, v_cal, width=w3_bar, color="#2563eb", alpha=0.90, label=f"Walsh W3 + Cal ZZZ ({cal_theta_total:.2f} rad)")
    ax2.set_xticks(x_m)
    ax2.set_xticklabels(metrics_labels)
    ax2.set_title("2. Isolation of Irreducible Weight-3 Cumulants", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Max Amplitude")
    ax2.grid(True, alpha=0.25, axis="y")
    ax2.legend(fontsize=8)

    # Panel 3: Connected kappa_3 spectrum on native Walsh W3 Filter (all 56 triples).
    ax3 = axes[1, 0]
    def all_k3_values(report):
        # Recompute all 56 kappa_3 values directly from walsh_coeffs.
        from itertools import combinations
        c = report.walsh_coeffs
        triples, vals = [], []
        for a, b, d in combinations(range(8), 3):
            ma, mb, md = c[1 << a], c[1 << b], c[1 << d]
            mab = c[(1 << a) | (1 << b)]
            mad = c[(1 << a) | (1 << d)]
            mbd = c[(1 << b) | (1 << d)]
            mabd = c[(1 << a) | (1 << b) | (1 << d)]
            k3 = mabd - ma * mbd - mb * mad - md * mab + 2.0 * ma * mb * md
            triples.append((a, b, d))
            vals.append(float(k3))
        return triples, np.array(vals, dtype=np.float64)

    triples, k3_nat_arr = all_k3_values(filt_audit)
    _, k3_cal_arr = all_k3_values(cal_audit)
    t_idx = np.arange(len(triples))
    t1_i = triples.index(TRIPLE_1)
    t2_i = triples.index(TRIPLE_2)

    ax3.bar(t_idx, np.abs(k3_nat_arr), color="#64748b", alpha=0.75, label="Other 54 triples")
    ax3.bar([t1_i], [abs(k3_nat_arr[t1_i])], color="#dc2626", label=f"Targeted Triple 1 {TRIPLE_1} (phys 3,16,23)")
    ax3.bar([t2_i], [abs(k3_nat_arr[t2_i])], color="#d97706", label=f"Targeted Triple 2 {TRIPLE_2} (phys 2,1,0)")
    ax3.axhline(k3_filt.bonferroni_threshold, color="#111827", linestyle="--", linewidth=1.1, label=f"Bonferroni thr ({k3_filt.bonferroni_threshold:.3f})")
    ax3.set_title("3. Native Hardware Connected |kappa_3| (Walsh W3 Filter)", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Qubit Triple Index (0..55)")
    ax3.set_ylabel("|Connected Cumulant kappa_3|")
    ax3.set_ylim(0, max(0.08, float(np.max(np.abs(k3_nat_arr))) * 1.4))
    ax3.grid(True, alpha=0.25, axis="y")
    ax3.legend(fontsize=7.5)

    # Panel 4: In-situ Calibration Proof — weak 0.045 rad/block ZZZ on Triple 1 amplified 4x!
    ax4 = axes[1, 1]
    ax4.bar(t_idx, np.abs(k3_cal_arr), color="#94a3b8", alpha=0.7, label="Other triples")
    ax4.bar([t1_i], [abs(k3_cal_arr[t1_i])], color="#2563eb", label=f"Calibrated Triple 1: |k3|={abs(k3_cal_arr[t1_i]):.3f}")
    ax4.axhline(math.sin(cal_theta_total), color="#0d9488", linestyle=":", linewidth=1.6, label=f"Ideal sin(4 * 0.045) = {math.sin(cal_theta_total):.3f}")
    ax4.axhline(k3_cal.bonferroni_threshold, color="#111827", linestyle="--", linewidth=1.1, label=f"Bonferroni thr ({k3_cal.bonferroni_threshold:.3f})")
    ax4.set_title("4. In-Situ Calibration Proof (0.045 rad/block ZZZ -> 4x Amplified)", fontsize=11, fontweight="bold")
    ax4.set_xlabel("Qubit Triple Index (0..55)")
    ax4.set_ylabel("|Connected Cumulant kappa_3|")
    ax4.grid(True, alpha=0.25, axis="y")
    ax4.legend(fontsize=7.5)

    fig.suptitle(
        f"Walsh-Hadamard Weight-3 Crosstalk Filter on {backend_name} (job {job_id}, 56 Native CZ)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Walsh-Hadamard Weight-3 Crosstalk Filter on IBM Quantum.")
    parser.add_argument("--backend", type=str, default="ibm_kingston")
    parser.add_argument("--shots", type=int, default=16384, help="Shots per circuit (all 3 circuits share shot count).")
    parser.add_argument("--cal-theta-per-block", type=float, default=0.045, help="Weak reference ZZZ angle per block (amplified 4x).")
    parser.add_argument("--dry-run", action="store_true", help="Only verify transpilation & ideal statevector locally.")
    parser.add_argument("--plot", type=Path, default=Path("ibm_weight3_filter.png"))
    parser.add_argument("--summary-json", type=Path, default=Path("ibm_weight3_filter_summary.json"))
    args = parser.parse_args()

    c_plain = build_weight3_walsh_echo_circuit(filtered=False, name="plain_56cz_echo")
    c_filt = build_weight3_walsh_echo_circuit(filtered=True, name="walsh_w3_filter_56cz")
    c_cal = build_weight3_walsh_echo_circuit(
        filtered=True,
        injected_zzz_per_block=[(TRIPLE_1[0], TRIPLE_1[1], TRIPLE_1[2], args.cal_theta_per_block)],
        name="walsh_w3_cal_zzz",
    )

    # Local exact statevector verification before touching QPU!
    p_filt_ideal = np.abs(Statevector.from_instruction(c_filt.remove_final_measurements(inplace=False)).data) ** 2
    assert np.allclose(p_filt_ideal, 1.0 / 256.0, atol=1e-12), "Filtered ideal circuit must be exact 1/256!"

    # Verify exact 4x amplification on the calibration circuit:
    p_cal_ideal = np.abs(Statevector.from_instruction(c_cal.remove_final_measurements(inplace=False)).data) ** 2
    from qrng_fwht import fwht
    cal_c = fwht(p_cal_ideal)
    t1_mask = (1 << TRIPLE_1[0]) | (1 << TRIPLE_1[1]) | (1 << TRIPLE_1[2])
    expected_cal_k3 = -math.sin(4.0 * args.cal_theta_per_block)
    assert abs(cal_c[t1_mask] - expected_cal_k3) < 1e-12, f"Expected {expected_cal_k3}, got {cal_c[t1_mask]}"

    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

    service = QiskitRuntimeService()
    backend = service.backend(args.backend)
    pm = generate_preset_pass_manager(
        backend=backend,
        optimization_level=1,
        initial_layout=KINGSTON_PATCH,
    )
    circuits = [c_plain, c_filt, c_cal]
    isa_circuits = [pm.run(c) for c in circuits]

    print(f"Pre-flight transpilation on {backend.name} (patch {KINGSTON_PATCH}):")
    for orig, isa in zip(circuits, isa_circuits):
        ops = dict(isa.count_ops())
        phys = list(isa.layout.initial_index_layout(filter_ancillas=True))
        print(f"  - {orig.name:22s}: depth={isa.depth():3d} | cz={ops.get('cz', 0):3d} | x={ops.get('x', 0):2d} | phys={phys}")
    print(f"  Ideal filtered max|p - 1/256|    = {float(np.max(np.abs(p_filt_ideal - 1/256))):.2e}")
    print(f"  Ideal cal Triple-1 kappa_3       = {cal_c[t1_mask]:+.5f} (exact -sin(4*{args.cal_theta_per_block}) = {expected_cal_k3:+.5f})")

    if args.dry_run:
        print("\nDry run complete (0 QPU time consumed).")
        return

    print(f"\nSubmitting 1 batched SamplerV2 job to {backend.name} (3 circuits x {args.shots:,} shots = {3 * args.shots:,} shots)...")
    sampler = SamplerV2(mode=backend)
    job = sampler.run(isa_circuits, shots=args.shots)
    job_id = job.job_id()
    result = job.result()
    usage_s = job.usage()
    print(f"Completed job_id={job_id} on {backend.name} (QPU usage = {usage_s}s).")

    def extract(idx: int, name: str) -> QuantumShotBatch:
        pub = result[idx]
        creg_name = next(iter(pub.data.keys()))
        bs = getattr(pub.data, creg_name).get_bitstrings()
        return QuantumShotBatch(shots=_bitstrings_to_matrix(bs, 8), backend_name=backend.name, circuit_type=name)

    b_plain = extract(0, "plain_56cz_echo")
    b_filt = extract(1, "walsh_w3_filter_56cz")
    b_cal = extract(2, "walsh_w3_cal_zzz")

    a_plain = audit_shots_fwht(b_plain.shots, alpha=1e-4, confidence_delta=1e-6)
    a_filt = audit_shots_fwht(b_filt.shots, alpha=1e-4, confidence_delta=1e-6)
    a_cal = audit_shots_fwht(b_cal.shots, alpha=1e-4, confidence_delta=1e-6)

    for title, rep in [
        ("1. UNFILTERED 56-CZ ECHO", a_plain),
        ("2. WALSH-HADAMARD WEIGHT-3 FILTER (56-CZ NATIVE)", a_filt),
        (f"3. IN-SITU CALIBRATION (56-CZ + {args.cal_theta_per_block} rad/block ZZZ on Triple 1)", a_cal),
    ]:
        print("\n" + "=" * 78)
        print(title)
        print("=" * 78)
        print(rep.format_summary())

    # Compute exact connected kappa_3 on targeted triples and calibrated sensitivity factor.
    def triple_k3(rep, triple: tuple[int, int, int]) -> float:
        a, b, d = triple
        c = rep.walsh_coeffs
        ma, mb, md = c[1 << a], c[1 << b], c[1 << d]
        mab, mad, mbd = c[(1 << a) | (1 << b)], c[(1 << a) | (1 << d)], c[(1 << b) | (1 << d)]
        mabd = c[(1 << a) | (1 << b) | (1 << d)]
        return float(mabd - ma * mbd - mb * mad - md * mab + 2.0 * ma * mb * md)

    k3_t1_nat = triple_k3(a_filt, TRIPLE_1)
    k3_t2_nat = triple_k3(a_filt, TRIPLE_2)
    k3_t1_cal = triple_k3(a_cal, TRIPLE_1)
    # Effective hardware attenuation factor (decoherence damping of the 4x coherent ZZZ signal):
    delta_cal = abs(k3_t1_cal - k3_t1_nat)
    ideal_cal = abs(expected_cal_k3)
    visibility = delta_cal / ideal_cal if ideal_cal > 0 else 0.0
    # 95% (2-sigma) upper bound on native irreducible theta_ZZZ per 14-CZ block in radians:
    sigma_k3 = 1.0 / math.sqrt(args.shots)
    rad_upper_per_block = (abs(k3_t1_nat) + 2.0 * sigma_k3) / max(4.0 * visibility, 1e-6)
    rad_upper_per_cz_layer = rad_upper_per_block / 6.0  # 6 parallel CZ layers per echo block

    print("\n" + "=" * 78)
    print("CALIBRATED IRREDUCIBLE WEIGHT-3 CROSSTALK SUMMARY")
    print("=" * 78)
    print(f"  Weight-1 max|c| suppression   : {a_plain.weight_bands[1].max_abs_coeff:.4f} -> {a_filt.weight_bands[1].max_abs_coeff:.4f}")
    print(f"  Targeted Triple 1 {TRIPLE_1} (phys 3,16,23) native kappa_3 : {k3_t1_nat:+.4f} (Z = {abs(k3_t1_nat)/sigma_k3:.2f})")
    print(f"  Targeted Triple 2 {TRIPLE_2} (phys 2,1,0)   native kappa_3 : {k3_t2_nat:+.4f} (Z = {abs(k3_t2_nat)/sigma_k3:.2f})")
    print(f"  Calibrated Triple 1 (0.045/blk) measured kappa_3           : {k3_t1_cal:+.4f} (Z = {abs(k3_t1_cal)/sigma_k3:.2f})")
    print(f"  In-situ W3 signal visibility (measured / ideal sin 0.18)   : {100.0 * visibility:.1f}%")
    print(f"  Calibrated 95% upper bound on |theta_ZZZ| per 14-CZ block  : <= {rad_upper_per_block:.4f} rad ({rad_upper_per_cz_layer * 1000:.2f} mrad / CZ layer)")

    save_filter_figure(
        backend_name=backend.name,
        job_id=job_id,
        patch=KINGSTON_PATCH,
        plain_audit=a_plain,
        filt_audit=a_filt,
        cal_audit=a_cal,
        cal_theta_total=4.0 * args.cal_theta_per_block,
        out_path=args.plot,
    )

    summary = {
        "backend": backend.name,
        "job_id": job_id,
        "qpu_usage_seconds": usage_s,
        "physical_patch": KINGSTON_PATCH,
        "triple_1_logical_physical": [list(TRIPLE_1), [KINGSTON_PATCH[i] for i in TRIPLE_1]],
        "triple_2_logical_physical": [list(TRIPLE_2), [KINGSTON_PATCH[i] for i in TRIPLE_2]],
        "calibration_theta_per_block": args.cal_theta_per_block,
        "native_triple_1_kappa_3": k3_t1_nat,
        "native_triple_2_kappa_3": k3_t2_nat,
        "calibrated_triple_1_kappa_3": k3_t1_cal,
        "in_situ_w3_visibility": visibility,
        "calibrated_95pct_upper_bound_rad_per_block": rad_upper_per_block,
        "calibrated_95pct_upper_bound_mrad_per_cz_layer": rad_upper_per_cz_layer * 1000.0,
        "plain_audit": a_plain.to_dict(),
        "filtered_audit": a_filt.to_dict(),
        "calibrated_audit": a_cal.to_dict(),
    }
    args.summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved 4-panel figure : {args.plot.resolve()}")
    print(f"Saved JSON summary   : {args.summary_json.resolve()}")


if __name__ == "__main__":
    main()
