"""Chip-Wide Parallel Walsh-Hadamard Weight-3 Spectroscopy across Multiple IBM Quantum QPUs.

Tiles each 156-qubit Heron r2 processor with K disjoint 5-qubit heavy-hex T-junction probes
(40 qubits simultaneously, zero SWAPs), runs 4 matched circuits in a single batched SamplerV2 job,
archives full backend calibration snapshots + per-tile datasets, and generates a publication-grade
multi-QPU comparison figure.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from qiskit import qasm3
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

from qrng_fwht.quantum_source import _bitstrings_to_matrix
from qrng_fwht.spectroscopy import (
    analyze_chip_wide_spectroscopy,
    build_parallel_w3_spectroscopy_circuits,
    discover_disjoint_t_junction_tiles,
    snapshot_backend_calibration,
)


def run_single_backend(
    service: QiskitRuntimeService,
    backend_name: str,
    *,
    max_tiles: int,
    shots: int,
    cz_echo_repeats: int,
    spectator_cz_per_block: int,
    cal_theta_per_block: float,
    out_dir: Path,
    dry_run: bool,
) -> dict[str, Any]:
    backend = service.backend(backend_name)
    tiles = discover_disjoint_t_junction_tiles(backend, max_tiles=max_tiles, min_hop_separation=1)
    if len(tiles) < 2:
        raise RuntimeError(f"Only found {len(tiles)} disjoint T-junction tiles on {backend_name}.")

    initial_layout: list[int] = []
    for tile in tiles:
        initial_layout.extend(tile.all_qubits)

    circuits_dict = build_parallel_w3_spectroscopy_circuits(
        len(tiles),
        cz_echo_repeats=cz_echo_repeats,
        spectator_cz_per_block=spectator_cz_per_block,
        cal_theta_per_block=cal_theta_per_block,
        measure=True,
    )
    order = ["plain_echo", "walsh_w3_quiet", "walsh_w3_active_spectator", "walsh_w3_cal_all_tiles"]
    pm = generate_preset_pass_manager(
        backend=backend,
        optimization_level=1,
        initial_layout=initial_layout,
    )
    isa_circuits = [pm.run(circuits_dict[k]) for k in order]

    print(f"\n[{backend.name}] Tiled {len(tiles)} disjoint 5-qubit T-junctions ({len(initial_layout)} parallel qubits):")
    for t in tiles:
        print(
            f"  Tile {t.tile_id}: triple=({t.a:3d},{t.b:3d},{t.c:3d}) | spec=({t.s1:3d},{t.s2:3d}) "
            f"| cz_err={t.mean_cz_error*100:.2f}% | ro_err={t.mean_readout_error*100:.2f}%"
        )

    transpile_stats: dict[str, dict[str, Any]] = {}
    for name, isa in zip(order, isa_circuits):
        ops = dict(isa.count_ops())
        transpile_stats[name] = {
            "depth": int(isa.depth()),
            "cz": int(ops.get("cz", 0)),
            "x": int(ops.get("x", 0)),
            "sx": int(ops.get("sx", 0)),
        }
        print(
            f"  Circuit {name:26s}: depth={isa.depth():3d} | cz={ops.get('cz', 0):4d} | x={ops.get('x', 0):3d}"
        )

    cal_snapshot = snapshot_backend_calibration(backend, initial_layout)

    if dry_run:
        return {
            "backend": backend.name,
            "dry_run": True,
            "tiles": [t.to_dict() for t in tiles],
            "transpile_stats": transpile_stats,
            "calibration": cal_snapshot,
        }

    print(
        f"[{backend.name}] Submitting 1 batched SamplerV2 job "
        f"(4 circuits x {shots:,} shots = {4 * shots:,} shots across {len(initial_layout)} qubits)..."
    )
    sampler = SamplerV2(mode=backend)
    job = sampler.run(isa_circuits, shots=shots)
    job_id = job.job_id()
    result = job.result()
    usage_s = job.usage()
    print(f"[{backend.name}] Completed job_id={job_id} (QPU usage = {usage_s}s).")

    n_meas = 3 * len(tiles)
    shots_by_circuit: dict[str, np.ndarray] = {}
    for idx, name in enumerate(order):
        pub = result[idx]
        creg_name = next(iter(pub.data.keys()))
        bs = getattr(pub.data, creg_name).get_bitstrings()
        shots_by_circuit[name] = _bitstrings_to_matrix(bs, n_meas)

    analysis = analyze_chip_wide_spectroscopy(
        shots_by_circuit,
        tiles,
        cal_theta_per_block=cal_theta_per_block,
        cz_layers_per_block=2 * cz_echo_repeats,
    )

    s = analysis["summary"]
    print(f"\n[{backend.name}] CHIP-WIDE SPECTROSCOPY SUMMARY ({s['num_tiles']} tiles, {s['num_parallel_qubits']} qubits):")
    print(f"  Weight-1 median max|c| suppression : {s['median_w1_plain_max_abs']:.4f} -> {s['median_w1_quiet_max_abs']:.4f} (median energy {s['median_w1_energy_suppression_x']:.1f}x drop)")
    print(f"  In-situ W3 coherent visibility     : mean={100*s['mean_in_situ_visibility']:.1f}% (range {100*s['min_in_situ_visibility']:.1f}%..{100*s['max_in_situ_visibility']:.1f}%)")
    print(f"  Quiet-spectator max|kappa_3|       : {s['max_abs_k3_quiet']:.4f} (max Z={s['max_z_k3_quiet']:.2f}, sig={s['num_sig_k3_quiet']}/{s['num_tiles']})")
    print(f"  Active-spectator max|kappa_3|      : {s['max_abs_k3_active']:.4f} (max Z={s['max_z_k3_active']:.2f}, sig={s['num_sig_k3_active']}/{s['num_tiles']})")
    print(f"  Spectator Delta_k3 = act - quiet   : max|Delta|={s['max_abs_spectator_delta_k3']:.4f} (max Z={s['max_z_spectator_delta_k3']:.2f}, sig={s['num_sig_spectator_delta']}/{s['num_tiles']})")
    print(f"  Median 95% |theta_ZZZ| bound       : quiet <= {s['median_quiet_bound_mrad_per_cz_layer']:.2f} mrad/CZ | active <= {s['median_active_bound_mrad_per_cz_layer']:.2f} mrad/CZ")

    # Save reproducible artifact bundle: JSON dataset + OpenQASM3 reference circuits.
    out_dir.mkdir(parents=True, exist_ok=True)
    qasm_dir = out_dir / "qasm"
    qasm_dir.mkdir(parents=True, exist_ok=True)
    for name in order:
        (qasm_dir / f"{backend.name}_{name}.qasm").write_text(
            qasm3.dumps(circuits_dict[name]), encoding="utf-8"
        )

    dataset = {
        "schema_version": "qrng-fwht-chip-w3-v1",
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "backend": backend.name,
        "job_id": job_id,
        "qpu_usage_seconds": usage_s,
        "shots_per_circuit": shots,
        "cz_echo_repeats": cz_echo_repeats,
        "spectator_cz_per_block": spectator_cz_per_block,
        "cal_theta_per_block": cal_theta_per_block,
        "transpile_stats": transpile_stats,
        "calibration_snapshot": cal_snapshot,
        "analysis": analysis,
    }
    ds_path = out_dir / f"{backend.name}_dataset.json"
    ds_path.write_text(json.dumps(dataset, indent=2), encoding="utf-8")
    print(f"[{backend.name}] Saved reproducible dataset -> {ds_path}")
    return dataset


def plot_multi_qpu_comparison(datasets: list[dict[str, Any]], out_path: Path) -> None:
    """Create a publication-grade 2x3 figure comparing chip-wide W3 spectroscopy across QPUs."""
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.5), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    colors = ["#0d9488", "#2563eb", "#7c3aed", "#dc2626"]

    # Panel 1: Weight-1 Stark shift suppression per tile (Plain vs Walsh W3 Filter) for QPU 0 & 1.
    ax1 = axes[0, 0]
    for b_idx, ds in enumerate(datasets):
        tiles = ds["analysis"]["tiles"]
        x = np.arange(len(tiles))
        plain_w1 = [r["plain"]["w1_max_abs"] for r in tiles]
        quiet_w1 = [r["quiet"]["w1_max_abs"] for r in tiles]
        offset = -0.18 + 0.36 * b_idx if len(datasets) > 1 else 0.0
        c = colors[b_idx]
        ax1.plot(x + offset, plain_w1, "o--", color=c, alpha=0.45, label=f"{ds['backend']} unfiltered")
        ax1.plot(x + offset, quiet_w1, "s-", color=c, linewidth=2.0, label=f"{ds['backend']} Walsh W3")
    ax1.set_title("1. Chip-Wide Weight-1 Stark Shift Suppression", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Disjoint T-Junction Tile Index")
    ax1.set_ylabel("Max |Weight-1 Walsh c(q)|")
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=7.5, ncol=1)

    # Panel 2: In-situ W3 coherent visibility across all 8 chip locations.
    ax2 = axes[0, 1]
    bw = 0.36
    for b_idx, ds in enumerate(datasets):
        tiles = ds["analysis"]["tiles"]
        x = np.arange(len(tiles))
        vis = [100.0 * r["in_situ_visibility"] for r in tiles]
        shift = (b_idx - (len(datasets) - 1) / 2.0) * bw
        ax2.bar(x + shift, vis, width=bw, color=colors[b_idx], alpha=0.88, label=f"{ds['backend']} (mean {np.mean(vis):.1f}%)")
    ax2.axhline(100.0, color="#64748b", linestyle=":", linewidth=1.0)
    ax2.set_title("2. In-Situ W3 Coherent Visibility (0.045 rad/blk ZZZ)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Disjoint T-Junction Tile Index")
    ax2.set_ylabel("Coherent Visibility (%)")
    ax2.set_ylim(0, 118)
    ax2.grid(True, alpha=0.25, axis="y")
    ax2.legend(fontsize=8)

    # Panel 3: Quiet vs Active-Spectator |kappa_3| across all tiles (both QPUs).
    ax3 = axes[0, 2]
    all_labels: list[str] = []
    q_vals, a_vals, q_err, a_err = [], [], [], []
    for ds in datasets:
        short = ds["backend"].replace("ibm_", "")[:4]
        for r in ds["analysis"]["tiles"]:
            all_labels.append(f"{short}\nT{r['tile']['tile_id']}")
            q_vals.append(r["quiet"]["k3"])
            a_vals.append(r["active"]["k3"])
            q_err.append(2.0 * r["quiet"]["k3_se"])
            a_err.append(2.0 * r["active"]["k3_se"])
    xp = np.arange(len(all_labels))
    ax3.errorbar(xp - 0.14, q_vals, yerr=q_err, fmt="o", markersize=4.5, color="#0d9488", capsize=2.5, label="Quiet spectator (95% CI)")
    ax3.errorbar(xp + 0.14, a_vals, yerr=a_err, fmt="s", markersize=4.5, color="#dc2626", capsize=2.5, label="Active spectator 256-CZ (95% CI)")
    ax3.axhline(0.0, color="#111827", linewidth=0.9)
    ax3.set_xticks(xp)
    ax3.set_xticklabels(all_labels, fontsize=6.5)
    ax3.set_title("3. Irreducible Connected kappa_3: Quiet vs Active Spectator", fontsize=10.5, fontweight="bold")
    ax3.set_ylabel("Connected Cumulant kappa_3")
    ax3.grid(True, alpha=0.25)
    ax3.legend(fontsize=7.5)

    # Panel 4: Differential Spectator-Induced Shift Delta_kappa_3 = Active - Quiet (Z-scores).
    ax4 = axes[1, 0]
    deltas_z = []
    bar_colors = []
    for b_idx, ds in enumerate(datasets):
        for r in ds["analysis"]["tiles"]:
            deltas_z.append(r["spectator_delta_z"])
            bar_colors.append(colors[b_idx])
    ax4.bar(xp, deltas_z, color=bar_colors, alpha=0.88)
    z_thr = datasets[0]["analysis"]["summary"]["bonferroni_z_threshold_alpha_0p01"]
    ax4.axhline(z_thr, color="#dc2626", linestyle="--", linewidth=1.2, label=f"Bonferroni alpha=0.01 (Z={z_thr:.2f})")
    ax4.set_xticks(xp)
    ax4.set_xticklabels(all_labels, fontsize=6.5)
    ax4.set_title("4. Spectator-Driven Dynamic Crosstalk |Delta_kappa_3| Z-Score", fontsize=10.5, fontweight="bold")
    ax4.set_ylabel("|Z-Score| of (kappa_3^active - kappa_3^quiet)")
    ax4.grid(True, alpha=0.25, axis="y")
    ax4.legend(fontsize=8)

    # Panel 5: Calibrated 95% Upper Bound on |theta_ZZZ| in mrad / parallel CZ layer.
    ax5 = axes[1, 1]
    q_bounds, a_bounds = [], []
    for ds in datasets:
        for r in ds["analysis"]["tiles"]:
            q_bounds.append(r["quiet_95pct_bound_mrad_per_cz_layer"])
            a_bounds.append(r["active_95pct_bound_mrad_per_cz_layer"])
    w_b = 0.38
    ax5.bar(xp - w_b / 2, q_bounds, width=w_b, color="#0d9488", alpha=0.88, label="Quiet spectator")
    ax5.bar(xp + w_b / 2, a_bounds, width=w_b, color="#dc2626", alpha=0.82, label="Active spectator")
    ax5.set_xticks(xp)
    ax5.set_xticklabels(all_labels, fontsize=6.5)
    ax5.set_title("5. Calibrated 95% Bound on |theta_ZZZ| (mrad / CZ layer)", fontsize=10.5, fontweight="bold")
    ax5.set_ylabel("95% Upper Bound (mrad / CZ layer)")
    ax5.grid(True, alpha=0.25, axis="y")
    ax5.legend(fontsize=8)

    # Panel 6: Visibility vs. Calibration CZ Error scatter (physical hardware validation!).
    ax6 = axes[1, 2]
    for b_idx, ds in enumerate(datasets):
        tiles = ds["analysis"]["tiles"]
        cz_errs = [100.0 * r["tile"]["mean_cz_error"] for r in tiles]
        vis = [100.0 * r["in_situ_visibility"] for r in tiles]
        ax6.scatter(cz_errs, vis, s=65, color=colors[b_idx], alpha=0.9, edgecolors="#111827", linewidths=0.6, label=ds["backend"])
        for r, xe, yv in zip(tiles, cz_errs, vis):
            ax6.annotate(f"T{r['tile']['tile_id']}", (xe, yv), textcoords="offset points", xytext=(4, 3), fontsize=7.5)
    ax6.set_title("6. Local W3 Visibility vs. Calibrated Tile CZ Error", fontsize=10.5, fontweight="bold")
    ax6.set_xlabel("Mean Tile CZ Gate Error (%)")
    ax6.set_ylabel("Measured In-Situ W3 Visibility (%)")
    ax6.grid(True, alpha=0.25)
    ax6.legend(fontsize=8.5)

    qpu_str = " vs. ".join(f"{ds['backend']} ({ds['job_id']})" for ds in datasets)
    fig.suptitle(
        f"Chip-Wide Parallel Walsh-Hadamard Weight-3 Spectroscopy & Active Spectator Stress — {qpu_str}",
        fontsize=11.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chip-wide parallel Walsh-W3 spectroscopy across IBM Heron r2 QPUs.")
    parser.add_argument("--backends", nargs="+", default=["ibm_kingston", "ibm_fez"])
    parser.add_argument("--max-tiles", type=int, default=8, help="Disjoint 5-qubit T-junction tiles per chip (8 -> 40 qubits).")
    parser.add_argument("--shots", type=int, default=16384, help="Shots per circuit (4 circuits per backend).")
    parser.add_argument("--cz-echo-repeats", type=int, default=2)
    parser.add_argument("--spectator-cz-per-block", type=int, default=8)
    parser.add_argument("--cal-theta-per-block", type=float, default=0.045)
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/chip_wide_w3"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    service = QiskitRuntimeService()
    datasets: list[dict[str, Any]] = []
    for b_name in args.backends:
        ds = run_single_backend(
            service,
            b_name,
            max_tiles=args.max_tiles,
            shots=args.shots,
            cz_echo_repeats=args.cz_echo_repeats,
            spectator_cz_per_block=args.spectator_cz_per_block,
            cal_theta_per_block=args.cal_theta_per_block,
            out_dir=args.out_dir,
            dry_run=args.dry_run,
        )
        datasets.append(ds)

    if args.dry_run:
        print("\nDry run complete across all backends (0 QPU time consumed).")
        return

    fig_path = args.out_dir / "chip_wide_w3_comparison.png"
    plot_multi_qpu_comparison(datasets, fig_path)
    print(f"\nSaved publication comparison figure -> {fig_path.resolve()}")


if __name__ == "__main__":
    main()
