"""Run the FWHT Crosstalk Audit + FFT Toeplitz QRNG pipeline on real IBM Quantum hardware.

Prerequisites:
  1. Create a free IBM Quantum Open Plan account (us-east region) at https://quantum.cloud.ibm.com
  2. Save your API token once:
       .venv/bin/python -c "from qiskit_ibm_runtime import QiskitRuntimeService; QiskitRuntimeService.save_account(channel='ibm_quantum_platform', token='YOUR_TOKEN', instance='YOUR_CRN', set_as_default=True, overwrite=True)"
  3. Run this script:
       .venv/bin/python run_ibm_hardware.py --backend ibm_kingston --qubits 8 --shots 40000 --out ibm_quantum.qpool.json
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chisquare, norm

from qrng_fwht import (
    QuantumRandom,
    ToeplitzFFTExtractor,
    audit_shots_fwht,
    build_y_basis_qrng_circuit,
    sample_ibm_hardware,
)


def audit_temporal_lag1(shots: np.ndarray) -> dict[str, object]:
    """Check shot-to-shot lag-1 autocorrelation per qubit (detects reset/drift leakage)."""
    signed = 1.0 - 2.0 * shots.astype(np.float64)
    n_shots, n_qubits = signed.shape
    corrs = []
    z_scores = []
    for q in range(n_qubits):
        r = float(np.mean(signed[:-1, q] * signed[1:, q]))
        corrs.append(r)
        z_scores.append(abs(r) * math.sqrt(n_shots - 1))
    # Bonferroni threshold at alpha = 1e-4 across n_qubits.
    thr = float(math.sqrt(2.0 * math.log(2.0 * n_qubits / 1e-4) / (n_shots - 1)))
    return {
        "per_qubit_lag1": corrs,
        "max_abs_lag1": float(max(abs(c) for c in corrs)),
        "max_z_score": float(max(z_scores)),
        "bonferroni_threshold": thr,
        "num_significant": int(sum(abs(c) > thr for c in corrs)),
    }


def run_randomness_sanity_checks(extracted_bits: np.ndarray) -> dict[str, float]:
    """Run classical statistical sanity checks on extracted true quantum bits."""
    bits = np.asarray(extracted_bits, dtype=np.uint8)
    n_bits = bits.size

    ones = int(np.sum(bits))
    z_mono = (ones - 0.5 * n_bits) / math.sqrt(0.25 * n_bits)
    p_mono = float(2.0 * (1.0 - norm.cdf(abs(z_mono))))

    signed = 1.0 - 2.0 * bits.astype(np.float64)
    lag1_corr = float(np.mean(signed[:-1] * signed[1:]))
    z_lag1 = lag1_corr * math.sqrt(n_bits - 1)
    p_lag1 = float(2.0 * (1.0 - norm.cdf(abs(z_lag1))))

    n_bytes = n_bits // 8
    byte_vals = np.packbits(bits[: n_bytes * 8])
    counts = np.bincount(byte_vals, minlength=256)
    chi2_stat, p_chi2 = chisquare(counts)
    probs = counts / float(n_bytes)
    nonzero = probs[probs > 0]
    shannon_byte = float(-np.sum(nonzero * np.log2(nonzero)))

    return {
        "n_bits": float(n_bits),
        "ones_fraction": ones / float(n_bits),
        "monobit_p": p_mono,
        "lag1_corr": lag1_corr,
        "lag1_p": p_lag1,
        "byte_chi2": float(chi2_stat),
        "byte_chi2_p": float(p_chi2),
        "shannon_bits_per_byte": shannon_byte,
    }


def save_hardware_report_figure(
    backend_name: str,
    job_id: str,
    phys_qubits: list[int],
    pre_audit,
    post_audit,
    temporal_pre: dict[str, object],
    raw_audit_shots: np.ndarray,
    extracted_bits: np.ndarray,
    out_path: Path,
) -> None:
    """Save a 4-panel visual report of the live IBM Quantum hardware QRNG audit."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    colors_by_w = {1: "#2563eb", 2: "#d97706", 3: "#dc2626", 4: "#64748b"}

    def plot_fwht(ax, report, title: str, y_cap: float) -> None:
        coeffs = np.abs(report.walsh_coeffs[1:])
        weights = report.walsh_weights[1:]
        x = np.arange(1, len(coeffs) + 1)
        for w, label in [
            (1, "Weight-1 (bias)"),
            (2, "Weight-2 (pair)"),
            (3, "Weight-3 (triple)"),
            (4, "Weight >= 4"),
        ]:
            mask = (weights == w) if w < 4 else (weights >= 4)
            if np.any(mask):
                ax.scatter(
                    x[mask],
                    coeffs[mask],
                    s=26 if w in (1, 3) else 14,
                    alpha=0.9 if w in (1, 3) else 0.65,
                    color=colors_by_w[w],
                    label=label,
                    zorder=4 if w == 3 else 2,
                )
        thr = report.weight_bands[3].bonferroni_threshold
        ax.axhline(thr, color="#111827", linestyle="--", linewidth=1.2, label=f"Bonferroni thr ({thr:.3f})")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(f"Walsh-Hadamard Mode Index s (1..{len(coeffs)})")
        ax.set_ylabel("|Walsh Coefficient c(s)|")
        ax.set_ylim(-0.005, y_cap)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8, loc="upper right")

    y_cap = max(
        0.08,
        float(np.max(np.abs(pre_audit.walsh_coeffs[1:]))) * 1.25,
        pre_audit.weight_bands[3].bonferroni_threshold * 1.4,
    )
    plot_fwht(axes[0, 0], pre_audit, f"1. RAW {backend_name} Shots: FWHT Weight-1/2/3 Audit", y_cap)
    plot_fwht(axes[0, 1], post_audit, "2. After FFT Toeplitz Extraction (eps = 2^-64)", y_cap)

    # Panel 3: Per-qubit raw P(1) bias + temporal lag-1 reset autocorrelation.
    ax_q = axes[1, 0]
    p1_raw = np.mean(raw_audit_shots, axis=0)
    lag1_raw = np.asarray(temporal_pre["per_qubit_lag1"], dtype=np.float64)
    q_idx = np.arange(len(p1_raw))
    width = 0.38
    ax_q.bar(q_idx - width / 2, p1_raw - 0.5, width=width, color="#2563eb", alpha=0.85, label="Raw P(1) - 0.5 (bias)")
    ax_q.bar(q_idx + width / 2, lag1_raw, width=width, color="#d97706", alpha=0.85, label="Shot-to-shot lag-1 corr")
    ax_q.axhline(0.0, color="#111827", linewidth=1.0)
    ax_q.set_xticks(q_idx)
    ax_q.set_xticklabels([f"q{q}" for q in phys_qubits])
    ax_q.set_title(f"3. Physical Qubit Diagnostics on {backend_name}", fontsize=11, fontweight="bold")
    ax_q.set_xlabel("Physical Qubit")
    ax_q.set_ylabel("Deviation from Ideal 0.0")
    ax_q.grid(True, alpha=0.25)
    ax_q.legend(fontsize=8)

    # Panel 4: Extracted byte uniformity histogram.
    ax_hist = axes[1, 1]
    n_bytes = extracted_bits.size // 8
    byte_vals = np.packbits(extracted_bits[: n_bytes * 8])
    counts = np.bincount(byte_vals, minlength=256)
    expected = n_bytes / 256.0
    ax_hist.bar(np.arange(256), counts, width=1.0, color="#0d9488", alpha=0.85)
    ax_hist.axhline(expected, color="#111827", linestyle="--", linewidth=1.3, label=f"Expected uniform ({expected:.1f})")
    ax_hist.set_title("4. Extracted True Quantum Byte Distribution (0..255)", fontsize=11, fontweight="bold")
    ax_hist.set_xlabel("Byte Value")
    ax_hist.set_ylabel("Count")
    ax_hist.set_xlim(-1, 256)
    ax_hist.grid(True, alpha=0.25)
    ax_hist.legend(fontsize=8)

    fig.suptitle(
        f"Real IBM Quantum Hardware QRNG Audit — {backend_name} (job {job_id}, physical qubits {phys_qubits})",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Harvest, FWHT-audit, and FFT-Toeplitz-extract true quantum random bits from IBM Quantum."
    )
    parser.add_argument("--backend", type=str, default=None, help="IBM backend name (e.g. ibm_kingston). Defaults to least busy.")
    parser.add_argument("--instance", type=str, default=None, help="IBM Quantum instance CRN or name (optional).")
    parser.add_argument("--qubits", type=int, default=8, help="Number of qubits per shot (default: 8).")
    parser.add_argument("--shots", type=int, default=40000, help="Total shots (split 50/50 into audit + production).")
    parser.add_argument("--out", type=Path, default=Path("ibm_quantum.qpool.json"), help="Output quantum pool JSON file.")
    parser.add_argument("--plot", type=Path, default=Path("ibm_hardware_audit.png"), help="Output visual audit PNG.")
    args = parser.parse_args()

    qc = build_y_basis_qrng_circuit(num_qubits=args.qubits)

    print(f"Submitting {args.shots:,} shots of {args.qubits}-qubit Y-basis QRNG to IBM Quantum...")
    batch = sample_ibm_hardware(
        qc,
        num_shots=args.shots,
        backend_name=args.backend,
        instance=args.instance,
        circuit_type="y_basis_qrng",
    )
    job_id = str(batch.metadata.get("job_id", "unknown"))
    phys_qubits = list(batch.metadata.get("physical_qubits", list(range(args.qubits))))
    print(f"Completed on {batch.backend_name} (job_id={job_id}, physical_qubits={phys_qubits}).")

    audit_batch, prod_batch = batch.split(audit_fraction=0.5)
    pre_audit = audit_shots_fwht(audit_batch.shots, alpha=1e-4, confidence_delta=1e-6)
    temporal_pre = audit_temporal_lag1(audit_batch.shots)
    print("\n--- RAW HARDWARE FWHT CROSSTALK AUDIT (disjoint audit split) ---")
    print(pre_audit.format_summary())
    print(
        f"  Temporal shot-to-shot lag-1: max|r|={temporal_pre['max_abs_lag1']:.4f} "
        f"(Z={temporal_pre['max_z_score']:.2f}, thr={temporal_pre['bonferroni_threshold']:.4f}, "
        f"sig={temporal_pre['num_significant']})"
    )

    extractor = ToeplitzFFTExtractor(security_epsilon=2.0 ** -64, max_block_bits=65536)
    extraction = extractor.extract(prod_batch.shots, pre_audit.certified_entropy_rate)
    print(
        f"\n--- FFT TOEPLITZ EXTRACTION (production split, eps <= {extraction.security_epsilon:.2e}) ---\n"
        f"  Raw production bits : {extraction.raw_bits_consumed:,}\n"
        f"  Extracted true bits : {extraction.extracted_bits_produced:,} "
        f"({extraction.extracted_bits_produced // 8:,} bytes)\n"
        f"  Compression ratio   : {100.0 * extraction.compression_ratio:.1f}% across {extraction.num_blocks} FFT blocks"
    )

    n_words = extraction.extracted_bits_produced // args.qubits
    post_words = extraction.extracted_bits[: n_words * args.qubits].reshape(n_words, args.qubits)
    post_audit = audit_shots_fwht(post_words, alpha=1e-4, confidence_delta=1e-6)
    print("\n--- POST-EXTRACTION FWHT VERIFICATION ---")
    print(post_audit.format_summary())

    stats = run_randomness_sanity_checks(extraction.extracted_bits)
    print(
        f"\n  Statistical sanity checks on {int(stats['n_bits']):,} true quantum bits:\n"
        f"    Monobit ones fraction : {stats['ones_fraction']:.5f} (p = {stats['monobit_p']:.4f})\n"
        f"    Lag-1 autocorrelation : {stats['lag1_corr']:+.5f} (p = {stats['lag1_p']:.4f})\n"
        f"    Byte chi-squared (255): {stats['byte_chi2']:.2f} (p = {stats['byte_chi2_p']:.4f})\n"
        f"    Shannon entropy/byte  : {stats['shannon_bits_per_byte']:.5f} / 8.00000 bits"
    )

    qrand = QuantumRandom(
        extraction.to_bytes(),
        certificate={
            "backend": batch.backend_name,
            "job_id": job_id,
            "physical_qubits": phys_qubits,
            "security_epsilon": extraction.security_epsilon,
            "raw_bits_consumed": extraction.raw_bits_consumed,
            "extracted_bits_produced": extraction.extracted_bits_produced,
            "temporal_audit": temporal_pre,
            "pre_audit": pre_audit.to_dict(),
            "post_audit": post_audit.to_dict(),
            "sanity_checks": stats,
        },
    )
    saved = qrand.save_pool(args.out)

    if pre_audit.walsh_coeffs is not None and post_audit.walsh_coeffs is not None:
        save_hardware_report_figure(
            backend_name=batch.backend_name,
            job_id=job_id,
            phys_qubits=phys_qubits,
            pre_audit=pre_audit,
            post_audit=post_audit,
            temporal_pre=temporal_pre,
            raw_audit_shots=audit_batch.shots,
            extracted_bits=extraction.extracted_bits,
            out_path=args.plot,
        )
        print(f"\nSaved visual hardware audit report: {args.plot.resolve()}")

    print(f"Saved {qrand.remaining_bytes:,} verified true quantum bytes to {saved.resolve()}")
    print("\nLive QuantumRandom samples drawn from real IBM Quantum hardware:")
    print(f"  randint(1, 100) x 10 : {[qrand.randint(1, 100) for _ in range(10)]}")
    print(f"  random() x 4         : {[round(qrand.random(), 6) for _ in range(4)]}")
    print(f"  gauss(0, 1) x 4      : {[round(qrand.gauss(0, 1), 4) for _ in range(4)]}")
    print(f"  randbytes(16).hex()  : {qrand.randbytes(16).hex()}")


if __name__ == "__main__":
    main()
