"""End-to-end demonstration of the FWHT Crosstalk Audit + FFT Toeplitz QRNG pipeline."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chisquare, norm

from qrng_fwht import (
    QuantumRandom,
    ToeplitzFFTExtractor,
    audit_shots_fwht,
    build_crosstalk_noise_model,
    build_rcs_circuit,
    build_y_basis_qrng_circuit,
    compute_porter_thomas_xeb,
    sample_aer,
)


def run_randomness_sanity_checks(extracted_bits: np.ndarray) -> dict[str, float]:
    """Run classical statistical sanity checks on extracted quantum bits."""
    bits = np.asarray(extracted_bits, dtype=np.uint8)
    n_bits = bits.size

    # 1. Monobit frequency test (two-sided Z-test).
    ones = int(np.sum(bits))
    z_mono = (ones - 0.5 * n_bits) / math.sqrt(0.25 * n_bits)
    p_mono = float(2.0 * (1.0 - norm.cdf(abs(z_mono))))

    # 2. Lag-1 bit autocorrelation.
    signed = 1.0 - 2.0 * bits.astype(np.float64)
    lag1_corr = float(np.mean(signed[:-1] * signed[1:]))
    z_lag1 = lag1_corr * math.sqrt(n_bits - 1)
    p_lag1 = float(2.0 * (1.0 - norm.cdf(abs(z_lag1))))

    # 3. Byte uniformity chi-squared test + Shannon entropy per byte.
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


def save_report_figure(
    pre_audit,
    post_audit,
    pt_ideal,
    pt_xtalk,
    extracted_bits: np.ndarray,
    out_path: Path,
) -> None:
    """Create a 4-panel visual audit report comparing pre- and post-extraction statistics."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    colors_by_w = {1: "#2563eb", 2: "#d97706", 3: "#dc2626", 4: "#64748b"}

    def plot_fwht(ax, report, title: str) -> None:
        coeffs = np.abs(report.walsh_coeffs[1:])
        weights = report.walsh_weights[1:]
        x = np.arange(1, len(coeffs) + 1)
        for w, label in [(1, "Weight-1 (bias)"), (2, "Weight-2 (pair)"), (3, "Weight-3 (ZZZ crosstalk)"), (4, "Weight >= 4")]:
            mask = (weights == w) if w < 4 else (weights >= 4)
            if np.any(mask):
                ax.scatter(
                    x[mask],
                    coeffs[mask],
                    s=28 if w == 3 else 14,
                    alpha=0.9 if w == 3 else 0.65,
                    color=colors_by_w[w],
                    label=label,
                    zorder=4 if w == 3 else 2,
                )
        thr = report.weight_bands[3].bonferroni_threshold
        ax.axhline(thr, color="#111827", linestyle="--", linewidth=1.2, label=f"Bonferroni thr ({thr:.3f})")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Walsh-Hadamard Mode Index s (1..255)")
        ax.set_ylabel("|Walsh Coefficient c(s)|")
        ax.set_ylim(-0.01, max(0.50, float(np.max(coeffs)) * 1.15))
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8, loc="upper right")

    # Panel 1 & 2: FWHT before vs after FFT Toeplitz extraction.
    plot_fwht(axes[0, 0], pre_audit, "1. Raw Quantum Shots: FWHT Catches Weight-1 & Weight-3 Leaks")
    plot_fwht(axes[0, 1], post_audit, "2. After FFT Toeplitz Extraction (eps = 2^-64): All Leaks Erased")

    # Panel 3: Porter-Thomas distribution (ideal vs weight-3 crosstalk).
    ax_pt = axes[1, 0]
    dim = 1 << pt_ideal.num_qubits
    u_grid = np.linspace(0.0, 5.0, 200)
    ax_pt.plot(u_grid, np.exp(-u_grid), color="#111827", linewidth=2.0, label="Exact Porter-Thomas e^(-Np)")
    bins = np.linspace(0.0, 5.0, 26)
    ax_pt.hist(
        dim * pt_ideal.empirical_probs,
        bins=bins,
        density=True,
        alpha=0.45,
        color="#2563eb",
        label=f"Ideal RCS (XEB = {pt_ideal.linear_xeb:.2f})",
    )
    ax_pt.hist(
        dim * pt_xtalk.empirical_probs,
        bins=bins,
        density=True,
        alpha=0.45,
        color="#dc2626",
        label=f"RCS + Weight-3 Crosstalk (XEB = {pt_xtalk.linear_xeb:.2f})",
    )
    ax_pt.axvline(1.0, color="#64748b", linestyle=":", linewidth=1.5, label="Uniform White Noise (Np = 1)")
    ax_pt.set_title("3. Porter-Thomas RCS Fluctuations Under Weight-3 Crosstalk", fontsize=11, fontweight="bold")
    ax_pt.set_xlabel("Scaled Output Probability N * p(x)")
    ax_pt.set_ylabel("Probability Density")
    ax_pt.grid(True, alpha=0.25)
    ax_pt.legend(fontsize=8)

    # Panel 4: Byte uniformity of extracted QuantumRandom output.
    ax_hist = axes[1, 1]
    n_bytes = extracted_bits.size // 8
    byte_vals = np.packbits(extracted_bits[: n_bytes * 8])
    counts = np.bincount(byte_vals, minlength=256)
    expected = n_bytes / 256.0
    ax_hist.bar(np.arange(256), counts, width=1.0, color="#0d9488", alpha=0.8)
    ax_hist.axhline(expected, color="#111827", linestyle="--", linewidth=1.3, label=f"Expected uniform ({expected:.1f})")
    ax_hist.set_title("4. Extracted QuantumRandom Byte Distribution (0..255)", fontsize=11, fontweight="bold")
    ax_hist.set_xlabel("Byte Value")
    ax_hist.set_ylabel("Count")
    ax_hist.set_xlim(-1, 256)
    ax_hist.grid(True, alpha=0.25)
    ax_hist.legend(fontsize=8)

    fig.suptitle(
        "Quantum True RNG Pipeline: Qiskit Shots -> FWHT Weight-1/2/3 Audit -> FFT Toeplitz Extractor",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    print("=" * 78)
    print("QUANTUM TRUE RNG PIPELINE: Qiskit -> FWHT Audit -> FFT Toeplitz -> QuantumRandom")
    print("=" * 78)

    # ------------------------------------------------------------------
    # Step 1: Acquire noisy quantum shots (with asymmetric readout + weight-3 ZZZ crosstalk)
    # ------------------------------------------------------------------
    num_qubits = 8
    total_shots = 40_000
    qc = build_y_basis_qrng_circuit(
        num_qubits=num_qubits,
        zzz_couplings=[
            (0, 1, 2, 0.45),   # coherent weight-3 crosstalk -> <Y0 Y1 Y2> = -sin(0.45) ~= -0.435
            (3, 4, 5, -0.30),  # coherent weight-3 crosstalk -> <Y3 Y4 Y5> = +sin(0.30) ~= +0.296
        ],
    )
    noise = build_crosstalk_noise_model(
        num_qubits=num_qubits,
        readout_p0_given_1=0.035,  # T1 decay readout asymmetry (weight-1 bias)
        readout_p1_given_0=0.010,
        depol_1q=0.002,
        depol_2q=0.010,
    )

    print(f"\n[1/5] Sampling {total_shots:,} shots of {num_qubits}-qubit Y-basis QRNG circuit on Qiskit Aer...")
    batch = sample_aer(qc, num_shots=total_shots, noise_model=noise, seed_simulator=2026)
    audit_batch, prod_batch = batch.split(audit_fraction=0.5)
    print(f"      Split into disjoint audit ({audit_batch.num_shots:,} shots) & production ({prod_batch.num_shots:,} shots) sets.")

    # ------------------------------------------------------------------
    # Step 2: FWHT weight-1/2/3 crosstalk audit on the audit split
    # ------------------------------------------------------------------
    print("\n[2/5] Running FWHT Weight-1/2/3 Crosstalk Audit on RAW quantum shots...")
    pre_audit = audit_shots_fwht(audit_batch.shots, alpha=1e-4, confidence_delta=1e-6)
    print(pre_audit.format_summary())

    # ------------------------------------------------------------------
    # Step 3: FFT-accelerated Toeplitz extraction on the production split
    # ------------------------------------------------------------------
    print("\n[3/5] Running FFT-accelerated Toeplitz Extractor (Leftover Hash Lemma, eps = 2^-64)...")
    extractor = ToeplitzFFTExtractor(security_epsilon=2.0 ** -64, max_block_bits=65536)
    extraction = extractor.extract(prod_batch.shots, pre_audit.certified_entropy_rate)
    print(
        f"      Raw production bits : {extraction.raw_bits_consumed:,}\n"
        f"      Extracted true bits : {extraction.extracted_bits_produced:,} "
        f"({extraction.extracted_bits_produced // 8:,} bytes)\n"
        f"      Compression ratio   : {100.0 * extraction.compression_ratio:.1f}% "
        f"across {extraction.num_blocks} FFT blocks (eps <= {extraction.security_epsilon:.2e})"
    )

    # ------------------------------------------------------------------
    # Step 4: Re-audit extracted bits via FWHT + classical randomness tests
    # ------------------------------------------------------------------
    print("\n[4/5] Re-auditing EXTRACTED bits with FWHT (confirming crosstalk elimination)...")
    n_words = extraction.extracted_bits_produced // num_qubits
    post_words = extraction.extracted_bits[: n_words * num_qubits].reshape(n_words, num_qubits)
    post_audit = audit_shots_fwht(post_words, alpha=1e-4, confidence_delta=1e-6)
    print(post_audit.format_summary())

    stats = run_randomness_sanity_checks(extraction.extracted_bits)
    print(
        f"\n      Statistical sanity checks on {int(stats['n_bits']):,} extracted bits:\n"
        f"        Monobit ones fraction : {stats['ones_fraction']:.5f} (p = {stats['monobit_p']:.4f})\n"
        f"        Lag-1 autocorrelation : {stats['lag1_corr']:+.5f} (p = {stats['lag1_p']:.4f})\n"
        f"        Byte chi-squared (255): {stats['byte_chi2']:.2f} (p = {stats['byte_chi2_p']:.4f})\n"
        f"        Shannon entropy/byte  : {stats['shannon_bits_per_byte']:.5f} / 8.00000 bits"
    )

    # ------------------------------------------------------------------
    # Step 5: Porter-Thomas RCS comparison + QuantumRandom drop-in demo
    # ------------------------------------------------------------------
    print("\n[5/5] Running 8-qubit Porter-Thomas RCS comparison & QuantumRandom drop-in demo...")
    rcs_ideal_no_meas = build_rcs_circuit(num_qubits=8, depth=10, seed=101, measure=False)
    rcs_ideal = build_rcs_circuit(num_qubits=8, depth=10, seed=101, measure=True)
    rcs_xtalk = build_rcs_circuit(
        num_qubits=8,
        depth=10,
        seed=101,
        zzz_couplings_per_layer=[(0, 1, 2, 0.22), (3, 4, 5, -0.22)],
        measure=True,
    )
    pt_ideal = compute_porter_thomas_xeb(
        rcs_ideal_no_meas, sample_aer(rcs_ideal, num_shots=16384, seed_simulator=201)
    )
    pt_xtalk = compute_porter_thomas_xeb(
        rcs_ideal_no_meas,
        sample_aer(rcs_xtalk, num_shots=16384, noise_model=noise, seed_simulator=202),
    )
    print(
        f"      Ideal RCS Linear XEB               : {pt_ideal.linear_xeb:.3f} (ideal theory ~ 1.0)\n"
        f"      RCS + Weight-3 Crosstalk Linear XEB: {pt_xtalk.linear_xeb:.3f} "
        f"(TVD from ideal = {pt_xtalk.tvd_from_ideal:.3f})"
    )

    qrand = QuantumRandom(
        extraction.to_bytes(),
        certificate={
            "backend": batch.backend_name,
            "security_epsilon": extraction.security_epsilon,
            "pre_audit": pre_audit.to_dict(),
        },
    )
    pool_path = Path(__file__).parent / "demo_quantum_pool.qpool.json"
    qrand.save_pool(pool_path)

    print("\n      Drop-in Python `random.Random` demo using `QuantumRandom`:")
    print(f"        qrand.randint(1, 100) x 8 : {[qrand.randint(1, 100) for _ in range(8)]}")
    print(f"        qrand.random() x 4        : {[round(qrand.random(), 6) for _ in range(4)]}")
    cards = ["A♠", "K♥", "Q♦", "J♣", "10♠", "9♥"]
    qrand.shuffle(cards)
    print(f"        qrand.shuffle(cards)      : {cards}")
    print(f"        qrand.gauss(0, 1) x 4     : {[round(qrand.gauss(0, 1), 4) for _ in range(4)]}")
    print(f"        Remaining verified pool   : {qrand.remaining_bytes:,} bytes ({qrand.remaining_bits:,} bits)")
    print(f"        Saved pool + certificate  : {pool_path}")

    fig_path = Path(__file__).parent / "qrng_audit_report.png"
    save_report_figure(pre_audit, post_audit, pt_ideal, pt_xtalk, extraction.extracted_bits, fig_path)
    print(f"        Saved visual audit report : {fig_path}")


if __name__ == "__main__":
    main()
