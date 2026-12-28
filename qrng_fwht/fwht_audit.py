"""Fast Walsh-Hadamard Transform (FWHT) weight-1/2/3 crosstalk auditor and min-entropy estimator."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import numpy as np
from scipy.stats import beta


def fwht(vec: np.ndarray) -> np.ndarray:
    """Compute the unnormalized Fast Walsh-Hadamard Transform of a length-2^n vector in O(n 2^n).

    For a probability vector p[x] over x in {0, ..., 2^n - 1}:
        (fwht(p))[s] = sum_x p[x] * (-1)^(popcount(s & x)) = E[(-1)^(s . X)]
    so index 0 equals 1.0 and every index s != 0 is the exact Walsh-Fourier bias/correlation
    coefficient for the qubit subset specified by the 1-bits of s.
    """
    a = np.asarray(vec, dtype=np.float64).copy()
    n = a.shape[0]
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError(f"FWHT length must be a power of 2, got {n}.")
    h = 1
    while h < n:
        a = a.reshape(-1, 2 * h)
        left = a[:, :h].copy()
        right = a[:, h:]
        a[:, :h] = left + right
        a[:, h:] = left - right
        a = a.reshape(n)
        h <<= 1
    return a


def _mask_to_qubits(mask: int) -> tuple[int, ...]:
    qubits: list[int] = []
    bit = 0
    while mask:
        if mask & 1:
            qubits.append(bit)
        mask >>= 1
        bit += 1
    return tuple(qubits)


def _popcount_array(length: int) -> np.ndarray:
    """Return Hamming weight for every integer 0 <= s < length."""
    idx = np.arange(length, dtype=np.uint32)
    # Vectorized bit count (works up to 32-bit indices).
    bits = np.zeros(length, dtype=np.uint8)
    for shift in range(int(np.ceil(np.log2(max(length, 2))))):
        bits += ((idx >> shift) & 1).astype(np.uint8)
    return bits


@dataclass
class WeightBandStats:
    """Summary statistics for Walsh-Hadamard coefficients of a fixed Hamming weight."""

    weight: int
    num_modes: int
    max_abs_coeff: float
    max_z_score: float
    bonferroni_threshold: float
    num_significant: int
    spectral_energy_raw: float
    spectral_energy_unbiased: float
    top_modes: list[tuple[tuple[int, ...], float, float]]  # (qubits, coeff, z_score)


@dataclass
class ConnectedCumulantStats:
    """Pure irreducible (connected) multi-qubit cumulant summary (kappa_2 or kappa_3)."""

    order: int
    num_modes: int
    max_abs_cumulant: float
    max_z_score: float
    bonferroni_threshold: float
    num_significant: int
    top_modes: list[tuple[tuple[int, ...], float, float]]  # (qubits, cumulant, z_score)


@dataclass
class FWHTAuditReport:
    """Complete FWHT crosstalk audit and conservative entropy certification."""

    num_shots: int
    num_qubits: int
    audit_mode: str  # "exact_fwht" (n <= 14) or "direct_low_weight" (n > 14)
    alpha: float
    confidence_delta: float
    weight_bands: dict[int, WeightBandStats]
    higher_weight_energy_raw: float
    higher_weight_energy_unbiased: float
    empirical_p_max: float
    clopper_pearson_p_max_upper: float
    h_inf_per_shot_lower: float
    h2_per_shot_empirical: float
    h2_per_shot_unbiased: float
    h2_per_shot_lower: float
    certified_entropy_per_shot: float
    connected_cumulants: dict[int, ConnectedCumulantStats] = field(default_factory=dict)
    walsh_coeffs: np.ndarray | None = field(default=None, repr=False)
    walsh_weights: np.ndarray | None = field(default=None, repr=False)

    @property
    def certified_entropy_rate(self) -> float:
        """Certified min-entropy per raw bit (in [0, 1])."""
        return self.certified_entropy_per_shot / float(self.num_qubits)

    def to_dict(self) -> dict[str, Any]:
        """Serialize audit report (excluding raw full spectrum array) to JSON-friendly dict."""
        return {
            "num_shots": self.num_shots,
            "num_qubits": self.num_qubits,
            "audit_mode": self.audit_mode,
            "alpha": self.alpha,
            "confidence_delta": self.confidence_delta,
            "empirical_p_max": self.empirical_p_max,
            "clopper_pearson_p_max_upper": self.clopper_pearson_p_max_upper,
            "h_inf_per_shot_lower": self.h_inf_per_shot_lower,
            "h2_per_shot_empirical": self.h2_per_shot_empirical,
            "h2_per_shot_unbiased": self.h2_per_shot_unbiased,
            "h2_per_shot_lower": self.h2_per_shot_lower,
            "certified_entropy_per_shot": self.certified_entropy_per_shot,
            "certified_entropy_rate_per_bit": self.certified_entropy_rate,
            "weight_bands": {
                str(w): {
                    "num_modes": b.num_modes,
                    "max_abs_coeff": b.max_abs_coeff,
                    "max_z_score": b.max_z_score,
                    "bonferroni_threshold": b.bonferroni_threshold,
                    "num_significant": b.num_significant,
                    "spectral_energy_raw": b.spectral_energy_raw,
                    "spectral_energy_unbiased": b.spectral_energy_unbiased,
                    "top_modes": [
                        {"qubits": list(q), "coeff": c, "z_score": z}
                        for q, c, z in b.top_modes
                    ],
                }
                for w, b in self.weight_bands.items()
            },
            "connected_cumulants": {
                str(o): {
                    "num_modes": c.num_modes,
                    "max_abs_cumulant": c.max_abs_cumulant,
                    "max_z_score": c.max_z_score,
                    "bonferroni_threshold": c.bonferroni_threshold,
                    "num_significant": c.num_significant,
                    "top_modes": [
                        {"qubits": list(q), "cumulant": val, "z_score": z}
                        for q, val, z in c.top_modes
                    ],
                }
                for o, c in self.connected_cumulants.items()
            },
        }

    def format_summary(self) -> str:
        lines = [
            f"FWHT Crosstalk Audit ({self.audit_mode}): {self.num_shots:,} shots x {self.num_qubits} qubits",
            f"  Bonferroni alpha={self.alpha:g}, entropy confidence 1-delta=1-{self.confidence_delta:g}",
        ]
        for w in sorted(self.weight_bands):
            b = self.weight_bands[w]
            status = "LEAK DETECTED" if b.num_significant > 0 else "clean"
            lines.append(
                f"  Weight-{w} ({b.num_modes:4d} modes): max|c|={b.max_abs_coeff:.4f} "
                f"(Z={b.max_z_score:.2f}, thr={b.bonferroni_threshold:.4f}) "
                f"| sig={b.num_significant:3d} [{status}] | energy_unbiased={b.spectral_energy_unbiased:.5f}"
            )
            if b.top_modes:
                top_str = ", ".join(
                    f"q{list(q)}:{c:+.4f} (Z={z:.1f})" for q, c, z in b.top_modes[:3]
                )
                lines.append(f"      top modes: {top_str}")
        for order in sorted(self.connected_cumulants):
            cc = self.connected_cumulants[order]
            status = "IRREDUCIBLE CORR" if cc.num_significant > 0 else "clean"
            lines.append(
                f"  Connected kappa_{order} ({cc.num_modes:2d} modes): max|k{order}|={cc.max_abs_cumulant:.4f} "
                f"(Z={cc.max_z_score:.2f}, thr={cc.bonferroni_threshold:.4f}) | sig={cc.num_significant:2d} [{status}]"
            )
            if cc.top_modes:
                top_str = ", ".join(
                    f"q{list(q)}:{val:+.4f} (Z={z:.1f})" for q, val, z in cc.top_modes[:3]
                )
                lines.append(f"      top kappa_{order}: {top_str}")
        lines.extend(
            [
                f"  Empirical max p(x): {self.empirical_p_max:.6f} "
                f"(Clopper-Pearson upper: {self.clopper_pearson_p_max_upper:.6f})",
                f"  H_inf lower bound : {self.h_inf_per_shot_lower:.3f} / {self.num_qubits} bits/shot",
                f"  H_2 (Parseval)    : empirical={self.h2_per_shot_empirical:.3f}, "
                f"unbiased={self.h2_per_shot_unbiased:.3f}, lower={self.h2_per_shot_lower:.3f} bits/shot",
                f"  Certified entropy : {self.certified_entropy_per_shot:.3f} bits/shot "
                f"({100.0 * self.certified_entropy_rate:.1f}% rate)",
            ]
        )
        return "\n".join(lines)


def _clopper_pearson_upper(k: int, n: int, tail_prob: float) -> float:
    """Exact one-sided Clopper-Pearson upper confidence bound for Binomial(n, p)."""
    if k >= n:
        return 1.0
    return float(beta.ppf(1.0 - tail_prob, k + 1, n - k))


def _summarize_band(
    weight: int,
    modes: list[tuple[tuple[int, ...], float]],
    num_shots: int,
    alpha: float,
    total_tested_modes: int,
    top_k: int = 5,
) -> WeightBandStats:
    num_modes = len(modes)
    if num_modes == 0:
        return WeightBandStats(
            weight=weight,
            num_modes=0,
            max_abs_coeff=0.0,
            max_z_score=0.0,
            bonferroni_threshold=0.0,
            num_significant=0,
            spectral_energy_raw=0.0,
            spectral_energy_unbiased=0.0,
            top_modes=[],
        )

    coeffs = np.array([c for _, c in modes], dtype=np.float64)
    abs_coeffs = np.abs(coeffs)
    z_scores = np.sqrt(num_shots) * abs_coeffs
    # Hoeffding union-bound threshold across all tested non-zero modes.
    bonf_thr = float(np.sqrt(2.0 * np.log(2.0 * max(total_tested_modes, 1) / alpha) / num_shots))
    num_sig = int(np.sum(abs_coeffs > bonf_thr))

    # Unbiased estimator of E[c(s)^2] = (M * c_hat^2 - 1) / (M - 1), clipped at 0.
    raw_energy = float(np.sum(coeffs ** 2))
    unbiased_sq = (num_shots * (coeffs ** 2) - 1.0) / max(num_shots - 1, 1)
    unbiased_energy = float(np.sum(np.maximum(unbiased_sq, 0.0)))

    order = np.argsort(-abs_coeffs)[:top_k]
    top_modes = [(modes[i][0], float(coeffs[i]), float(z_scores[i])) for i in order]

    return WeightBandStats(
        weight=weight,
        num_modes=num_modes,
        max_abs_coeff=float(np.max(abs_coeffs)),
        max_z_score=float(np.max(z_scores)),
        bonferroni_threshold=bonf_thr,
        num_significant=num_sig,
        spectral_energy_raw=raw_energy,
        spectral_energy_unbiased=unbiased_energy,
        top_modes=top_modes,
    )


def compute_connected_cumulants_from_walsh(
    w1_map: dict[tuple[int, ...], float],
    w2_map: dict[tuple[int, ...], float],
    w3_map: dict[tuple[int, ...], float],
    num_qubits: int,
    num_shots: int,
    alpha: float,
    top_k: int = 5,
) -> dict[int, ConnectedCumulantStats]:
    """Compute exact 2nd and 3rd connected cumulants (Ursell functions) from Walsh moments.

    For binary +/-1 observables Y_i = (-1)^{x_i}:
      kappa_2(a, b)    = <Y_a Y_b> - <Y_a><Y_b>
      kappa_3(a, b, c) = <Y_a Y_b Y_c>
                         - <Y_a><Y_b Y_c> - <Y_b><Y_a Y_c> - <Y_c><Y_a Y_b>
                         + 2 <Y_a><Y_b><Y_c>

    Both vanish identically for product distributions even under large single-qubit bias,
    and kappa_3 vanishes even when two qubits are correlated while the third is independent.
    Under the null hypothesis of independent marginals, Var(kappa_2_hat) = (1 - m_a^2)(1 - m_b^2) / M
    and Var(kappa_3_hat) = (1 - m_a^2)(1 - m_b^2)(1 - m_c^2) / M.
    """
    out: dict[int, ConnectedCumulantStats] = {}

    # Connected order 2: kappa_2(a, b)
    k2_entries: list[tuple[tuple[int, ...], float, float]] = []
    for a, b in combinations(range(num_qubits), 2):
        ma, mb = w1_map[(a,)], w1_map[(b,)]
        mab = w2_map[(a, b)]
        k2 = mab - ma * mb
        var = max((1.0 - ma * ma) * (1.0 - mb * mb), 1e-6) / float(num_shots)
        z = abs(k2) / float(np.sqrt(var))
        k2_entries.append(((a, b), float(k2), float(z)))

    if k2_entries:
        # Bonferroni threshold on Z-score for two-sided normal tail alpha / num_modes.
        # Convert back to approximate coefficient threshold using 1/sqrt(M) scale for display.
        z_thr_2 = float(np.sqrt(2.0 * np.log(2.0 * len(k2_entries) / alpha)))
        k2_sorted = sorted(k2_entries, key=lambda t: -t[2])
        out[2] = ConnectedCumulantStats(
            order=2,
            num_modes=len(k2_entries),
            max_abs_cumulant=float(max(abs(v) for _, v, _ in k2_entries)),
            max_z_score=float(k2_sorted[0][2]),
            bonferroni_threshold=float(z_thr_2 / np.sqrt(num_shots)),
            num_significant=int(sum(z > z_thr_2 for _, _, z in k2_entries)),
            top_modes=k2_sorted[:top_k],
        )

    # Connected order 3: kappa_3(a, b, c)
    k3_entries: list[tuple[tuple[int, ...], float, float]] = []
    for a, b, c in combinations(range(num_qubits), 3):
        ma, mb, mc = w1_map[(a,)], w1_map[(b,)], w1_map[(c,)]
        mab, mac, mbc = w2_map[(a, b)], w2_map[(a, c)], w2_map[(b, c)]
        mabc = w3_map[(a, b, c)]
        k3 = mabc - ma * mbc - mb * mac - mc * mab + 2.0 * ma * mb * mc
        var = max((1.0 - ma * ma) * (1.0 - mb * mb) * (1.0 - mc * mc), 1e-6) / float(num_shots)
        z = abs(k3) / float(np.sqrt(var))
        k3_entries.append(((a, b, c), float(k3), float(z)))

    if k3_entries:
        z_thr_3 = float(np.sqrt(2.0 * np.log(2.0 * len(k3_entries) / alpha)))
        k3_sorted = sorted(k3_entries, key=lambda t: -t[2])
        out[3] = ConnectedCumulantStats(
            order=3,
            num_modes=len(k3_entries),
            max_abs_cumulant=float(max(abs(v) for _, v, _ in k3_entries)),
            max_z_score=float(k3_sorted[0][2]),
            bonferroni_threshold=float(z_thr_3 / np.sqrt(num_shots)),
            num_significant=int(sum(z > z_thr_3 for _, _, z in k3_entries)),
            top_modes=k3_sorted[:top_k],
        )

    return out


def audit_shots_fwht(
    shots: np.ndarray,
    *,
    alpha: float = 1e-4,
    confidence_delta: float = 1e-6,
    max_exact_qubits: int = 14,
) -> FWHTAuditReport:
    """Audit raw quantum shots for weight-1/2/3 crosstalk and certify min-entropy per shot.

    Parameters
    ----------
    shots : np.ndarray
        Binary matrix of shape (num_shots, num_qubits) with entries in {0, 1}.
    alpha : float
        Family-wise false-positive rate for Bonferroni significance flags on Walsh modes.
    confidence_delta : float
        Failure probability for the conservative finite-sample min-entropy lower bound.
    max_exact_qubits : int
        Use full O(n 2^n) FWHT up to this many qubits; above this, audit all weight-1/2/3
        modes directly (scaling cleanly to 100+ qubit IBM Quantum processors).
    """
    arr = np.asarray(shots, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D shots array (M, n), got shape {arr.shape}.")
    num_shots, num_qubits = arr.shape
    if num_shots < 10 or num_qubits < 1:
        raise ValueError("Need at least 10 shots and 1 qubit to audit.")

    if num_qubits <= max_exact_qubits:
        dim = 1 << num_qubits
        bit_weights = 1 << np.arange(num_qubits, dtype=np.int64)
        indices = arr.astype(np.int64) @ bit_weights
        counts = np.bincount(indices, minlength=dim)
        probs = counts / float(num_shots)

        coeffs = fwht(probs)
        popcounts = _popcount_array(dim)

        total_tested = dim - 1
        weight_bands: dict[int, WeightBandStats] = {}
        mode_maps: dict[int, dict[tuple[int, ...], float]] = {1: {}, 2: {}, 3: {}}
        for w in (1, 2, 3):
            mask_indices = np.flatnonzero(popcounts == w)
            modes = [(_mask_to_qubits(int(m)), float(coeffs[m])) for m in mask_indices]
            mode_maps[w] = dict(modes)
            weight_bands[w] = _summarize_band(w, modes, num_shots, alpha, total_tested)

        connected = compute_connected_cumulants_from_walsh(
            mode_maps[1], mode_maps[2], mode_maps[3], num_qubits, num_shots, alpha
        )

        higher_mask = popcounts >= 4
        higher_coeffs = coeffs[higher_mask]
        higher_raw = float(np.sum(higher_coeffs ** 2))
        higher_unbiased = float(
            np.sum(np.maximum((num_shots * (higher_coeffs ** 2) - 1.0) / max(num_shots - 1, 1), 0.0))
        )

        # Conservative finite-sample min-entropy via exact Clopper-Pearson upper bound on max p(x)
        # with union bound over all 2^n outcomes.
        k_max = int(np.max(counts))
        p_max_emp = k_max / float(num_shots)
        p_max_upper = _clopper_pearson_upper(k_max, num_shots, confidence_delta / float(dim))
        h_inf_lower = float(max(0.0, -np.log2(p_max_upper)))

        # Parseval's identity in Walsh-Hadamard space:
        #   sum_x p(x)^2 = (1 / 2^n) * (1 + sum_{s != 0} c(s)^2)
        # Unbiased estimator of sum_x p(x)^2 is: sum_x k_x (k_x - 1) / (M (M - 1)).
        collision_emp = float(np.sum(probs ** 2))
        collision_unbiased = float(
            np.sum(counts.astype(np.float64) * (counts.astype(np.float64) - 1.0))
            / (num_shots * max(num_shots - 1, 1))
        )
        collision_unbiased = max(collision_unbiased, 1.0 / float(dim))

        # Hoeffding/McDiarmid upper bound on collision probability (bounded difference <= 2/M).
        # Since H_2(X) >= H_inf(X) holds unconditionally for every distribution, max(h_inf_lower,
        # h2_mcdiarmid_lower) is a valid 1 - delta lower bound on H_2(X), while h_inf_lower is
        # our exact Clopper-Pearson lower bound on min-entropy H_inf(X).
        mcdiarmid_margin = float(np.sqrt(2.0 * np.log(1.0 / confidence_delta) / num_shots))
        collision_upper = min(1.0, collision_unbiased + mcdiarmid_margin)

        h2_emp = float(max(0.0, -np.log2(collision_emp)))
        h2_unbiased = float(max(0.0, -np.log2(collision_unbiased)))
        h2_lower = max(h_inf_lower, float(max(0.0, -np.log2(collision_upper))))

        # Certify strictly using the exact Clopper-Pearson min-entropy lower bound H_inf.
        certified = h_inf_lower

        return FWHTAuditReport(
            num_shots=num_shots,
            num_qubits=num_qubits,
            audit_mode="exact_fwht",
            alpha=alpha,
            confidence_delta=confidence_delta,
            weight_bands=weight_bands,
            higher_weight_energy_raw=higher_raw,
            higher_weight_energy_unbiased=higher_unbiased,
            empirical_p_max=p_max_emp,
            clopper_pearson_p_max_upper=p_max_upper,
            h_inf_per_shot_lower=h_inf_lower,
            h2_per_shot_empirical=h2_emp,
            h2_per_shot_unbiased=h2_unbiased,
            h2_per_shot_lower=h2_lower,
            certified_entropy_per_shot=certified,
            connected_cumulants=connected,
            walsh_coeffs=coeffs,
            walsh_weights=popcounts,
        )

    # Large-qubit fallback (n > max_exact_qubits): direct Walsh coefficients for weights 1, 2, 3
    # plus block-wise exact FWHT min-entropy certification across disjoint 8-qubit blocks.
    signed = 1.0 - 2.0 * arr.astype(np.float64)  # 0 -> +1, 1 -> -1
    modes_by_w: dict[int, list[tuple[tuple[int, ...], float]]] = {1: [], 2: [], 3: []}
    for i in range(num_qubits):
        modes_by_w[1].append(((i,), float(np.mean(signed[:, i]))))
    for i, j in combinations(range(num_qubits), 2):
        modes_by_w[2].append(((i, j), float(np.mean(signed[:, i] * signed[:, j]))))
    for i, j, k in combinations(range(num_qubits), 3):
        modes_by_w[3].append(((i, j, k), float(np.mean(signed[:, i] * signed[:, j] * signed[:, k]))))

    total_tested = sum(len(v) for v in modes_by_w.values())
    weight_bands = {
        w: _summarize_band(w, modes_by_w[w], num_shots, alpha, total_tested)
        for w in (1, 2, 3)
    }
    connected = compute_connected_cumulants_from_walsh(
        dict(modes_by_w[1]),
        dict(modes_by_w[2]),
        dict(modes_by_w[3]),
        num_qubits,
        num_shots,
        alpha,
    )

    # Conservative block-wise min-entropy bound across disjoint 8-qubit chunks.
    block_w = 8
    total_h_inf = 0.0
    for start in range(0, num_qubits, block_w):
        sub = arr[:, start : min(start + block_w, num_qubits)]
        sub_rep = audit_shots_fwht(
            sub,
            alpha=alpha,
            confidence_delta=confidence_delta / max(1, (num_qubits + block_w - 1) // block_w),
            max_exact_qubits=block_w,
        )
        total_h_inf += sub_rep.certified_entropy_per_shot

    # Penalize cross-block correlations conservatively using detected weight-2/3 leakage.
    cross_penalty = float(
        np.log2(
            1.0
            + weight_bands[2].spectral_energy_unbiased
            + weight_bands[3].spectral_energy_unbiased
        )
    )
    certified = max(0.0, total_h_inf - cross_penalty)

    return FWHTAuditReport(
        num_shots=num_shots,
        num_qubits=num_qubits,
        audit_mode="direct_low_weight",
        alpha=alpha,
        confidence_delta=confidence_delta,
        weight_bands=weight_bands,
        higher_weight_energy_raw=0.0,
        higher_weight_energy_unbiased=0.0,
        empirical_p_max=float("nan"),
        clopper_pearson_p_max_upper=float("nan"),
        h_inf_per_shot_lower=certified,
        h2_per_shot_empirical=float("nan"),
        h2_per_shot_unbiased=float("nan"),
        h2_per_shot_lower=certified,
        certified_entropy_per_shot=certified,
        connected_cumulants=connected,
    )
