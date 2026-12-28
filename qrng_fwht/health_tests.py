"""NIST SP 800-90B §4.4 continuous health tests (RCT & APT) for raw quantum shot streams.

Implements:
  - Repetition Count Test (RCT, SP 800-90B §4.4.1):
        C_RCT = 1 + ceil(-log2(alpha) / H)
  - Adaptive Proportion Test (APT, SP 800-90B §4.4.2):
        Binomial upper-tail cutoff for window size W (default W=512 for binary alphabets,
        or W=1024) at false-positive probability alpha and p_max = 2^(-H).
  - Multi-qubit channel gating (per Billah et al., arXiv:2612.06168):
        Flags individual stuck/starved qubits and rejects the entire batch if the failing
        channel fraction exceeds `max_failed_channel_fraction` (default 0.10), preventing
        selective column-trimming from laundering a broken or attacked quantum device.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import binom


def compute_rct_cutoff(min_entropy_per_bit: float, alpha: float = 2.0 ** -20) -> int:
    """NIST SP 800-90B §4.4.1 exact Repetition Count Test cutoff C = 1 + ceil(-log2(alpha) / H)."""
    if not (0.0 < min_entropy_per_bit <= 1.0):
        raise ValueError(f"min_entropy_per_bit must be in (0, 1], got {min_entropy_per_bit}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    return 1 + math.ceil(-math.log2(alpha) / min_entropy_per_bit)


def compute_apt_cutoff(
    min_entropy_per_bit: float,
    window_size: int = 512,
    alpha: float = 2.0 ** -20,
) -> int:
    """NIST SP 800-90B §4.4.2 Adaptive Proportion Test cutoff for binary source.

    Within a window of `window_size` samples, the first sample A is fixed, and we count
    how many of the remaining (window_size - 1) samples equal A (plus 1 for A itself).
    Under worst-case p_max = 2^(-H), choose the smallest cutoff C such that:
        P(1 + Binom(W - 1, p_max) >= C) <= alpha.
    """
    if not (0.0 < min_entropy_per_bit <= 1.0):
        raise ValueError(f"min_entropy_per_bit must be in (0, 1], got {min_entropy_per_bit}")
    if window_size < 16:
        raise ValueError(f"window_size must be >= 16, got {window_size}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    p_max = 2.0 ** (-min_entropy_per_bit)
    # binom.isf(alpha, n, p) returns smallest k such that P(X > k) <= alpha => P(X >= k + 1) <= alpha.
    # Total count in window is B = 1 + X, so P(B >= k + 2) <= alpha.
    k = int(binom.isf(alpha, window_size - 1, p_max))
    cutoff = min(window_size, k + 2)
    # Verify exact survival probability and adjust if boundary rounding occurred.
    while cutoff > 1 and float(binom.sf(cutoff - 2, window_size - 1, p_max)) > alpha:
        cutoff += 1
    return min(window_size, cutoff)


@dataclass
class ChannelHealthResult:
    """Per-qubit NIST SP 800-90B RCT & APT health test result."""

    channel: int
    num_samples: int
    max_run_length: int
    rct_cutoff: int
    rct_passed: bool
    max_window_count: int
    apt_cutoff: int
    apt_window_size: int
    num_apt_windows: int
    apt_passed: bool
    empirical_p1: float
    empirical_h_inf: float

    @property
    def passed(self) -> bool:
        return self.rct_passed and self.apt_passed

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "num_samples": self.num_samples,
            "max_run_length": self.max_run_length,
            "rct_cutoff": self.rct_cutoff,
            "rct_passed": self.rct_passed,
            "max_window_count": self.max_window_count,
            "apt_cutoff": self.apt_cutoff,
            "apt_window_size": self.apt_window_size,
            "num_apt_windows": self.num_apt_windows,
            "apt_passed": self.apt_passed,
            "empirical_p1": self.empirical_p1,
            "empirical_h_inf": self.empirical_h_inf,
            "passed": self.passed,
        }


@dataclass
class HealthTestReport:
    """Batch-level NIST SP 800-90B §4.4 continuous health test report across all qubit channels."""

    passed: bool
    assumed_h_per_bit: float
    alpha: float
    rct_cutoff: int
    apt_window_size: int
    apt_cutoff: int
    num_channels: int
    num_samples_per_channel: int
    passed_channels: list[int]
    failed_channels: list[int]
    failed_fraction: float
    max_failed_channel_fraction: float
    channel_results: list[ChannelHealthResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "standard": "NIST SP 800-90B §4.4 (RCT + APT)",
            "passed": self.passed,
            "assumed_h_per_bit": self.assumed_h_per_bit,
            "alpha": self.alpha,
            "rct_cutoff": self.rct_cutoff,
            "apt_window_size": self.apt_window_size,
            "apt_cutoff": self.apt_cutoff,
            "num_channels": self.num_channels,
            "num_samples_per_channel": self.num_samples_per_channel,
            "passed_channels": self.passed_channels,
            "failed_channels": self.failed_channels,
            "failed_fraction": self.failed_fraction,
            "max_failed_channel_fraction": self.max_failed_channel_fraction,
            "worst_max_run_length": max((c.max_run_length for c in self.channel_results), default=0),
            "worst_apt_window_count": max((c.max_window_count for c in self.channel_results), default=0),
            "min_channel_h_inf": min((c.empirical_h_inf for c in self.channel_results), default=0.0),
        }

    def format_summary(self) -> str:
        badge = "PASS" if self.passed else "FAIL"
        worst_run = max((c.max_run_length for c in self.channel_results), default=0)
        worst_apt = max((c.max_window_count for c in self.channel_results), default=0)
        return (
            f"NIST SP 800-90B Health Tests [{badge}] "
            f"(H={self.assumed_h_per_bit:.3f}, alpha={self.alpha:.2e}):\n"
            f"  Channels passed : {len(self.passed_channels)}/{self.num_channels} "
            f"(failed={self.failed_channels}, max allowed frac={self.max_failed_channel_fraction:.0%})\n"
            f"  RCT worst run   : {worst_run} < cutoff {self.rct_cutoff}\n"
            f"  APT worst count : {worst_apt} < cutoff {self.apt_cutoff} (W={self.apt_window_size})"
        )


def _max_run_length(bits: np.ndarray) -> int:
    """Compute maximum consecutive identical-bit run length in O(N) vectorized NumPy."""
    n = int(bits.shape[0])
    if n == 0:
        return 0
    if n == 1:
        return 1
    change_idx = np.flatnonzero(bits[1:] != bits[:-1]) + 1
    boundaries = np.concatenate(([0], change_idx, [n]))
    return int(np.max(np.diff(boundaries)))


def _max_apt_count(bits: np.ndarray, window_size: int) -> tuple[int, int]:
    """Run non-overlapping SP 800-90B §4.4.2 APT windows and return (max_count, num_windows)."""
    n = int(bits.shape[0])
    num_windows = n // window_size
    if num_windows == 0:
        return 0, 0
    trimmed = bits[: num_windows * window_size].reshape(num_windows, window_size)
    first_vals = trimmed[:, 0:1]
    counts = np.sum(trimmed == first_vals, axis=1)
    return int(np.max(counts)), int(num_windows)


def run_sp800_90b_health_tests(
    shots: np.ndarray,
    *,
    assumed_h_per_bit: float = 0.5,
    alpha: float = 2.0 ** -20,
    apt_window_size: int = 512,
    max_failed_channel_fraction: float = 0.10,
) -> HealthTestReport:
    """Run NIST SP 800-90B RCT & APT across every qubit channel of a `(num_shots, num_qubits)` array.

    Args:
        shots: Binary uint8 array of shape `(num_shots, num_qubits)` (or 1D stream).
        assumed_h_per_bit: Assessed or conservative min-entropy per bit in (0, 1].
        alpha: Target false-positive rate per test (NIST default 2^-20).
        apt_window_size: APT window length (512 for binary alphabet per SP 800-90B Table 1).
        max_failed_channel_fraction: Reject entire batch if more than this fraction of channels fail.
    """
    arr = np.asarray(shots, dtype=np.uint8)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"shots must be 1D or 2D binary array, got shape {arr.shape}")

    num_samples, num_channels = arr.shape
    h_clamped = float(min(1.0, max(1e-3, assumed_h_per_bit)))
    rct_cutoff = compute_rct_cutoff(h_clamped, alpha=alpha)
    apt_cutoff = compute_apt_cutoff(h_clamped, window_size=apt_window_size, alpha=alpha)

    results: list[ChannelHealthResult] = []
    passed_channels: list[int] = []
    failed_channels: list[int] = []

    for ch in range(num_channels):
        col = arr[:, ch]
        max_run = _max_run_length(col)
        rct_ok = max_run < rct_cutoff

        max_apt, n_win = _max_apt_count(col, apt_window_size)
        apt_ok = True if n_win == 0 else (max_apt < apt_cutoff)

        p1 = float(np.mean(col))
        p_max = max(p1, 1.0 - p1)
        emp_h = -math.log2(p_max) if p_max > 0.0 else 1.0

        res = ChannelHealthResult(
            channel=ch,
            num_samples=num_samples,
            max_run_length=max_run,
            rct_cutoff=rct_cutoff,
            rct_passed=rct_ok,
            max_window_count=max_apt,
            apt_cutoff=apt_cutoff,
            apt_window_size=apt_window_size,
            num_apt_windows=n_win,
            apt_passed=apt_ok,
            empirical_p1=p1,
            empirical_h_inf=emp_h,
        )
        results.append(res)
        if res.passed:
            passed_channels.append(ch)
        else:
            failed_channels.append(ch)

    failed_fraction = len(failed_channels) / float(num_channels) if num_channels > 0 else 1.0
    batch_passed = (len(passed_channels) > 0) and (failed_fraction <= max_failed_channel_fraction + 1e-12)

    return HealthTestReport(
        passed=batch_passed,
        assumed_h_per_bit=h_clamped,
        alpha=alpha,
        rct_cutoff=rct_cutoff,
        apt_window_size=apt_window_size,
        apt_cutoff=apt_cutoff,
        num_channels=num_channels,
        num_samples_per_channel=num_samples,
        passed_channels=passed_channels,
        failed_channels=failed_channels,
        failed_fraction=failed_fraction,
        max_failed_channel_fraction=max_failed_channel_fraction,
        channel_results=results,
    )
