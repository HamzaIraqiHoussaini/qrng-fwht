"""FFT-accelerated Toeplitz randomness extractor over GF(2) via the Leftover Hash Lemma."""

from __future__ import annotations

import hashlib
import math
import secrets
from dataclasses import dataclass

import numpy as np


@dataclass
class ExtractionResult:
    """Output of the FFT Toeplitz extractor along with cryptographic security parameters."""

    extracted_bits: np.ndarray  # 1D uint8 array of {0, 1}
    raw_bits_consumed: int
    extracted_bits_produced: int
    certified_min_entropy_bits: float
    security_epsilon: float
    num_blocks: int
    compression_ratio: float
    seed_sha256: str = ""

    def to_bytes(self) -> bytes:
        """Pack extracted bits into bytes (drops trailing partial byte if not multiple of 8)."""
        usable = (self.extracted_bits_produced // 8) * 8
        if usable == 0:
            return b""
        return np.packbits(self.extracted_bits[:usable]).tobytes()


class ToeplitzFFTExtractor:
    """Strong 2-universal Toeplitz randomness extractor computed in O(N log N) via FFT.

    Given an input bit vector x of length N with certified min-entropy (or Rényi-2 entropy) k,
    the Leftover Hash Lemma guarantees that a random m x N binary Toeplitz matrix T produces
    y = (T x) mod 2 within statistical (total variation) distance:
        Delta((T(X), S), (U_m, S)) <= 0.5 * 2^(-(k - m) / 2) = epsilon
    from uniform bits U_m, even given the public Toeplitz seed S.

    Setting:
        m = floor(k - 2 * log2(1 / (2 * epsilon)))
    guarantees cryptographic-grade uniformity (default epsilon = 2^-64 -> 126-bit margin).
    """

    def __init__(
        self,
        *,
        security_epsilon: float = 2.0 ** -64,
        max_block_bits: int = 65536,
        seed_bits: np.ndarray | None = None,
    ) -> None:
        if not 0.0 < security_epsilon < 0.5:
            raise ValueError("security_epsilon must be in (0, 0.5).")
        if max_block_bits < 256 or max_block_bits > (1 << 20):
            raise ValueError("max_block_bits must be between 256 and 2^20 for float64 FFT exactness.")
        self.security_epsilon = float(security_epsilon)
        self.max_block_bits = int(max_block_bits)
        self._fixed_seed_bits = (
            np.asarray(seed_bits, dtype=np.uint8) if seed_bits is not None else None
        )

    @property
    def lhl_margin_bits(self) -> float:
        """Entropy margin required per extraction block: 2 * log2(1 / (2 * epsilon))."""
        return 2.0 * math.log2(1.0 / (2.0 * self.security_epsilon))

    def output_length(self, certified_min_entropy_bits: float) -> int:
        """Maximum output bits m satisfying the Leftover Hash Lemma for a single block."""
        m = math.floor(certified_min_entropy_bits - self.lhl_margin_bits)
        return max(0, m)

    @staticmethod
    def _generate_seed(length: int) -> np.ndarray:
        """Generate a public Toeplitz seed of `length` bits using OS CSPRNG."""
        n_bytes = (length + 7) // 8
        raw = np.frombuffer(secrets.token_bytes(n_bytes), dtype=np.uint8)
        return np.unpackbits(raw)[:length]

    @staticmethod
    def toeplitz_matvec_fft(seed: np.ndarray, x: np.ndarray, m: int) -> np.ndarray:
        """Compute y = (T @ x) mod 2 in O((m + N) log(m + N)) using real FFT convolution.

        Toeplitz convention:
            T[i, j] = seed[m - 1 - i + j]   for 0 <= i < m, 0 <= j < N
        where len(seed) == m + N - 1 and len(x) == N.
        """
        n = x.shape[0]
        expected_seed = m + n - 1
        if seed.shape[0] != expected_seed:
            raise ValueError(f"Expected seed length {expected_seed}, got {seed.shape[0]}.")
        if m == 0:
            return np.empty(0, dtype=np.uint8)

        # Notice:
        #   y[i] = sum_{j=0}^{n-1} seed[(m - 1 - i) + j] * x[j]
        # Let x_rev[k] = x[n - 1 - k]. Then the standard linear convolution (seed * x_rev)
        # evaluated at index (m - 1 - i) + (n - 1) = (m + n - 2) - i equals y[i]!
        conv_len = expected_seed + n - 1
        fft_len = 1 << (conv_len - 1).bit_length()

        s_f = np.fft.rfft(seed.astype(np.float64), n=fft_len)
        x_rev_f = np.fft.rfft(x[::-1].astype(np.float64), n=fft_len)
        conv = np.fft.irfft(s_f * x_rev_f, n=fft_len)

        # Extract indices (m + n - 2) down to (n - 1) -> length m.
        raw_dots = conv[n - 1 : m + n - 1][::-1]
        rounded = np.rint(raw_dots)
        # Defensive exactness check: float64 rounding error must stay tiny (< 1e-4 << 0.5).
        max_err = float(np.max(np.abs(raw_dots - rounded)))
        if max_err > 1e-4:
            raise RuntimeError(
                f"FFT rounding drift ({max_err:.3e}) exceeded safety threshold; reduce max_block_bits."
            )
        return (rounded.astype(np.int64) & 1).astype(np.uint8)

    @staticmethod
    def toeplitz_matvec_direct(seed: np.ndarray, x: np.ndarray, m: int) -> np.ndarray:
        """Exact O(m * N) reference implementation over GF(2) for unit verification."""
        n = x.shape[0]
        if seed.shape[0] != m + n - 1:
            raise ValueError("Invalid seed length.")
        x_int = x.astype(np.int64)
        s_int = seed.astype(np.int64)
        y = np.empty(m, dtype=np.uint8)
        for i in range(m):
            start = m - 1 - i
            y[i] = int(np.dot(s_int[start : start + n], x_int) & 1)
        return y

    def extract(
        self,
        raw_bits: np.ndarray,
        certified_entropy_rate_per_bit: float,
    ) -> ExtractionResult:
        """Extract uniform true random bits from raw quantum bit blocks.

        Parameters
        ----------
        raw_bits : np.ndarray
            1D or 2D binary array of raw quantum measurement bits (values in {0, 1}).
        certified_entropy_rate_per_bit : float
            Conservative min-entropy per raw bit certified on a disjoint audit batch.
        """
        flat = np.asarray(raw_bits, dtype=np.uint8).reshape(-1)
        if flat.size == 0:
            raise ValueError("raw_bits is empty.")
        if not 0.0 < certified_entropy_rate_per_bit <= 1.0:
            raise ValueError("certified_entropy_rate_per_bit must be in (0, 1].")

        total_raw = int(flat.size)
        num_blocks = math.ceil(total_raw / self.max_block_bits)

        # Allocate per-block epsilon so total statistical distance across all blocks <= epsilon
        # (union bound for composable security).
        per_block_eps = self.security_epsilon / float(num_blocks)
        per_block_margin = 2.0 * math.log2(1.0 / (2.0 * per_block_eps))

        outputs: list[np.ndarray] = []
        total_min_entropy = 0.0
        consumed = 0
        seed_hasher = hashlib.sha256()

        for b in range(num_blocks):
            start = b * self.max_block_bits
            end = min(start + self.max_block_bits, total_raw)
            block = flat[start:end]
            n_block = int(block.size)
            k_block = n_block * certified_entropy_rate_per_bit
            m_block = math.floor(k_block - per_block_margin)
            if m_block <= 0:
                continue

            seed_len = m_block + n_block - 1
            if self._fixed_seed_bits is not None:
                if self._fixed_seed_bits.size < seed_len:
                    raise ValueError(
                        f"Provided seed_bits length ({self._fixed_seed_bits.size}) < required ({seed_len})."
                    )
                seed = self._fixed_seed_bits[:seed_len]
            else:
                seed = self._generate_seed(seed_len)

            seed_hasher.update(np.ascontiguousarray(seed, dtype=np.uint8).tobytes())
            outputs.append(self.toeplitz_matvec_fft(seed, block, m_block))
            total_min_entropy += k_block
            consumed += n_block

        if not outputs:
            raise ValueError(
                f"Not enough certified min-entropy ({total_raw * certified_entropy_rate_per_bit:.1f} bits) "
                f"to satisfy LHL security margin ({per_block_margin:.1f} bits). Collect more shots."
            )

        extracted = np.concatenate(outputs)
        produced = int(extracted.size)
        return ExtractionResult(
            extracted_bits=extracted,
            raw_bits_consumed=consumed,
            extracted_bits_produced=produced,
            certified_min_entropy_bits=total_min_entropy,
            security_epsilon=self.security_epsilon,
            num_blocks=len(outputs),
            compression_ratio=produced / float(consumed),
            seed_sha256=seed_hasher.hexdigest(),
        )
