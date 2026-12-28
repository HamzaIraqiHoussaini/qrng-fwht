"""Drop-in Python random.Random replacement backed by verified true quantum bits."""

from __future__ import annotations

import base64
import json
import random
from pathlib import Path
from typing import Any, Callable

import numpy as np

BPF = 53  # IEEE-754 float64 mantissa precision (matches CPython random.Random)
RECIP_BPF = 2.0 ** -BPF


class QuantumPoolExhaustedError(RuntimeError):
    """Raised when the true quantum entropy pool runs dry and no refill callback is set."""


class QuantumRandom(random.Random):
    """Subclass of Python's `random.Random` drawing strictly from audited quantum bits.

    All standard `random` methods (`random`, `randint`, `randrange`, `choice`, `choices`,
    `shuffle`, `sample`, `uniform`, `gauss`, `expovariate`, etc.) automatically inherit
    and pull from `getrandbits()` / `random()`.

    Unlike PRNGs, this generator refuses deterministic `.seed()` calls and refuses to
    silently fall back to pseudo-randomness when its quantum pool is depleted.
    """

    def __init__(
        self,
        quantum_bytes: bytes | bytearray | np.ndarray,
        *,
        certificate: dict[str, Any] | None = None,
        refill_fn: Callable[[], bytes] | None = None,
    ) -> None:
        # Deliberately bypass random.Random.__init__ seeding so no Mersenne Twister state is used.
        if isinstance(quantum_bytes, np.ndarray):
            arr = np.asarray(quantum_bytes, dtype=np.uint8).reshape(-1)
            usable = (arr.size // 8) * 8
            raw = np.packbits(arr[:usable]).tobytes()
        else:
            raw = bytes(quantum_bytes)

        self._pool = bytearray(raw)
        self._bit_buffer = 0
        self._bit_buffer_len = 0
        self._total_bits_consumed = 0
        self.gauss_next = None  # required by inherited random.Random.gauss()
        self.certificate = certificate or {}
        self._refill_fn = refill_fn

    @property
    def remaining_bits(self) -> int:
        return len(self._pool) * 8 + self._bit_buffer_len

    @property
    def remaining_bytes(self) -> int:
        return self.remaining_bits // 8

    @property
    def total_bits_consumed(self) -> int:
        return self._total_bits_consumed

    def add_entropy(self, quantum_bytes: bytes) -> None:
        """Append freshly audited & extracted quantum bytes to the pool."""
        self._pool.extend(quantum_bytes)

    def _refill_if_needed(self, required_bits: int) -> None:
        while self.remaining_bits < required_bits:
            if self._refill_fn is None:
                raise QuantumPoolExhaustedError(
                    f"Requested {required_bits} quantum bits, but only {self.remaining_bits} remain. "
                    "Fetch a fresh IBM Quantum batch or configure refill_fn."
                )
            fresh = self._refill_fn()
            if not fresh:
                raise QuantumPoolExhaustedError("refill_fn returned no bytes.")
            self._pool.extend(fresh)

    def getrandbits(self, k: int) -> int:
        """Return a non-negative Python int with k true quantum random bits."""
        if k < 0:
            raise ValueError("number of bits must be non-negative")
        if k == 0:
            return 0

        self._refill_if_needed(k)

        # Pull whole bytes from the pool into our bit buffer until we have at least k bits.
        if self._bit_buffer_len < k:
            needed_bits = k - self._bit_buffer_len
            needed_bytes = (needed_bits + 7) // 8
            chunk = bytes(self._pool[:needed_bytes])
            del self._pool[:needed_bytes]
            self._bit_buffer = (self._bit_buffer << (needed_bytes * 8)) | int.from_bytes(
                chunk, "big"
            )
            self._bit_buffer_len += needed_bytes * 8

        shift = self._bit_buffer_len - k
        result = self._bit_buffer >> shift
        self._bit_buffer &= (1 << shift) - 1
        self._bit_buffer_len = shift
        self._total_bits_consumed += k
        return result

    def randbytes(self, n: int) -> bytes:
        """Return n true quantum random bytes."""
        if n < 0:
            raise ValueError("number of bytes must be non-negative")
        if n == 0:
            return b""
        return self.getrandbits(n * 8).to_bytes(n, "big")

    def random(self) -> float:
        """Return the next true quantum random float in the range [0.0, 1.0)."""
        return self.getrandbits(BPF) * RECIP_BPF

    def seed(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError(
            "QuantumRandom draws from physical quantum measurements and cannot be deterministically seeded."
        )

    def getstate(self) -> Any:
        raise NotImplementedError("QuantumRandom does not have a replayable PRNG state.")

    def setstate(self, state: Any) -> None:
        raise NotImplementedError("QuantumRandom does not accept replayable PRNG state.")

    def save_pool(self, path: str | Path) -> Path:
        """Persist remaining verified quantum bytes + audit certificate to disk."""
        target = Path(path)
        payload = {
            "format": "qrng-fwht-pool-v1",
            "remaining_bytes": len(self._pool),
            "certificate": self.certificate,
            "entropy_b64": base64.b64encode(bytes(self._pool)).decode("ascii"),
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    @classmethod
    def from_pool(
        cls,
        path: str | Path,
        *,
        refill_fn: Callable[[], bytes] | None = None,
    ) -> "QuantumRandom":
        """Load a previously audited & extracted quantum entropy pool from disk."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        raw = base64.b64decode(payload["entropy_b64"])
        return cls(raw, certificate=payload.get("certificate", {}), refill_fn=refill_fn)
