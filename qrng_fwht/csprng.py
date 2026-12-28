"""Hybrid Quantum-Seeded CSPRNG (NIST SP 800-90A HMAC-SHA256-DRBG) & Verifiable Audit Receipts."""

from __future__ import annotations

import base64
import datetime as _dt
import hashlib
import hmac
import json
import os
import random
import string
import tempfile
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows fallback
    _fcntl = None  # type: ignore[assignment]

import numpy as np

from .fwht_audit import FWHTAuditReport
from .quantum_random import BPF, RECIP_BPF, QuantumPoolExhaustedError, QuantumRandom
from .toeplitz_fft import ExtractionResult

DEFAULT_PASSWORD_ALPHABET = (
    string.ascii_uppercase + string.ascii_lowercase + string.digits + "!@#$%^&*-_=+?"
)


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json_bytes(obj: dict[str, Any]) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


@dataclass
class ReceiptVerificationResult:
    """Result of cryptographically verifying a QuantumAuditReceipt (and optional pool)."""

    ok: bool
    checks: dict[str, bool]
    errors: list[str]
    receipt_sha256: str

    def format_summary(self) -> str:
        badge = "PASS" if self.ok else "FAIL"
        lines = [f"Quantum Audit Receipt Verification: [{badge}] (sha256={self.receipt_sha256[:16]}...)"]
        for name, passed in self.checks.items():
            lines.append(f"  - {name:34s}: {'OK' if passed else 'FAILED'}")
        for err in self.errors:
            lines.append(f"  ! ERROR: {err}")
        return "\n".join(lines)


class QuantumAuditReceipt:
    """Tamper-evident JSON certificate tying a quantum entropy pool to its hardware audit."""

    SCHEMA_VERSION = "qrng-fwht-receipt-v1"

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    @property
    def receipt_sha256(self) -> str:
        return str(self.payload.get("receipt_sha256", ""))

    @property
    def extracted_pool_sha256(self) -> str:
        return str(self.payload.get("commitments", {}).get("extracted_pool_sha256", ""))

    @classmethod
    def create(
        cls,
        *,
        backend_name: str,
        circuit_type: str,
        num_qubits: int,
        num_audit_shots: int,
        num_extract_shots: int,
        audit_report: FWHTAuditReport,
        extraction: ExtractionResult,
        audit_shots: np.ndarray,
        ibm_job_id: str | None = None,
        physical_qubits: list[int] | None = None,
        lag1_max_abs_r: float | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> "QuantumAuditReceipt":
        """Build and SHA-256-seal a verifiable audit receipt for a harvested quantum pool."""
        body: dict[str, Any] = {
            "schema_version": cls.SCHEMA_VERSION,
            "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "source": {
                "backend_name": backend_name,
                "ibm_job_id": ibm_job_id,
                "circuit_type": circuit_type,
                "num_qubits": int(num_qubits),
                "physical_qubits": physical_qubits,
                "num_audit_shots": int(num_audit_shots),
                "num_extract_shots": int(num_extract_shots),
                "disjoint_split": True,
            },
            "audit": {
                "audit_mode": audit_report.audit_mode,
                "alpha": float(audit_report.alpha),
                "confidence_delta": float(audit_report.confidence_delta),
                "h_inf_per_shot_lower": float(audit_report.h_inf_per_shot_lower),
                "h2_per_shot_unbiased": float(audit_report.h2_per_shot_unbiased),
                "certified_entropy_per_shot": float(audit_report.certified_entropy_per_shot),
                "lag1_max_abs_r": None if lag1_max_abs_r is None else float(lag1_max_abs_r),
                "weight_bands": {
                    str(w): {
                        "max_abs_coeff": float(b.max_abs_coeff),
                        "max_z_score": float(b.max_z_score),
                        "num_significant": int(b.num_significant),
                        "spectral_energy_unbiased": float(b.spectral_energy_unbiased),
                    }
                    for w, b in audit_report.weight_bands.items()
                },
                "connected_cumulants": {
                    str(o): {
                        "max_abs_cumulant": float(c.max_abs_cumulant),
                        "max_z_score": float(c.max_z_score),
                        "num_significant": int(c.num_significant),
                    }
                    for o, c in audit_report.connected_cumulants.items()
                },
            },
            "extraction": {
                "algorithm": "toeplitz_gf2_fft_leftover_hash",
                "raw_input_bits": int(extraction.raw_bits_consumed),
                "certified_min_entropy_bits": float(extraction.certified_min_entropy_bits),
                "output_bits": int(extraction.extracted_bits_produced),
                "output_bytes": int(len(extraction.to_bytes())),
                "num_blocks": int(extraction.num_blocks),
                "compression_ratio": float(extraction.compression_ratio),
                "epsilon_bound": float(extraction.security_epsilon),
            },
            "commitments": {
                "audit_shots_sha256": _sha256_hex(np.ascontiguousarray(audit_shots, dtype=np.uint8).tobytes()),
                "toeplitz_seed_sha256": str(extraction.seed_sha256),
                "extracted_pool_sha256": _sha256_hex(extraction.to_bytes()),
            },
        }
        if extra_metadata:
            body["metadata"] = extra_metadata

        digest = _sha256_hex(_canonical_json_bytes(body))
        payload = dict(body)
        payload["receipt_sha256"] = digest
        return cls(payload)

    def verify(
        self,
        *,
        initial_pool_bytes: bytes | None = None,
        pool_file_payload: dict[str, Any] | None = None,
        min_output_bits: int = 256,
        max_epsilon: float = 2.0 ** -64,
    ) -> ReceiptVerificationResult:
        """Verify canonical SHA-256 integrity, Leftover Hash bounds, and optional pool match."""
        checks: dict[str, bool] = {}
        errors: list[str] = []

        stored_hash = str(self.payload.get("receipt_sha256", ""))
        body = {k: v for k, v in self.payload.items() if k != "receipt_sha256"}
        recomputed_hash = _sha256_hex(_canonical_json_bytes(body))
        hash_ok = hmac.compare_digest(stored_hash, recomputed_hash)
        checks["receipt_sha256_integrity"] = hash_ok
        if not hash_ok:
            errors.append(
                f"Receipt hash mismatch (stored={stored_hash[:16]}..., recomputed={recomputed_hash[:16]}...)."
            )

        schema_ok = self.payload.get("schema_version") == self.SCHEMA_VERSION
        checks["schema_version"] = schema_ok
        if not schema_ok:
            errors.append(f"Unexpected schema_version: {self.payload.get('schema_version')!r}")

        src = self.payload.get("source", {})
        disjoint_ok = (
            bool(src.get("disjoint_split"))
            and int(src.get("num_audit_shots", 0)) > 0
            and int(src.get("num_extract_shots", 0)) > 0
        )
        checks["disjoint_audit_extract_split"] = disjoint_ok
        if not disjoint_ok:
            errors.append("Audit and extraction shot batches are not confirmed disjoint.")

        ext = self.payload.get("extraction", {})
        out_bits = int(ext.get("output_bits", 0))
        eps = float(ext.get("epsilon_bound", 1.0))
        bits_ok = out_bits >= min_output_bits
        eps_ok = eps <= max_epsilon * (1.0 + 1e-12)
        checks["min_certified_output_bits"] = bits_ok
        checks["leftover_hash_epsilon_bound"] = eps_ok
        if not bits_ok:
            errors.append(f"Output bits {out_bits} below required minimum {min_output_bits}.")
        if not eps_ok:
            errors.append(f"Leftover Hash epsilon {eps:.3e} exceeds {max_epsilon:.3e}.")

        expected_pool_hash = self.extracted_pool_sha256
        if initial_pool_bytes is not None:
            actual_hash = _sha256_hex(initial_pool_bytes)
            pool_ok = hmac.compare_digest(actual_hash, expected_pool_hash)
            checks["pool_bytes_sha256_match"] = pool_ok
            if not pool_ok:
                errors.append("Supplied pool bytes do not match receipt extracted_pool_sha256.")
        elif pool_file_payload is not None:
            consumed = int(pool_file_payload.get("bytes_consumed", 0))
            stored_initial = pool_file_payload.get("initial_pool_sha256")
            is_refilled = bool(pool_file_payload.get("refill_receipts"))
            if consumed == 0 and not is_refilled:
                raw = base64.b64decode(pool_file_payload["entropy_b64"])
                actual_hash = _sha256_hex(raw)
                pool_ok = hmac.compare_digest(actual_hash, expected_pool_hash)
                checks["pool_bytes_sha256_match"] = pool_ok
                if not pool_ok:
                    errors.append("Unconsumed pool bytes do not match receipt extracted_pool_sha256.")
            else:
                pool_ok = bool(
                    stored_initial and hmac.compare_digest(str(stored_initial), expected_pool_hash)
                )
                checks["pool_initial_commitment_match"] = pool_ok
                if not pool_ok:
                    errors.append("Pool initial_pool_sha256 commitment does not match receipt.")

        return ReceiptVerificationResult(
            ok=all(checks.values()) and not errors,
            checks=checks,
            errors=errors,
            receipt_sha256=recomputed_hash,
        )

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.payload, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "QuantumAuditReceipt":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))


def save_verified_pool(
    pool_bytes: bytes,
    receipt: QuantumAuditReceipt,
    pool_path: str | Path,
    receipt_path: str | Path | None = None,
) -> tuple[Path, Path]:
    """Atomically write an audited quantum pool (chmod 0600) and its SHA-256 receipt."""
    pool_target = Path(pool_path)
    pool_target.parent.mkdir(parents=True, exist_ok=True)
    if receipt_path is None:
        stem = pool_target.name
        if stem.endswith(".qpool.json"):
            rec_name = stem[: -len(".qpool.json")] + ".qreceipt.json"
        else:
            rec_name = pool_target.stem + ".qreceipt.json"
        receipt_target = pool_target.with_name(rec_name)
    else:
        receipt_target = Path(receipt_path)

    receipt.save(receipt_target)

    payload = {
        "format": "qrng-fwht-pool-v2",
        "initial_bytes": len(pool_bytes),
        "remaining_bytes": len(pool_bytes),
        "bytes_consumed": 0,
        "initial_pool_sha256": _sha256_hex(pool_bytes),
        "receipt_sha256": receipt.receipt_sha256,
        "receipt_path": str(receipt_target.resolve()),
        "certificate": receipt.payload,
        "entropy_b64": base64.b64encode(pool_bytes).decode("ascii"),
    }
    _atomic_write_json(pool_target, payload, mode=0o600)
    return pool_target, receipt_target


def _atomic_write_json(path: Path, payload: dict[str, Any], *, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


@contextmanager
def _pool_file_lock(pool_path: Path) -> Iterator[None]:
    """Cross-process exclusive advisory lock so concurrent processes never pop identical quantum bytes."""
    pool_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = pool_path.with_name(f".{pool_path.name}.lock")
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        os.fchmod(fd, 0o600)
        if _fcntl is not None:
            _fcntl.flock(fd, _fcntl.LOCK_EX)
        yield
    finally:
        try:
            if _fcntl is not None:
                _fcntl.flock(fd, _fcntl.LOCK_UN)
        finally:
            os.close(fd)


def consume_pool_bytes_atomic(pool_path: str | Path, num_bytes: int) -> tuple[bytes, dict[str, Any]]:
    """Atomically pop `num_bytes` from a disk pool file so quantum bytes are NEVER reused."""
    if num_bytes <= 0:
        raise ValueError("num_bytes must be positive")
    path = Path(pool_path)
    with _pool_file_lock(path):
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw = base64.b64decode(payload["entropy_b64"])
        if len(raw) < num_bytes:
            raise QuantumPoolExhaustedError(
                f"Requested {num_bytes} quantum bytes from {path}, but only {len(raw)} bytes remain. "
                "Run `qrng harvest` to fetch a fresh quantum batch."
            )

        consumed = raw[:num_bytes]
        remaining = raw[num_bytes:]

        if "initial_bytes" not in payload:
            payload["initial_bytes"] = len(raw)
        if "initial_pool_sha256" not in payload:
            payload["initial_pool_sha256"] = _sha256_hex(raw)
        payload["bytes_consumed"] = int(payload.get("bytes_consumed", 0)) + num_bytes
        payload["remaining_bytes"] = len(remaining)
        payload["entropy_b64"] = base64.b64encode(remaining).decode("ascii")
        _atomic_write_json(path, payload, mode=0o600)
        return consumed, payload


def append_pool_bytes_atomic(
    pool_path: str | Path,
    new_bytes: bytes,
    receipt: QuantumAuditReceipt,
    *,
    receipt_path: str | Path | None = None,
) -> dict[str, Any]:
    """Atomically append freshly harvested certified quantum bytes onto an existing pool file."""
    if not new_bytes:
        raise ValueError("new_bytes must be non-empty")
    path = Path(pool_path)
    with _pool_file_lock(path):
        if not path.exists():
            save_verified_pool(new_bytes, receipt, path, receipt_path=receipt_path)
            return json.loads(path.read_text(encoding="utf-8"))

        payload = json.loads(path.read_text(encoding="utf-8"))
        existing = base64.b64decode(payload.get("entropy_b64", ""))
        combined = existing + bytes(new_bytes)

        if receipt_path is None:
            rec_path_str = payload.get("receipt_path")
            if rec_path_str:
                rec_target = Path(rec_path_str)
            elif path.name.endswith(".qpool.json"):
                rec_target = path.with_name(path.name[: -len(".qpool.json")] + ".qreceipt.json")
            else:
                rec_target = path.with_suffix(".qreceipt.json")
        else:
            rec_target = Path(receipt_path)

        receipt.save(rec_target)

        history = list(payload.get("refill_receipts", []))
        if payload.get("receipt_sha256") and payload["receipt_sha256"] not in history:
            history.append(payload["receipt_sha256"])
        history.append(receipt.receipt_sha256)

        payload["format"] = "qrng-fwht-pool-v2"
        payload["initial_bytes"] = int(payload.get("initial_bytes", len(existing))) + len(new_bytes)
        payload["remaining_bytes"] = len(combined)
        payload["initial_pool_sha256"] = _sha256_hex(new_bytes)
        payload["receipt_sha256"] = receipt.receipt_sha256
        payload["receipt_path"] = str(rec_target.resolve())
        payload["certificate"] = receipt.payload
        payload["refill_receipts"] = history[-32:]
        payload["entropy_b64"] = base64.b64encode(combined).decode("ascii")
        _atomic_write_json(path, payload, mode=0o600)
        return payload


class QuantumCSPRNG(random.Random):
    """Hybrid Quantum-Seeded CSPRNG (NIST SP 800-90A HMAC-SHA256-DRBG) as drop-in `random.Random`.

    Security properties:
      - Seeded with >= 256 bits (32 bytes) of audited, Toeplitz-extracted quantum entropy.
      - Optional defense-in-depth mixing with 256 bits of OS entropy (`mix_os_entropy=True`),
        guaranteeing security >= max(quantum_source, OS_CSPRNG).
      - Forward secrecy (backtracking resistance): internal HMAC key K and state V are updated
        after every generate() call so past outputs cannot be recovered from later state.
      - Supports explicit or automatic periodic reseeding from fresh quantum pools.
      - Refuses deterministic `.seed()`, `.getstate()`, and `.setstate()`.
    """

    MIN_QUANTUM_SEED_BYTES = 32
    MAX_BYTES_PER_REQUEST = 65536  # NIST SP 800-90A limit per single generate call

    def __init__(
        self,
        quantum_seed: bytes | bytearray,
        *,
        mix_os_entropy: bool = True,
        personalization: bytes = b"qrng-fwht-hmac-drbg-v1",
        receipt: QuantumAuditReceipt | dict[str, Any] | None = None,
        reseed_interval_bytes: int | None = None,
        reseed_fn: Callable[[], bytes] | None = None,
    ) -> None:
        q_seed = bytes(quantum_seed)
        if len(q_seed) < self.MIN_QUANTUM_SEED_BYTES:
            raise ValueError(
                f"QuantumCSPRNG requires at least {self.MIN_QUANTUM_SEED_BYTES} bytes (256 bits) "
                f"of certified quantum seed, got {len(q_seed)} bytes."
            )

        self._K = b"\x00" * 32
        self._V = b"\x01" * 32
        self._bit_buffer = 0
        self._bit_buffer_len = 0
        self._bytes_generated = 0
        self._bytes_since_reseed = 0
        self._reseed_count = 0
        self._mix_os_entropy = bool(mix_os_entropy)
        self._reseed_interval_bytes = reseed_interval_bytes
        self._reseed_fn = reseed_fn
        self.gauss_next = None  # required by inherited random.Random.gauss()

        if isinstance(receipt, QuantumAuditReceipt):
            self.receipt_payload = receipt.payload
        else:
            self.receipt_payload = receipt or {}

        nonce = os.urandom(32) if self._mix_os_entropy else b""
        self._hmac_drbg_update(q_seed + nonce + bytes(personalization))

    def _hmac(self, key: bytes, msg: bytes) -> bytes:
        return hmac.new(key, msg, hashlib.sha256).digest()

    def _hmac_drbg_update(self, provided_data: bytes | None = None) -> None:
        """NIST SP 800-90A Section 10.1.2.2 HMAC_DRBG_Update."""
        data = b"" if provided_data is None else provided_data
        self._K = self._hmac(self._K, self._V + b"\x00" + data)
        self._V = self._hmac(self._K, self._V)
        if provided_data:
            self._K = self._hmac(self._K, self._V + b"\x01" + data)
            self._V = self._hmac(self._K, self._V)

    def reseed_from_quantum(self, quantum_seed: bytes, *, additional_input: bytes = b"") -> None:
        """Mix >= 256 bits of fresh certified quantum entropy into the live DRBG state."""
        q_seed = bytes(quantum_seed)
        if len(q_seed) < self.MIN_QUANTUM_SEED_BYTES:
            raise ValueError(
                f"Reseed requires at least {self.MIN_QUANTUM_SEED_BYTES} quantum bytes, got {len(q_seed)}."
            )
        extra = (os.urandom(32) if self._mix_os_entropy else b"") + bytes(additional_input)
        self._hmac_drbg_update(q_seed + extra)
        self._bit_buffer = 0
        self._bit_buffer_len = 0
        self._bytes_since_reseed = 0
        self._reseed_count += 1

    @property
    def bytes_generated(self) -> int:
        return self._bytes_generated

    @property
    def reseed_count(self) -> int:
        return self._reseed_count

    def _generate_chunk(self, n: int) -> bytes:
        """NIST SP 800-90A Section 10.1.2.5 HMAC_DRBG_Generate (single chunk <= 64 KiB)."""
        if (
            self._reseed_interval_bytes is not None
            and self._bytes_since_reseed >= self._reseed_interval_bytes
        ):
            if self._reseed_fn is None:
                raise QuantumPoolExhaustedError(
                    f"Reached reseed interval ({self._reseed_interval_bytes} bytes) with no reseed_fn."
                )
            self.reseed_from_quantum(self._reseed_fn())

        out = bytearray()
        while len(out) < n:
            self._V = self._hmac(self._K, self._V)
            out.extend(self._V)
        # Forward secrecy / backtracking resistance: immediately ratchet (K, V).
        self._hmac_drbg_update(None)
        self._bytes_generated += n
        self._bytes_since_reseed += n
        return bytes(out[:n])

    def randbytes(self, n: int) -> bytes:
        """Return n cryptographically strong quantum-seeded random bytes."""
        if n < 0:
            raise ValueError("number of bytes must be non-negative")
        if n == 0:
            return b""
        out = bytearray()
        remaining = n
        while remaining > 0:
            chunk = min(remaining, self.MAX_BYTES_PER_REQUEST)
            out.extend(self._generate_chunk(chunk))
            remaining -= chunk
        return bytes(out)

    def getrandbits(self, k: int) -> int:
        """Return a non-negative Python int with k quantum-seeded random bits."""
        if k < 0:
            raise ValueError("number of bits must be non-negative")
        if k == 0:
            return 0
        if self._bit_buffer_len < k:
            needed_bits = k - self._bit_buffer_len
            needed_bytes = (needed_bits + 7) // 8
            chunk = self.randbytes(needed_bytes)
            self._bit_buffer = (self._bit_buffer << (needed_bytes * 8)) | int.from_bytes(
                chunk, "big"
            )
            self._bit_buffer_len += needed_bytes * 8
        shift = self._bit_buffer_len - k
        result = self._bit_buffer >> shift
        self._bit_buffer &= (1 << shift) - 1
        self._bit_buffer_len = shift
        return result

    def random(self) -> float:
        """Return the next uniform float in [0.0, 1.0) with full 53-bit precision."""
        return self.getrandbits(BPF) * RECIP_BPF

    # --- Practical real-world helpers ---
    def token_bytes(self, nbytes: int = 32) -> bytes:
        return self.randbytes(nbytes)

    def token_hex(self, nbytes: int = 32) -> str:
        return self.randbytes(nbytes).hex()

    def token_urlsafe(self, nbytes: int = 32) -> str:
        return base64.urlsafe_b64encode(self.randbytes(nbytes)).rstrip(b"=").decode("ascii")

    def uuid4(self) -> str:
        """Generate an RFC 4122 version-4 UUID from quantum-seeded entropy."""
        b = bytearray(self.randbytes(16))
        b[6] = (b[6] & 0x0F) | 0x40  # version 4
        b[8] = (b[8] & 0x3F) | 0x80  # RFC 4122 variant
        return str(uuid.UUID(bytes=bytes(b)))

    def password(self, length: int = 24, alphabet: str = DEFAULT_PASSWORD_ALPHABET) -> str:
        """Generate an unbiased password using rejection-sampled `choice()`."""
        if length <= 0:
            raise ValueError("length must be positive")
        if len(alphabet) < 2:
            raise ValueError("alphabet must contain at least 2 characters")
        return "".join(self.choice(alphabet) for _ in range(length))

    def seed(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError(
            "QuantumCSPRNG cannot be deterministically seeded; use reseed_from_quantum()."
        )

    def getstate(self) -> Any:
        raise NotImplementedError("QuantumCSPRNG does not expose replayable internal state.")

    def setstate(self, state: Any) -> None:
        raise NotImplementedError("QuantumCSPRNG does not accept external state injection.")

    @classmethod
    def from_quantum_random(
        cls,
        qrng: QuantumRandom,
        *,
        seed_bytes: int = 32,
        mix_os_entropy: bool = True,
        reseed_interval_bytes: int | None = None,
    ) -> "QuantumCSPRNG":
        """Consume `seed_bytes` from an in-memory QuantumRandom pool to seed a QuantumCSPRNG."""
        q_seed = qrng.randbytes(seed_bytes)
        reseed_fn = (
            (lambda: qrng.randbytes(seed_bytes)) if reseed_interval_bytes is not None else None
        )
        return cls(
            q_seed,
            mix_os_entropy=mix_os_entropy,
            receipt=qrng.certificate,
            reseed_interval_bytes=reseed_interval_bytes,
            reseed_fn=reseed_fn,
        )

    @classmethod
    def from_pool_file(
        cls,
        pool_path: str | Path,
        *,
        seed_bytes: int = 32,
        consume: bool = True,
        mix_os_entropy: bool = True,
        reseed_interval_bytes: int | None = None,
    ) -> "QuantumCSPRNG":
        """Load (and by default atomically consume) a fresh quantum seed from a `.qpool.json` file."""
        path = Path(pool_path)
        if consume:
            q_seed, payload = consume_pool_bytes_atomic(path, seed_bytes)
            reseed_fn = (
                (lambda: consume_pool_bytes_atomic(path, seed_bytes)[0])
                if reseed_interval_bytes is not None
                else None
            )
        else:
            payload = json.loads(path.read_text(encoding="utf-8"))
            raw = base64.b64decode(payload["entropy_b64"])
            if len(raw) < seed_bytes:
                raise QuantumPoolExhaustedError(
                    f"Pool {path} only has {len(raw)} bytes, need {seed_bytes}."
                )
            q_seed = raw[:seed_bytes]
            reseed_fn = None

        return cls(
            q_seed,
            mix_os_entropy=mix_os_entropy,
            receipt=payload.get("certificate", {}),
            reseed_interval_bytes=reseed_interval_bytes,
            reseed_fn=reseed_fn,
        )
