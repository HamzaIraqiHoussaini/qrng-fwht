"""NIST SP 800-90C RBG3 Quantum Entropy-as-a-Service (QEaaS) HTTP Daemon & Client.

Architecture directly informed by 2025-2026 standards & hardware studies:
  - NIST SP 800-90C (Sept 2025) RBG3 construction: mixes verified quantum entropy with
    fresh OS entropy and a persistent local host secret key via RFC 5869 HKDF-SHA256 before
    seeding/reseeding an SP 800-90A HMAC-SHA256-DRBG.
  - Zero-Cloud-Recomputation Guarantee (closing Billah et al., arXiv:2612.06168 §3.2):
    because the local 256-bit host secret key (`chmod 0600`) never leaves the machine,
    retaining raw IBM Quantum job logs is insufficient to recompute served entropy.
  - Fail-Closed Invariant: when the `.qpool.json` disk pool cannot fund a required reseed
    (or a prediction-resistance request), the daemon refuses with HTTP 503 + `Retry-After: 60`
    and emits zero bytes — never silently degrading to a classical PRNG.
  - Hash-Chained, Ed25519-Signed Reseed Ledger (NIST Twine / CURBy-inspired):
    every reseed epoch appends a SHA-256 hash-linked entry signed by a local Ed25519
    attestation key, verifiable offline via `verify_ledger_chain()`.
"""

from __future__ import annotations

import base64
import datetime as _dt
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from .csprng import (
    QuantumAuditReceipt,
    QuantumCSPRNG,
    _canonical_json_bytes,
    _sha256_hex,
    consume_pool_bytes_atomic,
)
from .quantum_random import QuantumPoolExhaustedError


def hkdf_sha256(ikm: bytes, *, salt: bytes, info: bytes, length: int = 32) -> bytes:
    """RFC 5869 HKDF-SHA256 extract-and-expand."""
    if length <= 0 or length > 255 * 32:
        raise ValueError("HKDF output length out of valid range")
    prk = hmac.new(salt, ikm, hashlib.sha256).digest()
    okm = bytearray()
    t = b""
    counter = 1
    while len(okm) < length:
        t = hmac.new(prk, t + info + bytes([counter]), hashlib.sha256).digest()
        okm.extend(t)
        counter += 1
    return bytes(okm[:length])


def _load_or_create_secret_key(path: Path) -> bytes:
    """Load or atomically create a 256-bit local host secret key (chmod 0600)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raw = bytes.fromhex(path.read_text(encoding="utf-8").strip())
        if len(raw) >= 32:
            return raw
    key = os.urandom(32)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(key.hex() + "\n")
    except Exception:
        if path.exists():
            path.unlink()
        raise
    return key


def _load_or_create_ed25519_key(path: Path) -> Ed25519PrivateKey:
    """Load or create a persistent Ed25519 attestation signing key (chmod 0600)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        pem = path.read_bytes()
        loaded = serialization.load_pem_private_key(pem, password=None)
        if isinstance(loaded, Ed25519PrivateKey):
            return loaded
    priv = Ed25519PrivateKey.generate()
    pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(pem)
    except Exception:
        if path.exists():
            path.unlink()
        raise
    return priv


def verify_ledger_chain(
    entries: list[dict[str, Any]],
    public_key_b64: str,
) -> tuple[bool, list[str]]:
    """Independently verify SHA-256 hash links and Ed25519 signatures of a QEaaS reseed ledger."""
    errors: list[str] = []
    try:
        pub = Ed25519PublicKey.from_public_bytes(base64.b64decode(public_key_b64))
    except Exception as exc:
        return False, [f"Invalid Ed25519 public key: {exc}"]

    expected_prev = "0" * 64
    for idx, entry in enumerate(entries):
        if entry.get("prev_hash") != expected_prev:
            errors.append(
                f"Entry {idx} prev_hash mismatch: expected {expected_prev[:16]}..., got {str(entry.get('prev_hash'))[:16]}..."
            )
        body = {k: v for k, v in entry.items() if k not in ("entry_hash", "ed25519_signature_b64")}
        recomputed = _sha256_hex(_canonical_json_bytes(body))
        if not hmac.compare_digest(str(entry.get("entry_hash", "")), recomputed):
            errors.append(f"Entry {idx} entry_hash mismatch.")
        try:
            sig = base64.b64decode(str(entry.get("ed25519_signature_b64", "")))
            pub.verify(sig, recomputed.encode("ascii"))
        except Exception as exc:
            errors.append(f"Entry {idx} Ed25519 signature invalid: {exc}")
        expected_prev = str(entry.get("entry_hash", ""))

    return len(errors) == 0, errors


@dataclass
class QEaaSResponse:
    """Structured quantum-seeded output with full cryptographic provenance metadata."""

    data: bytes
    rbg_mode: str  # "RBG3-Reseeded" or "RBG3-PredictionResistance"
    reseed_epoch: int
    backend_name: str
    ibm_job_id: str | None
    receipt_sha256: str
    pool_remaining_bytes: int
    ledger_head_hash: str


class QEaaSEngine:
    """Thread-safe, fail-closed NIST SP 800-90C RBG3 Quantum Entropy Engine."""

    def __init__(
        self,
        pool_path: str | Path,
        *,
        state_dir: str | Path | None = None,
        seed_bytes: int = 32,
        reseed_interval_bytes: int = 65536,
        reseed_interval_requests: int = 10000,
        reseed_interval_seconds: float = 3600.0,
        mix_os_entropy: bool = True,
    ) -> None:
        self.pool_path = Path(pool_path)
        if not self.pool_path.exists():
            raise FileNotFoundError(
                f"Quantum pool file not found: {self.pool_path}. Run `qrng harvest` first."
            )

        self.state_dir = Path(state_dir) if state_dir is not None else self.pool_path.parent
        self.seed_bytes = max(32, int(seed_bytes))
        self.reseed_interval_bytes = int(reseed_interval_bytes)
        self.reseed_interval_requests = int(reseed_interval_requests)
        self.reseed_interval_seconds = float(reseed_interval_seconds)
        self.mix_os_entropy = bool(mix_os_entropy)

        self._lock = threading.RLock()
        self._host_secret = _load_or_create_secret_key(self.state_dir / "host_secret.key")
        self._signing_key = _load_or_create_ed25519_key(self.state_dir / "attestation_ed25519.pem")
        self._public_key_bytes = self._signing_key.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        self.public_key_b64 = base64.b64encode(self._public_key_bytes).decode("ascii")
        self.public_key_fingerprint = _sha256_hex(self._public_key_bytes)[:16]

        self._ledger_path = self.state_dir / "reseed_ledger.jsonl"
        self._ledger: list[dict[str, Any]] = []
        self._load_existing_ledger()

        self._drbg: QuantumCSPRNG | None = None
        self._reseed_epoch = len(self._ledger)
        self._requests_since_reseed = 0
        self._bytes_since_reseed = 0
        self._last_reseed_monotonic = 0.0
        self._total_requests = 0
        self._total_bytes_served = 0
        self._pool_payload: dict[str, Any] = {}

        # Perform initial RBG3 instantiation from quantum pool (fails closed if empty).
        self._reseed_locked(reason="init")

    def _load_existing_ledger(self) -> None:
        if not self._ledger_path.exists():
            return
        lines = [
            ln.strip()
            for ln in self._ledger_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        self._ledger = [json.loads(ln) for ln in lines]

    def _append_ledger_locked(
        self,
        *,
        reason: str,
        quantum_seed_commitment: str,
        pool_payload: dict[str, Any],
    ) -> dict[str, Any]:
        prev_hash = self._ledger[-1]["entry_hash"] if self._ledger else ("0" * 64)
        cert = pool_payload.get("certificate", {})
        src = cert.get("source", {})
        entry_body: dict[str, Any] = {
            "epoch": self._reseed_epoch,
            "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "reason": reason,
            "prev_hash": prev_hash,
            "backend_name": src.get("backend_name", "unknown"),
            "ibm_job_id": src.get("ibm_job_id"),
            "receipt_sha256": pool_payload.get("receipt_sha256", cert.get("receipt_sha256", "")),
            "seed_bytes_consumed": self.seed_bytes,
            "pool_remaining_bytes": int(pool_payload.get("remaining_bytes", 0)),
            # Salted commitment to the quantum slice so raw bits are never leaked.
            "quantum_seed_commitment": quantum_seed_commitment,
            "hkdf_host_conditioned": True,
            "os_entropy_mixed": self.mix_os_entropy,
        }
        entry_hash = _sha256_hex(_canonical_json_bytes(entry_body))
        sig = self._signing_key.sign(entry_hash.encode("ascii"))
        entry = dict(entry_body)
        entry["entry_hash"] = entry_hash
        entry["ed25519_signature_b64"] = base64.b64encode(sig).decode("ascii")

        self._ledger.append(entry)
        self._ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self._ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, separators=(",", ":")) + "\n")
        return entry

    def _condition_quantum_seed(self, raw_quantum_seed: bytes, *, epoch: int) -> bytes:
        """Condition quantum seed + OS entropy with never-exported local host secret via HKDF-SHA256."""
        os_mix = os.urandom(32) if self.mix_os_entropy else b""
        info = f"qrng-fwht-sp800-90c-rbg3-v1|epoch={epoch}".encode("ascii")
        return hkdf_sha256(
            raw_quantum_seed + os_mix,
            salt=self._host_secret,
            info=info,
            length=self.seed_bytes,
        )

    def _reseed_locked(self, *, reason: str) -> None:
        raw_q, payload = consume_pool_bytes_atomic(self.pool_path, self.seed_bytes)
        self._reseed_epoch += 1
        conditioned = self._condition_quantum_seed(raw_q, epoch=self._reseed_epoch)
        # Commitment uses host secret so neither IBM nor outsiders can correlate or brute-force raw_q.
        commitment = hmac.new(self._host_secret, raw_q, hashlib.sha256).hexdigest()

        if self._drbg is None:
            self._drbg = QuantumCSPRNG(
                conditioned,
                mix_os_entropy=False,  # OS entropy already mixed inside HKDF
                personalization=b"qrng-fwht-qeaas-rbg3-v1",
                receipt=payload.get("certificate", {}),
            )
        else:
            self._drbg.reseed_from_quantum(conditioned, additional_input=reason.encode("ascii"))

        self._pool_payload = payload
        self._requests_since_reseed = 0
        self._bytes_since_reseed = 0
        self._last_reseed_monotonic = time.monotonic()
        self._append_ledger_locked(
            reason=reason,
            quantum_seed_commitment=commitment,
            pool_payload=payload,
        )

    def _needs_reseed_locked(self, requested_bytes: int) -> bool:
        if self._drbg is None:
            return True
        if self._requests_since_reseed >= self.reseed_interval_requests:
            return True
        if self._bytes_since_reseed + requested_bytes > self.reseed_interval_bytes:
            return True
        if (time.monotonic() - self._last_reseed_monotonic) >= self.reseed_interval_seconds:
            return True
        return False

    def _current_provenance_locked(self) -> tuple[str, str | None, str, int, str]:
        cert = self._pool_payload.get("certificate", {})
        src = cert.get("source", {})
        backend = str(src.get("backend_name", "unknown"))
        job_id = src.get("ibm_job_id")
        rec_hash = str(self._pool_payload.get("receipt_sha256", cert.get("receipt_sha256", "")))
        rem = int(self._pool_payload.get("remaining_bytes", 0))
        head = self._ledger[-1]["entry_hash"] if self._ledger else ("0" * 64)
        return backend, job_id, rec_hash, rem, head

    def generate_bytes(
        self,
        num_bytes: int,
        *,
        prediction_resistance: bool = False,
    ) -> QEaaSResponse:
        """Serve cryptographically conditioned quantum-seeded bytes, failing closed on empty pool."""
        if num_bytes <= 0 or num_bytes > 65536:
            raise ValueError("num_bytes must be between 1 and 65536")

        with self._lock:
            if prediction_resistance:
                self._reseed_locked(reason="prediction_resistance")
                mode = "RBG3-PredictionResistance"
            elif self._needs_reseed_locked(num_bytes):
                self._reseed_locked(reason="interval_reseed")
                mode = "RBG3-Reseeded"
            else:
                mode = "RBG3-Active"

            assert self._drbg is not None
            out = self._drbg.randbytes(num_bytes)
            self._requests_since_reseed += 1
            self._bytes_since_reseed += num_bytes
            self._total_requests += 1
            self._total_bytes_served += num_bytes

            backend, job_id, rec_hash, rem, head = self._current_provenance_locked()
            return QEaaSResponse(
                data=out,
                rbg_mode=mode,
                reseed_epoch=self._reseed_epoch,
                backend_name=backend,
                ibm_job_id=job_id,
                receipt_sha256=rec_hash,
                pool_remaining_bytes=rem,
                ledger_head_hash=head,
            )

    def generate_uuids(self, count: int = 1, *, prediction_resistance: bool = False) -> tuple[list[str], QEaaSResponse]:
        if count < 1 or count > 256:
            raise ValueError("count must be between 1 and 256")
        resp = self.generate_bytes(16 * count, prediction_resistance=prediction_resistance)
        import uuid as _uuid

        uuids = []
        for i in range(count):
            b = bytearray(resp.data[16 * i : 16 * (i + 1)])
            b[6] = (b[6] & 0x0F) | 0x40
            b[8] = (b[8] & 0x3F) | 0x80
            uuids.append(str(_uuid.UUID(bytes=bytes(b))))
        return uuids, resp

    def generate_ints(
        self,
        minimum: int,
        maximum: int,
        count: int = 1,
        *,
        prediction_resistance: bool = False,
    ) -> tuple[list[int], QEaaSResponse]:
        if maximum < minimum:
            raise ValueError("max must be >= min")
        if count < 1 or count > 1024:
            raise ValueError("count must be between 1 and 1024")
        span = maximum - minimum + 1
        with self._lock:
            if prediction_resistance:
                self._reseed_locked(reason="prediction_resistance")
                mode = "RBG3-PredictionResistance"
            elif self._needs_reseed_locked(count * 8):
                self._reseed_locked(reason="interval_reseed")
                mode = "RBG3-Reseeded"
            else:
                mode = "RBG3-Active"
            assert self._drbg is not None
            before = self._drbg.bytes_generated
            vals = [minimum + self._drbg._randbelow(span) for _ in range(count)]
            delta = self._drbg.bytes_generated - before
            self._requests_since_reseed += 1
            self._bytes_since_reseed += delta
            self._total_requests += 1
            self._total_bytes_served += delta
            backend, job_id, rec_hash, rem, head = self._current_provenance_locked()
            resp = QEaaSResponse(
                data=b"",
                rbg_mode=mode,
                reseed_epoch=self._reseed_epoch,
                backend_name=backend,
                ibm_job_id=job_id,
                receipt_sha256=rec_hash,
                pool_remaining_bytes=rem,
                ledger_head_hash=head,
            )
            return vals, resp

    def health_status(self) -> dict[str, Any]:
        with self._lock:
            # Refresh remaining bytes from disk in case pool was refilled externally.
            try:
                disk_payload = json.loads(self.pool_path.read_text(encoding="utf-8"))
                disk_remaining = int(disk_payload.get("remaining_bytes", 0))
            except Exception:
                disk_remaining = 0

            backend, job_id, rec_hash, _, head = self._current_provenance_locked()
            cert = self._pool_payload.get("certificate", {})
            ver_ok = False
            if "receipt_sha256" in cert:
                ver_ok = QuantumAuditReceipt(cert).verify(pool_file_payload=self._pool_payload).ok

            can_reseed = disk_remaining >= self.seed_bytes
            return {
                "service": "qrng-fwht-qeaas",
                "standard": "NIST SP 800-90A/B/C (RBG3 Hybrid)",
                "status": "ok" if can_reseed else "depleted",
                "fail_closed": True,
                "backend_name": backend,
                "ibm_job_id": job_id,
                "receipt_sha256": rec_hash,
                "receipt_verified": ver_ok,
                "pool_path": str(self.pool_path),
                "pool_remaining_bytes": disk_remaining,
                "reseed_bytes_required": self.seed_bytes,
                "reseed_epoch": self._reseed_epoch,
                "requests_served": self._total_requests,
                "bytes_served": self._total_bytes_served,
                "hkdf_host_conditioned": True,
                "os_entropy_mixed": self.mix_os_entropy,
                "attestation_ed25519_public_key_b64": self.public_key_b64,
                "attestation_key_fingerprint": self.public_key_fingerprint,
                "ledger_entries": len(self._ledger),
                "ledger_head_hash": head,
            }

    def get_ledger(self) -> dict[str, Any]:
        with self._lock:
            valid, errs = verify_ledger_chain(self._ledger, self.public_key_b64)
            return {
                "attestation_ed25519_public_key_b64": self.public_key_b64,
                "attestation_key_fingerprint": self.public_key_fingerprint,
                "chain_verified": valid,
                "verification_errors": errs,
                "entries": list(self._ledger),
            }

    def get_receipt(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._pool_payload.get("certificate", {}))


def create_qeaas_http_server(
    engine: QEaaSEngine,
    *,
    host: str = "127.0.0.1",
    port: int = 8742,
    api_key: str | None = None,
) -> ThreadingHTTPServer:
    """Build a threaded stdlib HTTP server exposing the fail-closed QEaaS REST API."""

    class QEaaSHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Quiet structured log or silent in tests unless overridden.
            if getattr(self.server, "verbose_logging", False):
                super().log_message(format, *args)

        def _send_json(
            self,
            status: int,
            payload: dict[str, Any],
            *,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            body = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Access-Control-Allow-Origin", "*")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send_raw(
            self,
            status: int,
            data: bytes,
            *,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _check_auth(self) -> bool:
            if not api_key:
                return True
            auth = self.headers.get("Authorization", "")
            expected = f"Bearer {api_key}"
            if not secrets.compare_digest(auth, expected):
                self._send_json(
                    HTTPStatus.UNAUTHORIZED,
                    {"error": "unauthorized", "detail": "Missing or invalid Bearer token."},
                )
                return False
            return True

        def _provenance_headers(self, resp: QEaaSResponse) -> dict[str, str]:
            hdrs = {
                "X-QRNG-Backend": resp.backend_name,
                "X-QRNG-RBG-Mode": resp.rbg_mode,
                "X-QRNG-Reseed-Epoch": str(resp.reseed_epoch),
                "X-QRNG-Receipt-SHA256": resp.receipt_sha256,
                "X-QRNG-Pool-Remaining": str(resp.pool_remaining_bytes),
                "X-QRNG-Ledger-Head": resp.ledger_head_hash,
            }
            if resp.ibm_job_id:
                hdrs["X-QRNG-IBM-Job-ID"] = str(resp.ibm_job_id)
            return hdrs

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            qs = urllib.parse.parse_qs(parsed.query)

            if path in ("/", "/v1/health"):
                st = engine.health_status()
                code = HTTPStatus.OK if st["status"] == "ok" else HTTPStatus.SERVICE_UNAVAILABLE
                extra = {"Retry-After": "60"} if code == HTTPStatus.SERVICE_UNAVAILABLE else None
                self._send_json(code, st, extra_headers=extra)
                return

            if not self._check_auth():
                return

            try:
                if path == "/v1/receipt":
                    self._send_json(HTTPStatus.OK, engine.get_receipt())
                    return

                if path == "/v1/ledger":
                    self._send_json(HTTPStatus.OK, engine.get_ledger())
                    return

                if path == "/v1/random":
                    nbytes = int(qs.get("bytes", ["32"])[0])
                    fmt = qs.get("format", ["hex"])[0].lower()
                    pr = qs.get("prediction_resistance", ["0"])[0].lower() in ("1", "true", "yes")
                    resp = engine.generate_bytes(nbytes, prediction_resistance=pr)
                    hdrs = self._provenance_headers(resp)
                    if fmt == "raw":
                        self._send_raw(HTTPStatus.OK, resp.data, extra_headers=hdrs)
                        return
                    if fmt == "base64":
                        val = base64.b64encode(resp.data).decode("ascii")
                    elif fmt == "hex":
                        val = resp.data.hex()
                    else:
                        self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {"error": "invalid_format", "detail": "format must be hex, base64, or raw"},
                        )
                        return
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "bytes": nbytes,
                            "format": fmt,
                            "value": val,
                            "rbg_mode": resp.rbg_mode,
                            "reseed_epoch": resp.reseed_epoch,
                            "backend_name": resp.backend_name,
                            "ibm_job_id": resp.ibm_job_id,
                            "receipt_sha256": resp.receipt_sha256,
                            "ledger_head_hash": resp.ledger_head_hash,
                            "pool_remaining_bytes": resp.pool_remaining_bytes,
                        },
                        extra_headers=hdrs,
                    )
                    return

                if path == "/v1/seed":
                    nbytes = int(qs.get("bytes", ["32"])[0])
                    # /v1/seed ALWAYS enforces prediction resistance (fresh SP 800-90C RBG3 reseed).
                    resp = engine.generate_bytes(nbytes, prediction_resistance=True)
                    hdrs = self._provenance_headers(resp)
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "bytes": nbytes,
                            "seed_hex": resp.data.hex(),
                            "seed_b64": base64.b64encode(resp.data).decode("ascii"),
                            "rbg_mode": resp.rbg_mode,
                            "reseed_epoch": resp.reseed_epoch,
                            "backend_name": resp.backend_name,
                            "ibm_job_id": resp.ibm_job_id,
                            "receipt_sha256": resp.receipt_sha256,
                            "ledger_head_hash": resp.ledger_head_hash,
                            "pool_remaining_bytes": resp.pool_remaining_bytes,
                        },
                        extra_headers=hdrs,
                    )
                    return

                if path == "/v1/uuid":
                    count = int(qs.get("count", ["1"])[0])
                    pr = qs.get("prediction_resistance", ["0"])[0].lower() in ("1", "true", "yes")
                    uuids, resp = engine.generate_uuids(count=count, prediction_resistance=pr)
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "count": count,
                            "uuids": uuids,
                            "rbg_mode": resp.rbg_mode,
                            "reseed_epoch": resp.reseed_epoch,
                            "receipt_sha256": resp.receipt_sha256,
                        },
                        extra_headers=self._provenance_headers(resp),
                    )
                    return

                if path == "/v1/int":
                    mn = int(qs.get("min", ["1"])[0])
                    mx = int(qs.get("max", ["100"])[0])
                    count = int(qs.get("count", ["1"])[0])
                    pr = qs.get("prediction_resistance", ["0"])[0].lower() in ("1", "true", "yes")
                    vals, resp = engine.generate_ints(mn, mx, count=count, prediction_resistance=pr)
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "min": mn,
                            "max": mx,
                            "count": count,
                            "values": vals,
                            "rbg_mode": resp.rbg_mode,
                            "reseed_epoch": resp.reseed_epoch,
                            "receipt_sha256": resp.receipt_sha256,
                        },
                        extra_headers=self._provenance_headers(resp),
                    )
                    return

                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {
                        "error": "not_found",
                        "endpoints": [
                            "/v1/health",
                            "/v1/random",
                            "/v1/seed",
                            "/v1/uuid",
                            "/v1/int",
                            "/v1/ledger",
                            "/v1/receipt",
                        ],
                    },
                )
            except QuantumPoolExhaustedError as exc:
                # FAIL-CLOSED: never substitute classical randomness when quantum pool is dry.
                self._send_json(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {
                        "error": "quantum_pool_exhausted",
                        "fail_closed": True,
                        "detail": str(exc),
                    },
                    extra_headers={"Retry-After": "60"},
                )
            except ValueError as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "bad_request", "detail": str(exc)},
                )

    server = ThreadingHTTPServer((host, port), QEaaSHandler)
    server.daemon_threads = True
    server.verbose_logging = True  # type: ignore[attr-defined]
    return server


class QEaaSClient:
    """Lightweight stdlib Python client for consuming entropy from a running `qrng serve` daemon."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8742",
        *,
        api_key: str | None = None,
        timeout: float = 10.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = float(timeout)

    def _get_json(self, path: str) -> dict[str, Any]:
        req = urllib.request.Request(f"{self.base_url}{path}", method="GET")
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if exc.code == HTTPStatus.SERVICE_UNAVAILABLE:
                raise QuantumPoolExhaustedError(f"QEaaS server fail-closed (HTTP 503): {body}") from exc
            raise RuntimeError(f"QEaaS HTTP {exc.code}: {body}") from exc

    def health(self) -> dict[str, Any]:
        return self._get_json("/v1/health")

    def ledger(self) -> dict[str, Any]:
        return self._get_json("/v1/ledger")

    def receipt(self) -> dict[str, Any]:
        return self._get_json("/v1/receipt")

    def fetch_seed(self, num_bytes: int = 32) -> tuple[bytes, dict[str, Any]]:
        """Fetch a prediction-resistant RBG3 seed from `/v1/seed`."""
        res = self._get_json(f"/v1/seed?bytes={int(num_bytes)}")
        return bytes.fromhex(res["seed_hex"]), res

    def fetch_bytes(self, num_bytes: int = 32, *, prediction_resistance: bool = False) -> tuple[bytes, dict[str, Any]]:
        pr = "1" if prediction_resistance else "0"
        res = self._get_json(f"/v1/random?bytes={int(num_bytes)}&format=hex&prediction_resistance={pr}")
        return bytes.fromhex(res["value"]), res

    def create_local_csprng(
        self,
        *,
        seed_bytes: int = 32,
        mix_os_entropy: bool = True,
        reseed_interval_bytes: int | None = 65536,
    ) -> QuantumCSPRNG:
        """Instantiate a local `QuantumCSPRNG` seeded (and auto-reseeded) from the QEaaS server."""
        seed, meta = self.fetch_seed(seed_bytes)
        reseed_fn = (lambda: self.fetch_seed(seed_bytes)[0]) if reseed_interval_bytes else None
        return QuantumCSPRNG(
            seed,
            mix_os_entropy=mix_os_entropy,
            receipt={
                "source": {
                    "backend_name": meta.get("backend_name"),
                    "ibm_job_id": meta.get("ibm_job_id"),
                },
                "receipt_sha256": meta.get("receipt_sha256"),
                "qeaas_reseed_epoch": meta.get("reseed_epoch"),
                "qeaas_ledger_head": meta.get("ledger_head_hash"),
            },
            reseed_interval_bytes=reseed_interval_bytes,
            reseed_fn=reseed_fn,
        )
