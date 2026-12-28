"""Command-line interface (`qrng`) for harvesting, verifying, and using certified quantum randomness."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .csprng import (
    DEFAULT_PASSWORD_ALPHABET,
    QuantumAuditReceipt,
    QuantumCSPRNG,
    consume_pool_bytes_atomic,
    save_verified_pool,
)
from .fwht_audit import audit_shots_fwht
from .quantum_random import QuantumRandom
from .quantum_source import (
    build_crosstalk_noise_model,
    build_y_basis_qrng_circuit,
    sample_aer,
    sample_ibm_hardware,
)
from .toeplitz_fft import ToeplitzFFTExtractor

DEFAULT_POOL_DIR = Path.home() / ".qrng_fwht"
DEFAULT_POOL_PATH = DEFAULT_POOL_DIR / "default.qpool.json"


def _lag1_max_abs_corr(shots: np.ndarray) -> float:
    signed = 1.0 - 2.0 * shots.astype(np.float64)
    vals = []
    for q in range(signed.shape[1]):
        x, y = signed[:-1, q], signed[1:, q]
        xm, ym = x - x.mean(), y - y.mean()
        denom = float(np.sqrt(np.dot(xm, xm) * np.dot(ym, ym)))
        vals.append(abs(float(np.dot(xm, ym) / denom)) if denom > 1e-12 else 0.0)
    return float(max(vals)) if vals else 0.0


def cmd_harvest(args: argparse.Namespace) -> int:
    """Harvest quantum shots, run disjoint FWHT + connected cumulant audit, extract & seal receipt."""
    qc = build_y_basis_qrng_circuit(num_qubits=args.qubits)

    if args.sim:
        noise = build_crosstalk_noise_model(
            args.qubits,
            readout_p0_given_1=0.025,
            readout_p1_given_0=0.015,
        )
        batch = sample_aer(qc, num_shots=args.shots, noise_model=noise, seed_simulator=None)
        ibm_job_id = None
        physical_qubits = None
    else:
        batch = sample_ibm_hardware(
            qc,
            num_shots=args.shots,
            backend_name=args.backend,
            optimization_level=1,
        )
        ibm_job_id = batch.metadata.get("job_id")
        physical_qubits = batch.metadata.get("physical_qubits")

    audit_batch, extract_batch = batch.split(audit_fraction=args.audit_fraction)
    audit_report = audit_shots_fwht(
        audit_batch.shots,
        alpha=1e-4,
        confidence_delta=1e-6,
    )
    lag1 = _lag1_max_abs_corr(audit_batch.shots)

    raw_bits = extract_batch.shots.reshape(-1)
    entropy_rate_per_bit = audit_report.certified_entropy_per_shot / float(batch.num_qubits)
    extractor = ToeplitzFFTExtractor(security_epsilon=args.epsilon)
    extraction = extractor.extract(raw_bits, certified_entropy_rate_per_bit=entropy_rate_per_bit)
    pool_bytes = extraction.to_bytes()

    receipt = QuantumAuditReceipt.create(
        backend_name=batch.backend_name,
        circuit_type=batch.circuit_type,
        num_qubits=batch.num_qubits,
        num_audit_shots=audit_batch.num_shots,
        num_extract_shots=extract_batch.num_shots,
        audit_report=audit_report,
        extraction=extraction,
        audit_shots=audit_batch.shots,
        ibm_job_id=ibm_job_id,
        physical_qubits=physical_qubits,
        lag1_max_abs_r=lag1,
    )

    pool_path, receipt_path = save_verified_pool(
        pool_bytes,
        receipt,
        pool_path=args.out,
        receipt_path=args.receipt,
    )

    ver = receipt.verify(initial_pool_bytes=pool_bytes)
    print(audit_report.format_summary())
    print(f"  Temporal lag-1 max|r|: {lag1:.4f}")
    print(
        f"  Extracted certified  : {extraction.extracted_bits_produced:,} bits "
        f"({len(pool_bytes):,} bytes, eps <= {extraction.security_epsilon:.2e})"
    )
    print(ver.format_summary())
    print(f"  Saved pool           : {pool_path}")
    print(f"  Saved receipt        : {receipt_path}")
    return 0 if ver.ok else 1


def _resolve_pool_and_receipt(target: Path) -> tuple[Path | None, Path]:
    if target.name.endswith(".qreceipt.json"):
        pool_guess = target.with_name(target.name[: -len(".qreceipt.json")] + ".qpool.json")
        return (pool_guess if pool_guess.exists() else None), target
    payload = json.loads(target.read_text(encoding="utf-8"))
    rec_path_str = payload.get("receipt_path")
    if rec_path_str and Path(rec_path_str).exists():
        return target, Path(rec_path_str)
    stem = target.name
    if stem.endswith(".qpool.json"):
        rec_guess = target.with_name(stem[: -len(".qpool.json")] + ".qreceipt.json")
    else:
        rec_guess = target.with_suffix(".qreceipt.json")
    return target, rec_guess


def cmd_verify(args: argparse.Namespace) -> int:
    """Cryptographically verify a quantum audit receipt and its pool commitment."""
    target = Path(args.target)
    if not target.exists():
        print(f"Error: file not found: {target}", file=sys.stderr)
        return 2

    pool_path, receipt_path = _resolve_pool_and_receipt(target)
    pool_payload = None
    if pool_path is not None and pool_path.exists():
        pool_payload = json.loads(pool_path.read_text(encoding="utf-8"))

    if receipt_path.exists():
        receipt = QuantumAuditReceipt.load(receipt_path)
    elif pool_payload and "certificate" in pool_payload and "receipt_sha256" in pool_payload["certificate"]:
        receipt = QuantumAuditReceipt(pool_payload["certificate"])
    else:
        print(f"Error: no verifiable v1 receipt found for {target}", file=sys.stderr)
        return 2

    res = receipt.verify(pool_file_payload=pool_payload)
    src = receipt.payload.get("source", {})
    ext = receipt.payload.get("extraction", {})
    print(res.format_summary())
    print(f"  Backend              : {src.get('backend_name')} (job_id={src.get('ibm_job_id')})")
    print(f"  Created UTC          : {receipt.payload.get('created_utc')}")
    print(f"  Certified output     : {ext.get('output_bits'):,} bits ({ext.get('output_bytes'):,} bytes, eps <= {ext.get('epsilon_bound'):.2e})")
    if pool_payload is not None:
        print(f"  Pool status on disk  : {pool_payload.get('remaining_bytes', 0):,} / {pool_payload.get('initial_bytes', '?')} bytes remaining")
    return 0 if res.ok else 1


def cmd_status(args: argparse.Namespace) -> int:
    """Display status and health summary of a local quantum entropy pool."""
    pool_path = Path(args.pool)
    if not pool_path.exists():
        print(f"No pool found at {pool_path}. Run `qrng harvest --sim` or `qrng harvest --backend ibm_kingston`.")
        return 1
    payload = json.loads(pool_path.read_text(encoding="utf-8"))
    cert = payload.get("certificate", {})
    src = cert.get("source", {})
    aud = cert.get("audit", {})
    k2 = aud.get("connected_cumulants", {}).get("2", {})
    k3 = aud.get("connected_cumulants", {}).get("3", {})

    print(f"Quantum Pool Status: {pool_path}")
    print(f"  Backend / Job ID     : {src.get('backend_name', cert.get('backend', 'unknown'))} / {src.get('ibm_job_id', cert.get('job_id', 'local'))}")
    print(f"  Remaining bytes      : {payload.get('remaining_bytes', 0):,} bytes ({payload.get('bytes_consumed', 0):,} consumed)")
    if aud:
        print(f"  Certified H_inf      : {aud.get('certified_entropy_per_shot', 0):.3f} bits/shot (H2={aud.get('h2_per_shot_unbiased', 0):.3f})")
        print(f"  Connected kappa_2/3  : k2 sig={k2.get('num_significant', 0)} (max={k2.get('max_abs_cumulant', 0):.4f}) | k3 sig={k3.get('num_significant', 0)} (max={k3.get('max_abs_cumulant', 0):.4f})")
    if "receipt_sha256" in cert:
        ver = QuantumAuditReceipt(cert).verify(pool_file_payload=payload)
        print(f"  Receipt verification : {'PASS' if ver.ok else 'FAIL'} ({ver.receipt_sha256[:16]}...)")
    return 0


def _open_rng_from_pool(pool_path: Path, *, strict: bool, strict_bytes_needed: int, mix_os: bool):
    if strict:
        raw, _ = consume_pool_bytes_atomic(pool_path, strict_bytes_needed)
        return QuantumRandom(
            raw,
            refill_fn=lambda: consume_pool_bytes_atomic(pool_path, 32)[0],
        )
    return QuantumCSPRNG.from_pool_file(
        pool_path,
        seed_bytes=32,
        consume=True,
        mix_os_entropy=mix_os,
    )


def cmd_gen(args: argparse.Namespace) -> int:
    """Generate real-world cryptographic or statistical outputs from the quantum pool."""
    pool_path = Path(args.pool)
    if not pool_path.exists():
        print(f"Error: pool not found at {pool_path}. Run `qrng harvest` first.", file=sys.stderr)
        return 2

    kind = args.kind
    count = args.count
    strict = args.strict
    mix_os = not args.no_os_mix

    if kind == "hex":
        nbytes = args.bytes
        rng = _open_rng_from_pool(pool_path, strict=strict, strict_bytes_needed=nbytes * count, mix_os=mix_os)
        for _ in range(count):
            print(rng.randbytes(nbytes).hex())
    elif kind == "urlsafe":
        nbytes = args.bytes
        rng = _open_rng_from_pool(pool_path, strict=strict, strict_bytes_needed=nbytes * count, mix_os=mix_os)
        import base64
        for _ in range(count):
            print(base64.urlsafe_b64encode(rng.randbytes(nbytes)).rstrip(b"=").decode("ascii"))
    elif kind == "uuid":
        rng = _open_rng_from_pool(pool_path, strict=strict, strict_bytes_needed=16 * count, mix_os=mix_os)
        import uuid
        for _ in range(count):
            b = bytearray(rng.randbytes(16))
            b[6] = (b[6] & 0x0F) | 0x40
            b[8] = (b[8] & 0x3F) | 0x80
            print(str(uuid.UUID(bytes=bytes(b))))
    elif kind == "password":
        # Over-allocate headroom in strict mode for rejection sampling.
        est_bytes = max(32, args.length * 2 * count)
        rng = _open_rng_from_pool(pool_path, strict=strict, strict_bytes_needed=est_bytes, mix_os=mix_os)
        for _ in range(count):
            print("".join(rng.choice(DEFAULT_PASSWORD_ALPHABET) for _ in range(args.length)))
    elif kind == "int":
        span_bits = max(1, (args.max - args.min).bit_length())
        est_bytes = max(16, ((span_bits + 7) // 8 + 4) * count)
        rng = _open_rng_from_pool(pool_path, strict=strict, strict_bytes_needed=est_bytes, mix_os=mix_os)
        for _ in range(count):
            print(rng.randint(args.min, args.max))
    elif kind == "float":
        rng = _open_rng_from_pool(pool_path, strict=strict, strict_bytes_needed=8 * count, mix_os=mix_os)
        for _ in range(count):
            print(f"{rng.random():.16f}")
    elif kind == "shuffle":
        items = [x.strip() for x in args.items.split(",") if x.strip()]
        est_bytes = max(16, 4 * len(items))
        rng = _open_rng_from_pool(pool_path, strict=strict, strict_bytes_needed=est_bytes, mix_os=mix_os)
        rng.shuffle(items)
        print(", ".join(items))
    else:
        print(f"Unknown generator kind: {kind}", file=sys.stderr)
        return 2
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="qrng",
        description="Certified Quantum True RNG & Hybrid CSPRNG (FWHT Crosstalk Audit + FFT Toeplitz + Audit Receipts).",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # harvest
    h = sub.add_parser("harvest", help="Harvest quantum shots, audit crosstalk, extract pool & seal receipt.")
    h.add_argument("--sim", action="store_true", help="Use local Qiskit Aer simulator instead of IBM hardware.")
    h.add_argument("--backend", type=str, default="ibm_kingston", help="IBM Quantum backend name.")
    h.add_argument("--qubits", type=int, default=8, help="Number of qubits (default: 8).")
    h.add_argument("--shots", type=int, default=16384, help="Total shots (split disjointly into audit & extract).")
    h.add_argument("--audit-fraction", type=float, default=0.5, help="Fraction of shots used strictly for audit.")
    h.add_argument("--epsilon", type=float, default=2.0 ** -64, help="Leftover Hash security target.")
    h.add_argument("--out", type=Path, default=DEFAULT_POOL_PATH, help="Output .qpool.json path.")
    h.add_argument("--receipt", type=Path, default=None, help="Optional explicit .qreceipt.json path.")
    h.set_defaults(func=cmd_harvest)

    # verify
    v = sub.add_parser("verify", help="Verify SHA-256 integrity and cryptographic bounds of a receipt/pool.")
    v.add_argument("target", type=Path, nargs="?", default=DEFAULT_POOL_PATH, help="Path to .qpool.json or .qreceipt.json.")
    v.set_defaults(func=cmd_verify)

    # status
    s = sub.add_parser("status", help="Inspect remaining bytes, IBM provenance, and crosstalk health of a pool.")
    s.add_argument("--pool", type=Path, default=DEFAULT_POOL_PATH, help="Path to .qpool.json.")
    s.set_defaults(func=cmd_status)

    # gen
    g = sub.add_parser("gen", help="Generate random keys, passwords, UUIDs, ints, floats, or shuffles.")
    g.add_argument("kind", choices=["hex", "urlsafe", "password", "uuid", "int", "float", "shuffle"])
    g.add_argument("--pool", type=Path, default=DEFAULT_POOL_PATH, help="Path to .qpool.json.")
    g.add_argument("--strict", action="store_true", help="Use pure raw quantum bits only (no DRBG stretching).")
    g.add_argument("--no-os-mix", action="store_true", help="Disable defense-in-depth OS entropy mixing in hybrid mode.")
    g.add_argument("--bytes", type=int, default=32, help="Byte length for hex/urlsafe tokens.")
    g.add_argument("--length", type=int, default=24, help="Character length for passwords.")
    g.add_argument("--min", type=int, default=1, help="Minimum integer (inclusive) for `int`.")
    g.add_argument("--max", type=int, default=100, help="Maximum integer (inclusive) for `int`.")
    g.add_argument("--count", type=int, default=1, help="Number of values to generate.")
    g.add_argument("--items", type=str, default="A,B,C,D,E", help="Comma-separated items for `shuffle`.")
    g.set_defaults(func=cmd_gen)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
