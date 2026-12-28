"""Command-line interface (`qrng`) for harvesting, verifying, serving, and using certified quantum randomness."""

from __future__ import annotations

import argparse
import base64
import json
import os
import signal
import sys
import uuid
from pathlib import Path

import numpy as np

from .crypto_lab import (
    generate_audited_rsa_keypair,
    generate_ml_kem_seed_bundle,
    run_ml_kem_cbd_bias_audit,
    run_rsa_batch_gcd_attack_demo,
)
from .csprng import (
    DEFAULT_PASSWORD_ALPHABET,
    QuantumAuditReceipt,
    QuantumCSPRNG,
    consume_pool_bytes_atomic,
    save_verified_pool,
)
from .everyday import (
    QuantumDifferentialPrivacy,
    generate_recovery_passphrase,
    generate_ssh_ed25519_keypair,
    generate_symmetric_key,
    generate_wireguard_keypair,
)
from .fwht_audit import audit_shots_fwht
from .health_tests import run_sp800_90b_health_tests
from .quantum_random import QuantumRandom
from .quantum_source import (
    build_crosstalk_noise_model,
    build_y_basis_qrng_circuit,
    sample_aer,
    sample_ibm_hardware,
)
from .server import QEaaSClient, QEaaSEngine, RefillConfig, create_qeaas_http_server
from .toeplitz_fft import ToeplitzFFTExtractor
from .wide_harvest import (
    audit_and_extract_wide_shots,
    build_multi_round_y_basis_circuit,
    estimate_ibm_qpu_budget,
)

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
    """Harvest quantum shots, run disjoint FWHT + SP 800-90B RCT/APT audit, extract & seal receipt."""
    use_wide = bool(args.wide or args.qubits > 14 or args.rounds > 1)
    if args.rounds > 1:
        qc = build_multi_round_y_basis_circuit(num_qubits=args.qubits, rounds=args.rounds)
    else:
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

    if use_wide:
        try:
            wide = audit_and_extract_wide_shots(
                batch.shots,
                num_qubits=args.qubits,
                rounds=args.rounds,
                block_size=args.block_size,
                audit_fraction=args.audit_fraction,
                security_epsilon=args.epsilon,
            )
        except RuntimeError as exc:
            print(f"ERROR: Fail-closed abort — {exc}", file=sys.stderr)
            return 3
        # Representative worst-block FWHT report for receipt summary; full per-block metadata attached
        worst_idx = int(np.argmin([r.certified_entropy_per_shot / len(b) for r, b in zip(wide.block_reports, wide.blocks)]))
        audit_report = wide.block_reports[worst_idx]
        health_report = wide.health_report
        extraction = wide.extraction
        pool_bytes = extraction.to_bytes()
        unrolled = batch.shots.reshape(-1, args.qubits)
        n_audit = max(1024, int(round(unrolled.shape[0] * args.audit_fraction)))
        if n_audit >= unrolled.shape[0]:
            n_audit = unrolled.shape[0] // 2
        audit_shots = unrolled[:n_audit]
        lag1 = _lag1_max_abs_corr(audit_shots)
        num_audit_shots = int(audit_shots.shape[0])
        num_extract_shots = int(unrolled.shape[0] - n_audit)
        extra_meta: dict[str, object] = wide.to_metadata_dict()
    else:
        audit_batch, extract_batch = batch.split(audit_fraction=args.audit_fraction)
        audit_report = audit_shots_fwht(
            audit_batch.shots,
            alpha=1e-4,
            confidence_delta=1e-6,
        )
        lag1 = _lag1_max_abs_corr(audit_batch.shots)

        entropy_rate_per_bit = audit_report.certified_entropy_per_shot / float(batch.num_qubits)
        health_report = run_sp800_90b_health_tests(
            extract_batch.shots,
            assumed_h_per_bit=max(0.1, min(1.0, entropy_rate_per_bit)),
            alpha=2.0 ** -20,
            apt_window_size=512,
            max_failed_channel_fraction=0.10,
        )

        if not health_report.passed and not getattr(args, "allow_degraded", False):
            print(audit_report.format_summary(), file=sys.stderr)
            print(health_report.format_summary(), file=sys.stderr)
            print(
                "ERROR: Fail-closed abort — NIST SP 800-90B RCT/APT health gate rejected this quantum batch.",
                file=sys.stderr,
            )
            return 3

        healthy_cols = health_report.passed_channels if health_report.passed_channels else list(range(batch.num_qubits))
        raw_bits = extract_batch.shots[:, healthy_cols].reshape(-1)
        extractor = ToeplitzFFTExtractor(security_epsilon=args.epsilon)
        extraction = extractor.extract(raw_bits, certified_entropy_rate_per_bit=entropy_rate_per_bit)
        pool_bytes = extraction.to_bytes()
        audit_shots = audit_batch.shots
        num_audit_shots = audit_batch.num_shots
        num_extract_shots = extract_batch.num_shots
        extra_meta = {"sp800_90b_health_tests": health_report.to_dict()}

    receipt = QuantumAuditReceipt.create(
        backend_name=batch.backend_name,
        circuit_type=batch.circuit_type,
        num_qubits=args.qubits,
        num_audit_shots=num_audit_shots,
        num_extract_shots=num_extract_shots,
        audit_report=audit_report,
        extraction=extraction,
        audit_shots=audit_shots,
        ibm_job_id=ibm_job_id,
        physical_qubits=physical_qubits,
        lag1_max_abs_r=lag1,
        extra_metadata=extra_meta,
    )

    pool_path, receipt_path = save_verified_pool(
        pool_bytes,
        receipt,
        pool_path=args.out,
        receipt_path=args.receipt,
    )

    ver = receipt.verify(initial_pool_bytes=pool_bytes)
    if use_wide:
        print(
            f"Wide-Chip Partitioned FWHT ({args.qubits} qubits x {args.rounds} rounds -> "
            f"{len(extra_meta['block_sizes'])} blocks, cross-block max|r|={extra_meta['cross_block_max_abs_corr']:.4f}, "
            f"certified rate={extra_meta['certified_entropy_rate_per_bit']:.4f} bits/bit)"
        )
    print(audit_report.format_summary())
    print(health_report.format_summary())
    print(f"  Temporal lag-1 max|r|: {lag1:.4f}")
    print(
        f"  Extracted certified  : {extraction.extracted_bits_produced:,} bits "
        f"({len(pool_bytes):,} bytes, eps <= {extraction.security_epsilon:.2e})"
    )
    print(ver.format_summary())
    print(f"  Saved pool           : {pool_path}")
    print(f"  Saved receipt        : {receipt_path}")
    return 0 if ver.ok else 1


def cmd_setup(args: argparse.Namespace) -> int:
    """Link an IBM Quantum Platform account cleanly in one command (or check saved status)."""
    import getpass
    from qiskit_ibm_runtime import QiskitRuntimeService

    if args.status:
        saved = QiskitRuntimeService.saved_accounts()
        if not saved:
            print("No IBM Quantum account saved yet. Run `qrng setup` to link your account.")
            return 1
        print(f"Saved IBM Quantum accounts: {list(saved.keys())}")
        try:
            service = QiskitRuntimeService()
            backends = service.backends(simulator=False, operational=True)
            print("Operational IBM QPUs available to your account:")
            for b in sorted(backends, key=lambda x: x.num_qubits, reverse=True):
                try:
                    qlen = b.status().pending_jobs
                except Exception:
                    qlen = "?"
                print(f"  - {b.name:18s} ({b.num_qubits:3d} qubits, queue={qlen})")
        except Exception as exc:
            print(f"Account saved, but live backend check returned: {exc}")
        return 0

    token = args.token
    instance = args.instance
    if not token:
        print("Link your IBM Quantum account (get your API key & CRN at https://quantum.cloud.ibm.com):")
        token = getpass.getpass("  IBM Quantum API token : ").strip()
    if not token:
        print("Aborted: empty API token.", file=sys.stderr)
        return 2
    if instance is None and sys.stdin.isatty():
        entered = input("  IBM Cloud CRN/instance (press Enter if default): ").strip()
        instance = entered or None

    kwargs: dict[str, object] = {
        "channel": args.channel,
        "token": token,
        "overwrite": True,
    }
    if instance:
        kwargs["instance"] = instance
    QiskitRuntimeService.save_account(**kwargs)
    print(f"Saved IBM Quantum credentials (channel={args.channel}).")

    if not args.skip_verify:
        try:
            service = QiskitRuntimeService()
            backends = service.backends(simulator=False, operational=True)
            names = [f"{b.name} ({b.num_qubits}q)" for b in sorted(backends, key=lambda x: x.num_qubits, reverse=True)[:5]]
            print(f"Verified connection! Available QPUs: {', '.join(names)}")
        except Exception as exc:
            print(f"Credentials saved, but live verification failed: {exc}", file=sys.stderr)
            return 1

    print("\nNext steps:")
    print("  1. Harvest wide-chip quantum entropy: qrng harvest --wide --qubits 80 --rounds 3 --shots 32768 --audit-fraction 0.1")
    print("  2. Start the local QEaaS dashboard  : qrng serve --auto-refill --refill-mode ibm")
    return 0


def cmd_budget(args: argparse.Namespace) -> int:
    """Estimate certified quantum entropy throughput & yield for an IBM Quantum QPU time budget."""
    std = estimate_ibm_qpu_budget(
        qpu_minutes=args.minutes,
        num_qubits=12,
        rounds=1,
        shots_per_job=16384,
        audit_fraction=0.50,
        certified_entropy_rate=args.entropy_rate,
    )
    wide = estimate_ibm_qpu_budget(
        qpu_minutes=args.minutes,
        num_qubits=args.qubits,
        rounds=args.rounds,
        shots_per_job=args.shots,
        audit_fraction=args.audit_fraction,
        certified_entropy_rate=args.entropy_rate,
    )
    if args.json:
        print(json.dumps({"standard_12q": std, "wide_optimized": wide}, indent=2))
        return 0

    print(f"IBM Quantum Entropy Yield Estimator ({args.minutes:g} QPU minutes = {int(args.minutes * 60)} QPU seconds)")
    print("=" * 78)
    for label, row in [
        ("Baseline (12q x 1 round, 16k shots, 50% audit)", std),
        (f"Wide-Chip ({row_q}q x {args.rounds} rounds, {args.shots:,} shots, {int(args.audit_fraction*100)}% audit)" if (row_q := args.qubits) else "", wide),
    ]:
        print(f"\n  {label}")
        print(f"    Throughput              : {row['certified_bits_per_qpu_sec']:,} certified bits / QPU-sec")
        print(f"    Est. QPU time / job     : ~{row['est_qpu_sec_per_job']} s ({row['jobs_in_budget']} jobs in {args.minutes:g} min)")
        print(f"    Total certified entropy : {row['total_certified_bits']:,} bits ({row['total_certified_megabytes']} MiB)")
        print(f"    Fresh 256-bit RBG3 seeds: {row['fresh_256bit_rbg3_reseeds']:,} reseeds")
        print(f"    RBG3 CSPRNG capacity    : {row['rbg3_csprng_output_gb_at_64kb_reseed']:,} GiB (reseeding every 64 KiB)")
        print(f"    Pure-quantum RSA-4096   : {row['pure_quantum_rsa4096_keys_no_expansion']:,} keys (zero expansion)")
    speedup = wide["certified_bits_per_qpu_sec"] / max(1, std["certified_bits_per_qpu_sec"])
    print(f"\n  Wide-chip throughput gain : {speedup:.1f}x more certified quantum bits per QPU-second")
    return 0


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
    meta = receipt.payload.get("metadata", {})
    ht = meta.get("sp800_90b_health_tests")

    print(res.format_summary())
    print(f"  Backend              : {src.get('backend_name')} (job_id={src.get('ibm_job_id')})")
    print(f"  Created UTC          : {receipt.payload.get('created_utc')}")
    print(
        f"  Certified output     : {ext.get('output_bits'):,} bits "
        f"({ext.get('output_bytes'):,} bytes, eps <= {ext.get('epsilon_bound'):.2e})"
    )
    if ht:
        print(
            f"  SP 800-90B RCT/APT   : {'PASS' if ht.get('passed') else 'FAIL'} "
            f"({len(ht.get('passed_channels', []))}/{ht.get('num_channels')} channels, "
            f"worst run={ht.get('worst_max_run_length')}/{ht.get('rct_cutoff')}, "
            f"worst APT={ht.get('worst_apt_window_count')}/{ht.get('apt_cutoff')})"
        )
    if pool_payload is not None:
        print(
            f"  Pool status on disk  : {pool_payload.get('remaining_bytes', 0):,} / "
            f"{pool_payload.get('initial_bytes', '?')} bytes remaining"
        )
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
    ht = cert.get("metadata", {}).get("sp800_90b_health_tests")

    print(f"Quantum Pool Status: {pool_path}")
    print(
        f"  Backend / Job ID     : {src.get('backend_name', cert.get('backend', 'unknown'))} / "
        f"{src.get('ibm_job_id', cert.get('job_id', 'local'))}"
    )
    print(
        f"  Remaining bytes      : {payload.get('remaining_bytes', 0):,} bytes "
        f"({payload.get('bytes_consumed', 0):,} consumed)"
    )
    if aud:
        print(
            f"  Certified H_inf      : {aud.get('certified_entropy_per_shot', 0):.3f} bits/shot "
            f"(H2={aud.get('h2_per_shot_unbiased', 0):.3f})"
        )
        print(
            f"  Connected kappa_2/3  : k2 sig={k2.get('num_significant', 0)} "
            f"(max={k2.get('max_abs_cumulant', 0):.4f}) | k3 sig={k3.get('num_significant', 0)} "
            f"(max={k3.get('max_abs_cumulant', 0):.4f})"
        )
    if ht:
        print(
            f"  SP 800-90B RCT/APT   : {'PASS' if ht.get('passed') else 'FAIL'} "
            f"({len(ht.get('passed_channels', []))}/{ht.get('num_channels')} channels)"
        )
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


def _open_everyday_rng(args: argparse.Namespace) -> QuantumCSPRNG:
    """Open a QuantumCSPRNG either from a running `qrng serve` daemon or a local `.qpool.json`."""
    server_url = getattr(args, "server", None)
    if server_url:
        client = QEaaSClient(server_url, api_key=getattr(args, "api_key", None))
        return client.create_local_csprng(mix_os_entropy=not getattr(args, "no_os_mix", False))
    pool_path = Path(args.pool)
    if not pool_path.exists():
        raise FileNotFoundError(f"Quantum pool not found at {pool_path}. Run `qrng harvest` first.")
    return QuantumCSPRNG.from_pool_file(
        pool_path,
        seed_bytes=32,
        consume=True,
        mix_os_entropy=not getattr(args, "no_os_mix", False),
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
        for _ in range(count):
            print(base64.urlsafe_b64encode(rng.randbytes(nbytes)).rstrip(b"=").decode("ascii"))
    elif kind == "uuid":
        rng = _open_rng_from_pool(pool_path, strict=strict, strict_bytes_needed=16 * count, mix_os=mix_os)
        for _ in range(count):
            b = bytearray(rng.randbytes(16))
            b[6] = (b[6] & 0x0F) | 0x40
            b[8] = (b[8] & 0x3F) | 0x80
            print(str(uuid.UUID(bytes=bytes(b))))
    elif kind == "password":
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


def cmd_serve(args: argparse.Namespace) -> int:
    """Start the NIST SP 800-90C RBG3 fail-closed Quantum Entropy-as-a-Service (QEaaS) daemon."""
    pool_path = Path(args.pool)
    if not pool_path.exists():
        print(f"Error: pool not found at {pool_path}. Run `qrng harvest` first.", file=sys.stderr)
        return 2

    refill_cfg = RefillConfig(
        enabled=bool(args.auto_refill),
        threshold_bytes=int(args.refill_threshold),
        sim=(args.refill_mode == "sim"),
        backend_name=str(args.refill_backend),
        num_qubits=int(args.refill_qubits),
        num_shots=int(args.refill_shots),
    )

    engine = QEaaSEngine(
        pool_path,
        state_dir=args.state_dir,
        seed_bytes=args.seed_bytes,
        reseed_interval_bytes=args.reseed_bytes,
        reseed_interval_requests=args.reseed_requests,
        reseed_interval_seconds=args.reseed_seconds,
        mix_os_entropy=not args.no_os_mix,
        refill_config=refill_cfg,
    )
    api_key = args.api_key or os.environ.get("QRNG_API_KEY") or None
    if args.host not in ("127.0.0.1", "localhost", "::1") and not api_key:
        print(
            "WARNING: Binding QEaaS daemon to non-loopback interface "
            f"{args.host!r} WITHOUT --api-key / QRNG_API_KEY! "
            "Set --api-key before exposing on any shared network.",
            file=sys.stderr,
        )

    server = create_qeaas_http_server(
        engine,
        host=args.host,
        port=args.port,
        api_key=api_key,
        cors_origin=args.cors_origin,
    )
    server.verbose_logging = not args.quiet  # type: ignore[attr-defined]
    st = engine.health_status()

    print(f"qrng-fwht QEaaS daemon listening on http://{args.host}:{args.port}")
    print(f"  Live Web Dashboard   : http://{args.host}:{args.port}/")
    print(f"  Standard             : {st['standard']} (fail-closed HTTP 503)")
    print(f"  Quantum Source       : {st['backend_name']} (job_id={st['ibm_job_id']})")
    print(f"  Pool remaining       : {st['pool_remaining_bytes']:,} bytes (epoch={st['reseed_epoch']})")
    print(f"  Auto-refill          : {'ON (' + st['auto_refill']['mode'] + ', <' + str(refill_cfg.threshold_bytes) + ' B)' if refill_cfg.enabled else 'OFF'}")
    print(f"  Attestation Ed25519  : {st['attestation_key_fingerprint']}...")
    print(f"  Auth                 : {'Bearer token enabled' if args.api_key else 'open (localhost)'}")
    print("  Endpoints            : /, /v1/health, /v1/random, /v1/seed, /v1/uuid, /v1/int, /v1/keygen/*, /v1/dp/*, /v1/ledger, /v1/refill")

    def _shutdown(_signum: int, _frame: object) -> None:
        print("\nShutting down QEaaS server cleanly...")
        server.shutdown()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0


def cmd_install_service(args: argparse.Namespace) -> int:
    """Generate a ready-to-load macOS LaunchAgent or Linux systemd user service for `qrng serve`."""
    import platform
    import shutil

    target_os = args.platform
    if target_os == "auto":
        target_os = "macos" if platform.system() == "Darwin" else "linux"

    qrng_bin = shutil.which("qrng") or str(Path(sys.executable).with_name("qrng"))
    pool_path = str(Path(args.pool).expanduser().resolve())
    serve_args = [qrng_bin, "serve", "--pool", pool_path, "--host", args.host, "--port", str(args.port)]
    if args.auto_refill:
        serve_args.extend(["--auto-refill", "--refill-mode", args.refill_mode, "--refill-backend", args.refill_backend])

    if target_os == "macos":
        out_path = Path(args.out) if args.out else (Path.home() / "Library" / "LaunchAgents" / "com.qrng-fwht.daemon.plist")
        log_dir = DEFAULT_POOL_DIR / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        args_xml = "\n".join(f"    <string>{a}</string>" for a in serve_args)
        content = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>com.qrng-fwht.daemon</string>
  <key>ProgramArguments</key>
  <array>
{args_xml}
  </array>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <true/>
  <key>StandardOutPath</key>
  <string>{log_dir / "qeaas.out.log"}</string>
  <key>StandardErrorPath</key>
  <string>{log_dir / "qeaas.err.log"}</string>
</dict>
</plist>
"""
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(content, encoding="utf-8")
        print(f"Wrote macOS LaunchAgent: {out_path}")
        print(f"  Start now : launchctl load -w {out_path}")
        print(f"  Stop      : launchctl unload -w {out_path}")
        print(f"  Dashboard : http://{args.host}:{args.port}/")
        return 0

    # Linux systemd --user service
    out_path = Path(args.out) if args.out else (Path.home() / ".config" / "systemd" / "user" / "qrng-fwht.service")
    exec_line = " ".join(serve_args)
    content = f"""[Unit]
Description=qrng-fwht NIST SP 800-90C RBG3 Quantum Entropy-as-a-Service Daemon
After=network-online.target

[Service]
Type=simple
ExecStart={exec_line}
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content, encoding="utf-8")
    print(f"Wrote Linux systemd user unit: {out_path}")
    print("  Start now : systemctl --user daemon-reload && systemctl --user enable --now qrng-fwht.service")
    print(f"  Dashboard : http://{args.host}:{args.port}/")
    return 0


def cmd_keygen(args: argparse.Namespace) -> int:
    """Generate everyday cryptographic keys & passphrases with quantum provenance receipts."""
    try:
        rng = _open_everyday_rng(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    kind = args.kind
    if kind == "ssh-ed25519":
        bundle = generate_ssh_ed25519_keypair(rng, comment=args.comment)
        if args.out:
            priv_p, pub_p, rec_p = bundle.save(args.out)
            if args.json:
                print(
                    json.dumps(
                        {
                            "private_key_path": str(priv_p),
                            "public_key_path": str(pub_p),
                            "receipt_path": str(rec_p),
                            "fingerprint_sha256": bundle.fingerprint_sha256,
                            "public_key": bundle.public_key_openssh,
                            "receipt": bundle.receipt,
                        },
                        indent=2,
                    )
                )
            else:
                print(f"Generated quantum-seeded OpenSSH Ed25519 keypair:")
                print(f"  Private key (0600) : {priv_p}")
                print(f"  Public key         : {pub_p}")
                print(f"  Provenance receipt : {rec_p}")
                print(f"  Fingerprint        : {bundle.fingerprint_sha256}")
                print(f"  Public key line    : {bundle.public_key_openssh}")
        else:
            if args.json:
                print(
                    json.dumps(
                        {
                            "fingerprint_sha256": bundle.fingerprint_sha256,
                            "public_key": bundle.public_key_openssh,
                            "private_key_openssh": bundle.private_key_openssh,
                            "receipt": bundle.receipt,
                        },
                        indent=2,
                    )
                )
            else:
                print(bundle.private_key_openssh, end="")
                print(f"# Public key  : {bundle.public_key_openssh}")
                print(f"# Fingerprint : {bundle.fingerprint_sha256}")
                print(f"# Receipt     : {bundle.receipt['key_receipt_sha256']}")
        return 0

    if kind == "wireguard":
        wg = generate_wireguard_keypair(rng)
        if args.save_receipt:
            Path(args.save_receipt).write_text(json.dumps(wg.receipt, indent=2) + "\n", encoding="utf-8")
        if args.json:
            print(
                json.dumps(
                    {
                        "private_key": wg.private_key_b64,
                        "public_key": wg.public_key_b64,
                        "receipt": wg.receipt,
                    },
                    indent=2,
                )
            )
        else:
            print(f"PrivateKey = {wg.private_key_b64}")
            print(f"PublicKey  = {wg.public_key_b64}")
            print(f"Receipt    = {wg.receipt['key_receipt_sha256']}")
        return 0

    if kind in ("aes256", "api-key"):
        prefix = args.prefix if kind == "api-key" else ""
        sym = generate_symmetric_key(rng, num_bytes=args.bytes, prefix=prefix)
        if args.save_receipt:
            Path(args.save_receipt).write_text(json.dumps(sym.receipt, indent=2) + "\n", encoding="utf-8")
        if args.json:
            print(
                json.dumps(
                    {
                        "key_id": sym.key_id,
                        "entropy_bits": sym.entropy_bits,
                        "token": sym.token,
                        "key_hex": sym.key_hex,
                        "key_b64": sym.key_b64,
                        "receipt": sym.receipt,
                    },
                    indent=2,
                )
            )
        else:
            if kind == "api-key":
                print(sym.token)
            else:
                print(f"Key (hex)  : {sym.key_hex}")
                print(f"Key (b64)  : {sym.key_b64}")
            print(f"Key ID     : {sym.key_id}")
            print(f"Receipt    : {sym.receipt['key_receipt_sha256']}")
        return 0

    if kind == "passphrase":
        pp = generate_recovery_passphrase(rng, num_entropy_words=args.words, separator=args.sep)
        if args.save_receipt:
            Path(args.save_receipt).write_text(json.dumps(pp.receipt, indent=2) + "\n", encoding="utf-8")
        if args.json:
            print(
                json.dumps(
                    {
                        "phrase": pp.phrase,
                        "entropy_bits": pp.entropy_bits,
                        "checksum_word": pp.checksum_word,
                        "fingerprint": pp.fingerprint,
                        "receipt": pp.receipt,
                    },
                    indent=2,
                )
            )
        else:
            print(pp.phrase)
            print(
                f"# Entropy: {pp.entropy_bits} bits ({args.words} quantum words + 1 SHA-256 checksum word '{pp.checksum_word}')"
            )
            print(f"# Fingerprint: {pp.fingerprint} | Receipt: {pp.receipt['key_receipt_sha256']}")
        return 0

    if kind == "rsa":
        bundle = generate_audited_rsa_keypair(rng, key_size=args.bits)
        bundle.verify_sign_roundtrip()
        if args.out:
            priv_p, pub_p, rec_p = bundle.save(args.out)
            if args.json:
                print(
                    json.dumps(
                        {
                            "private_key_path": str(priv_p),
                            "public_key_path": str(pub_p),
                            "receipt_path": str(rec_p),
                            "modulus_sha256": bundle.modulus_sha256,
                            "candidates_tested": bundle.candidates_tested,
                            "receipt": bundle.receipt,
                        },
                        indent=2,
                    )
                )
            else:
                print(f"Generated quantum-seeded RSA-{bundle.key_size} keypair (RSA-PSS self-test PASS):")
                print(f"  Private key : {priv_p} (chmod 0600)")
                print(f"  Public key  : {pub_p}")
                print(f"  Receipt     : {rec_p}")
                print(f"  Modulus FP  : {bundle.modulus_sha256}")
                print(f"  Prime tries : {bundle.candidates_tested}")
        else:
            if args.save_receipt:
                Path(args.save_receipt).write_text(json.dumps(bundle.receipt, indent=2) + "\n", encoding="utf-8")
            if args.json:
                print(
                    json.dumps(
                        {
                            "key_size": bundle.key_size,
                            "modulus_sha256": bundle.modulus_sha256,
                            "candidates_tested": bundle.candidates_tested,
                            "public_key_pem": bundle.public_key_pem,
                            "private_key_pem": bundle.private_key_pem,
                            "receipt": bundle.receipt,
                        },
                        indent=2,
                    )
                )
            else:
                print(f"Generated quantum-seeded RSA-{bundle.key_size} (Modulus FP: {bundle.modulus_sha256})")
                print(bundle.public_key_pem.strip())
                print(f"Receipt SHA256: {bundle.receipt['key_receipt_sha256']}")
        return 0

    if kind == "ml-kem":
        mlk = generate_ml_kem_seed_bundle(rng, param_set=args.param_set)
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(mlk.to_secret_dict(), indent=2) + "\n", encoding="utf-8")
            os.chmod(out_p, 0o600)
        if args.save_receipt:
            Path(args.save_receipt).write_text(json.dumps(mlk.receipt, indent=2) + "\n", encoding="utf-8")
        if args.json:
            print(json.dumps(mlk.to_secret_dict(), indent=2))
        else:
            print(f"Generated NIST FIPS 203 ML-KEM-{mlk.param_set} root seeds (k={mlk.k_module_rank}, eta1={mlk.eta1}):")
            print(f"  Seed ID     : {mlk.seed_id}")
            print(f"  d (256-bit) : {mlk.seed_d_hex}")
            print(f"  z (256-bit) : {mlk.seed_z_hex}")
            print(f"  CBD_{mlk.eta1} poly   : {mlk.sample_error_poly_preview[:8]} ...")
            print(f"  Receipt SHA : {mlk.receipt['key_receipt_sha256']}")
            if args.out:
                print(f"  Saved       : {args.out} (chmod 0600)")
        return 0

    print(f"Unknown keygen kind: {kind}", file=sys.stderr)
    return 2


def cmd_crypto_lab(args: argparse.Namespace) -> int:
    """Run the live RSA Batch-GCD Attack Demo and NIST FIPS 203 ML-KEM CBD_2 Bias Audit."""
    try:
        rng = _open_everyday_rng(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    rsa_res = run_rsa_batch_gcd_attack_demo(rng, num_keys=args.fleet_size, prime_bits=args.prime_bits)
    cbd_res = run_ml_kem_cbd_bias_audit(rng, num_coefficients=args.cbd_samples, eta=2)

    if args.json:
        print(json.dumps({"rsa_batch_gcd_attack": rsa_res, "ml_kem_cbd_bias_audit": cbd_res}, indent=2))
        return 0

    u_rsa = rsa_res["unaudited_low_entropy_rng"]
    q_rsa = rsa_res["qrng_fwht_audited_rng"]
    print("=" * 72)
    print("  1. RSA BATCH-GCD SHARED-PRIME ATTACK ('Mining Your Ps and Qs')")
    print("=" * 72)
    print(f"  Fleet tested                 : {rsa_res['fleet_size']} RSA-{rsa_res['modulus_bits']} keys")
    print(f"  Unaudited low-entropy RNG    : {u_rsa['keys_compromised']}/{rsa_res['fleet_size']} keys FACTORED ({u_rsa['compromise_rate_pct']}%)")
    if u_rsa["sample_live_crack"]:
        sc = u_rsa["sample_live_crack"]
        print(
            f"    -> Live crack (key #{sc['victim_key_index']} & #{sc['colliding_key_index']}): "
            f"private exponent recovered, decrypted = {sc['decrypted_plaintext']!r}"
        )
    print(f"  qrng-fwht audited RBG3 RNG   : {q_rsa['keys_compromised']}/{rsa_res['fleet_size']} keys FACTORED ({q_rsa['compromise_rate_pct']}%)")

    u_cbd = cbd_res["unaudited_biased_qpu_stream"]
    q_cbd = cbd_res["qrng_fwht_audited_stream"]
    print("\n" + "=" * 72)
    print(f"  2. POST-QUANTUM {cbd_res['standard']}")
    print("=" * 72)
    print(
        f"  Raw biased QPU (p1=0.646)    : mean={u_cbd['mean']:+.4f} (ideal 0.0), "
        f"TVD={u_cbd['total_variation_distance']:.4f}, chi2={u_cbd['chi2_stat']:.1f} "
        f"(p={u_cbd['chi2_p_value']:.2e}) -> {'PASS' if u_cbd['passes_fips203_distribution_check'] else 'FAIL'}"
    )
    print(
        f"  qrng-fwht Toeplitz RBG3      : mean={q_cbd['mean']:+.4f} (ideal 0.0), "
        f"TVD={q_cbd['total_variation_distance']:.4f}, chi2={q_cbd['chi2_stat']:.2f} "
        f"(p={q_cbd['chi2_p_value']:.3f}) -> {'PASS' if q_cbd['passes_fips203_distribution_check'] else 'FAIL'}"
    )
    return 0


def cmd_dp(args: argparse.Namespace) -> int:
    """Generate quantum-seeded Differential Privacy (Laplace or Gaussian) privatized values."""
    try:
        rng = _open_everyday_rng(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    dp = QuantumDifferentialPrivacy(rng)
    mech = args.mechanism
    outputs: list[dict[str, float]] = []

    for _ in range(args.count):
        if mech == "laplace":
            noise = dp.laplace_noise(sensitivity=args.sensitivity, epsilon=args.epsilon)
            sigma = None
        else:
            sigma = dp.gaussian_sigma(sensitivity=args.sensitivity, epsilon=args.epsilon, delta=args.delta)
            noise = dp.gaussian_noise(sensitivity=args.sensitivity, epsilon=args.epsilon, delta=args.delta)
        noisy_val = args.value + noise
        outputs.append({"value": args.value, "noise": noise, "privatized": noisy_val})

    if args.json:
        print(
            json.dumps(
                {
                    "mechanism": mech,
                    "sensitivity": args.sensitivity,
                    "epsilon": args.epsilon,
                    "delta": None if mech == "laplace" else args.delta,
                    "sigma": sigma,
                    "results": outputs,
                },
                indent=2,
            )
        )
    else:
        for row in outputs:
            print(f"{row['privatized']:.6f}  (true={row['value']:.6f}, noise={row['noise']:+.6f})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="qrng",
        description="Certified Quantum True RNG, NIST SP 800-90C QEaaS Daemon & Everyday Crypto/DP Toolkit.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # harvest
    h = sub.add_parser("harvest", help="Harvest quantum shots, audit crosstalk & SP 800-90B health, extract pool.")
    h.add_argument("--sim", action="store_true", help="Use local Qiskit Aer simulator instead of IBM hardware.")
    h.add_argument("--backend", type=str, default="ibm_kingston", help="IBM Quantum backend name.")
    h.add_argument("--qubits", type=int, default=8, help="Number of qubits (default: 8; up to 120 with --wide).")
    h.add_argument("--shots", type=int, default=16384, help="Total shots (split disjointly into audit & extract).")
    h.add_argument("--wide", action="store_true", help="Enable chip-wide partitioned FWHT ('Subsets Within Sets') for high throughput.")
    h.add_argument("--block-size", type=int, default=8, help="FWHT subset block size for --wide mode (default: 8).")
    h.add_argument("--rounds", type=int, default=1, help="Mid-circuit [SX, Measure, Reset] rounds per shot (1..8, multiplies bits/QPU-sec).")
    h.add_argument("--audit-fraction", type=float, default=0.5, help="Fraction of shots used strictly for audit (e.g. 0.1 for 100k shots).")
    h.add_argument("--epsilon", type=float, default=2.0 ** -64, help="Leftover Hash security target.")
    h.add_argument("--allow-degraded", action="store_true", help="Proceed even if SP 800-90B health gate fails.")
    h.add_argument("--out", type=Path, default=DEFAULT_POOL_PATH, help="Output .qpool.json path.")
    h.add_argument("--receipt", type=Path, default=None, help="Optional explicit .qreceipt.json path.")
    h.set_defaults(func=cmd_harvest)

    # setup (1-command IBM Quantum account linker)
    st_cmd = sub.add_parser("setup", help="Link your IBM Quantum Platform account or check available QPUs.")
    st_cmd.add_argument("--token", type=str, default=None, help="IBM Quantum API token (prompted securely if omitted).")
    st_cmd.add_argument("--instance", type=str, default=None, help="Optional IBM Cloud CRN / instance.")
    st_cmd.add_argument("--channel", type=str, default="ibm_quantum_platform", help="IBM Quantum channel (default: ibm_quantum_platform).")
    st_cmd.add_argument("--status", action="store_true", help="Check saved credentials and list operational QPUs.")
    st_cmd.add_argument("--skip-verify", action="store_true", help="Save credentials without contacting IBM Quantum.")
    st_cmd.set_defaults(func=cmd_setup)

    # budget (IBM QPU 10-minute yield & throughput estimator)
    bdg = sub.add_parser("budget", help="Estimate certified bits/QPU-sec and total yield for a QPU time budget (e.g. 10 free min).")
    bdg.add_argument("--minutes", type=float, default=10.0, help="QPU execution minutes (default: 10.0 = IBM Open Plan free tier).")
    bdg.add_argument("--qubits", type=int, default=120, help="Parallel physical qubits in wide mode (default: 120).")
    bdg.add_argument("--rounds", type=int, default=3, help="Mid-circuit reset rounds per shot (default: 3).")
    bdg.add_argument("--shots", type=int, default=100000, help="Shots per QPU job (default: 100000).")
    bdg.add_argument("--audit-fraction", type=float, default=0.10, help="Audit split fraction (default: 0.10).")
    bdg.add_argument("--entropy-rate", type=float, default=0.75, help="Assumed certified entropy bits/raw bit (default: 0.75).")
    bdg.add_argument("--json", action="store_true")
    bdg.set_defaults(func=cmd_budget)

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

    # serve (Option A: NIST SP 800-90C RBG3 QEaaS HTTP Daemon + Live Dashboard + Auto-Refill)
    sv = sub.add_parser("serve", help="Run the fail-closed QEaaS HTTP server & live web dashboard.")
    sv.add_argument("--pool", type=Path, default=DEFAULT_POOL_PATH, help="Path to .qpool.json.")
    sv.add_argument("--state-dir", type=Path, default=None, help="Directory for host_secret.key, Ed25519 key & reseed ledger.")
    sv.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    sv.add_argument("--port", type=int, default=8742, help="Bind port (default: 8742).")
    sv.add_argument("--api-key", type=str, default=None, help="Optional Bearer token for API authentication.")
    sv.add_argument("--cors-origin", type=str, default=None, help="Optional trusted CORS origin (default: same-origin only).")
    sv.add_argument("--seed-bytes", type=int, default=32, help="Quantum bytes consumed per RBG3 reseed (default: 32).")
    sv.add_argument("--reseed-bytes", type=int, default=65536, help="Max output bytes before forcing reseed.")
    sv.add_argument("--reseed-requests", type=int, default=10000, help="Max requests before forcing reseed.")
    sv.add_argument("--reseed-seconds", type=float, default=3600.0, help="Max seconds before forcing reseed.")
    sv.add_argument("--auto-refill", action="store_true", help="Enable non-blocking background pool replenishment.")
    sv.add_argument("--refill-threshold", type=int, default=1024, help="Auto-refill trigger threshold in bytes (default: 1024).")
    sv.add_argument("--refill-mode", choices=["sim", "ibm"], default="sim", help="Auto-refill source mode (sim or ibm).")
    sv.add_argument("--refill-backend", type=str, default="ibm_kingston", help="IBM backend name when --refill-mode ibm.")
    sv.add_argument("--refill-qubits", type=int, default=8, help="Qubits per background refill harvest.")
    sv.add_argument("--refill-shots", type=int, default=8192, help="Shots per background refill harvest.")
    sv.add_argument("--no-os-mix", action="store_true", help="Disable local OS entropy mixing inside HKDF.")
    sv.add_argument("--quiet", action="store_true", help="Suppress per-request HTTP access logs.")
    sv.set_defaults(func=cmd_serve)

    # install-service (macOS launchd / Linux systemd user service)
    inst = sub.add_parser("install-service", help="Generate a macOS LaunchAgent or Linux systemd user service for `qrng serve`.")
    inst.add_argument("--platform", choices=["auto", "macos", "linux"], default="auto")
    inst.add_argument("--pool", type=Path, default=DEFAULT_POOL_PATH, help="Path to .qpool.json.")
    inst.add_argument("--host", type=str, default="127.0.0.1")
    inst.add_argument("--port", type=int, default=8742)
    inst.add_argument("--auto-refill", action="store_true")
    inst.add_argument("--refill-mode", choices=["sim", "ibm"], default="ibm")
    inst.add_argument("--refill-backend", type=str, default="ibm_kingston")
    inst.add_argument("--out", type=Path, default=None, help="Optional custom output path for plist/unit file.")
    inst.set_defaults(func=cmd_install_service)

    # keygen (Option C Part 1: Everyday & Post-Quantum Cryptographic Keys)
    kg = sub.add_parser("keygen", help="Generate SSH Ed25519, WireGuard, RSA-2048/4096, ML-KEM-768, AES-256, API keys, or passphrases.")
    kg.add_argument("kind", choices=["ssh-ed25519", "wireguard", "rsa", "ml-kem", "aes256", "api-key", "passphrase"])
    kg.add_argument("--pool", type=Path, default=DEFAULT_POOL_PATH, help="Path to local .qpool.json.")
    kg.add_argument("--server", type=str, default=None, help="Fetch RBG3 seed from running `qrng serve` URL instead of local pool.")
    kg.add_argument("--api-key", type=str, default=None, help="Optional Bearer token when using --server.")
    kg.add_argument("--no-os-mix", action="store_true", help="Disable OS entropy mixing.")
    kg.add_argument("--out", type=Path, default=None, help="Output path (writes key + .pub + .keyreceipt.json).")
    kg.add_argument("--comment", type=str, default="qrng-fwht@quantum", help="SSH public key comment.")
    kg.add_argument("--bits", type=int, choices=[1024, 2048, 3072, 4096], default=2048, help="RSA modulus size in bits (default: 2048).")
    kg.add_argument("--param-set", type=int, choices=[512, 768, 1024], default=768, help="NIST FIPS 203 ML-KEM parameter set (default: 768).")
    kg.add_argument("--prefix", type=str, default="qrng_live_", help="Prefix for `api-key` tokens.")
    kg.add_argument("--bytes", type=int, default=32, help="Byte length for aes256 / api-key (default: 32).")
    kg.add_argument("--words", type=int, default=16, help="Entropy words for passphrase (16 = 128-bit + 1 checksum word).")
    kg.add_argument("--sep", type=str, default=" ", help="Separator between passphrase words.")
    kg.add_argument("--save-receipt", type=Path, default=None, help="Optional path to save .keyreceipt.json.")
    kg.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    kg.set_defaults(func=cmd_keygen)

    # crypto-lab (Live RSA Batch-GCD Attack + Post-Quantum ML-KEM CBD_2 Bias Audit)
    clab = sub.add_parser("crypto-lab", help="Run live RSA Batch-GCD factoring demo & NIST FIPS 203 ML-KEM CBD_2 bias audit.")
    clab.add_argument("--pool", type=Path, default=DEFAULT_POOL_PATH, help="Path to local .qpool.json.")
    clab.add_argument("--server", type=str, default=None, help="Fetch RBG3 seed from running `qrng serve` URL.")
    clab.add_argument("--api-key", type=str, default=None, help="Optional Bearer token when using --server.")
    clab.add_argument("--no-os-mix", action="store_true", help="Disable OS entropy mixing.")
    clab.add_argument("--fleet-size", type=int, default=30, help="Number of RSA keys per fleet (default: 30).")
    clab.add_argument("--prime-bits", type=int, default=128, help="Demo prime bit length for fast GCD lab (default: 128).")
    clab.add_argument("--cbd-samples", type=int, default=8192, help="LWE CBD_2 coefficients to audit (default: 8192).")
    clab.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    clab.set_defaults(func=cmd_crypto_lab)

    # dp (Option C Part 2: Quantum-Seeded Differential Privacy)
    dp = sub.add_parser("dp", help="Add quantum-seeded Laplace or Gaussian Differential Privacy noise.")
    dp.add_argument("mechanism", choices=["laplace", "gaussian"])
    dp.add_argument("--value", type=float, default=0.0, help="True numeric aggregate/query value (default: 0.0 for pure noise).")
    dp.add_argument("--sensitivity", type=float, default=1.0, help="Query L1 (Laplace) or L2 (Gaussian) sensitivity.")
    dp.add_argument("--epsilon", type=float, default=1.0, help="Privacy budget epsilon > 0.")
    dp.add_argument("--delta", type=float, default=1e-5, help="Failure probability delta for Gaussian mechanism.")
    dp.add_argument("--count", type=int, default=1, help="Number of noisy draws to produce.")
    dp.add_argument("--pool", type=Path, default=DEFAULT_POOL_PATH, help="Path to local .qpool.json.")
    dp.add_argument("--server", type=str, default=None, help="Fetch RBG3 seed from running `qrng serve` URL.")
    dp.add_argument("--api-key", type=str, default=None, help="Optional Bearer token when using --server.")
    dp.add_argument("--no-os-mix", action="store_true", help="Disable OS entropy mixing.")
    dp.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    dp.set_defaults(func=cmd_dp)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
