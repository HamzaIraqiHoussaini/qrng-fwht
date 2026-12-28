"""Rigorous unit and integration tests for the FWHT + FFT Toeplitz QRNG pipeline."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from qrng_fwht import (
    QuantumPoolExhaustedError,
    QuantumRandom,
    ToeplitzFFTExtractor,
    audit_shots_fwht,
    build_crosstalk_noise_model,
    build_rcs_circuit,
    build_y_basis_qrng_circuit,
    compute_porter_thomas_xeb,
    fwht,
    sample_aer,
)


def test_fwht_involution_and_parseval() -> None:
    """FWHT(FWHT(v)) == len(v) * v and Parseval's identity holds exactly."""
    rng = np.random.default_rng(123)
    p = rng.random(128)
    p /= np.sum(p)

    c = fwht(p)
    assert math.isclose(c[0], 1.0, abs_tol=1e-12)
    np.testing.assert_allclose(fwht(c) / len(p), p, atol=1e-12)
    # Parseval: sum_x p(x)^2 == (1 / 2^n) * sum_s c(s)^2
    assert math.isclose(float(np.sum(p ** 2)), float(np.sum(c ** 2)) / len(p), rel_tol=1e-12)


def test_coherent_weight3_zzz_crosstalk_signature() -> None:
    """Coherent ZZZ rotation on Y-basis QRNG produces <Y_0 Y_1 Y_2> = -sin(theta) with 0 weight-1/2 bias."""
    theta = 0.55
    expected = -math.sin(theta)
    qc = build_y_basis_qrng_circuit(num_qubits=6, zzz_couplings=[(0, 1, 2, theta)])
    batch = sample_aer(qc, num_shots=32768, noise_model=None, seed_simulator=7)
    report = audit_shots_fwht(batch.shots)

    # Weight-1 and weight-2 bands must remain clean (within statistical noise floor).
    assert report.weight_bands[1].num_significant == 0
    assert report.weight_bands[2].num_significant == 0

    # Weight-3 must flag exactly (0, 1, 2) with coefficient matching -sin(theta).
    w3 = report.weight_bands[3]
    assert w3.num_significant >= 1
    top_qubits, top_coeff, top_z = w3.top_modes[0]
    assert top_qubits == (0, 1, 2)
    assert abs(top_coeff - expected) < 0.02
    assert top_z > 50.0


@pytest.mark.parametrize("n,m", [(32, 17), (128, 64), (513, 211), (1024, 512)])
def test_toeplitz_fft_matches_direct_gf2_bit_for_bit(n: int, m: int) -> None:
    """FFT-accelerated Toeplitz matvec must match exact GF(2) matrix multiplication identically."""
    rng = np.random.default_rng(n * 1000 + m)
    x = rng.integers(0, 2, size=n, dtype=np.uint8)
    seed = rng.integers(0, 2, size=m + n - 1, dtype=np.uint8)

    y_fft = ToeplitzFFTExtractor.toeplitz_matvec_fft(seed, x, m)
    y_direct = ToeplitzFFTExtractor.toeplitz_matvec_direct(seed, x, m)
    np.testing.assert_array_equal(y_fft, y_direct)


def test_end_to_end_pipeline_eliminates_weight3_crosstalk() -> None:
    """Full audit-split + FFT Toeplitz extraction erases weight-1/2/3 hardware leaks."""
    qc = build_y_basis_qrng_circuit(
        num_qubits=8,
        zzz_couplings=[(0, 1, 2, 0.45), (3, 4, 5, -0.35)],
    )
    noise = build_crosstalk_noise_model(
        num_qubits=8,
        readout_p0_given_1=0.04,
        readout_p1_given_0=0.01,
        depol_1q=0.002,
        depol_2q=0.01,
    )
    batch = sample_aer(qc, num_shots=40000, noise_model=noise, seed_simulator=42)
    audit_batch, prod_batch = batch.split(audit_fraction=0.5)

    pre_audit = audit_shots_fwht(audit_batch.shots)
    assert pre_audit.weight_bands[1].num_significant > 0  # asymmetric readout caught
    assert pre_audit.weight_bands[3].num_significant >= 2  # both ZZZ triples caught
    assert pre_audit.certified_entropy_rate > 0.5

    extractor = ToeplitzFFTExtractor(security_epsilon=2.0 ** -64)
    extracted = extractor.extract(prod_batch.shots, pre_audit.certified_entropy_rate)
    assert extracted.extracted_bits_produced > 50000

    # Reshape extracted bits back into 8-bit words and re-audit via FWHT: all bands must be clean.
    n_words = extracted.extracted_bits_produced // 8
    post_words = extracted.extracted_bits[: n_words * 8].reshape(n_words, 8)
    post_audit = audit_shots_fwht(post_words)
    assert post_audit.weight_bands[1].num_significant == 0
    assert post_audit.weight_bands[2].num_significant == 0
    assert post_audit.weight_bands[3].num_significant == 0


def test_porter_thomas_xeb_drops_under_weight3_crosstalk() -> None:
    """Averaged across RCS circuits, ideal XEB ~ 1 while weight-3 ZZZ crosstalk degrades XEB and raises TVD."""
    ideal_xebs, xtalk_xebs, ideal_tvds, xtalk_tvds = [], [], [], []
    for seed in (99, 100, 101, 102):
        ideal_no_meas = build_rcs_circuit(num_qubits=6, depth=8, seed=seed, measure=False)
        ideal_meas = build_rcs_circuit(num_qubits=6, depth=8, seed=seed, measure=True)
        crosstalk_meas = build_rcs_circuit(
            num_qubits=6,
            depth=8,
            seed=seed,
            zzz_couplings_per_layer=[(0, 1, 2, 0.35), (3, 4, 5, -0.35)],
            measure=True,
        )

        ideal_shots = sample_aer(ideal_meas, num_shots=8192, seed_simulator=seed + 10)
        xtalk_shots = sample_aer(crosstalk_meas, num_shots=8192, seed_simulator=seed + 20)

        pt_ideal = compute_porter_thomas_xeb(ideal_no_meas, ideal_shots)
        pt_xtalk = compute_porter_thomas_xeb(ideal_no_meas, xtalk_shots)

        ideal_xebs.append(pt_ideal.linear_xeb)
        xtalk_xebs.append(pt_xtalk.linear_xeb)
        ideal_tvds.append(pt_ideal.tvd_from_ideal)
        xtalk_tvds.append(pt_xtalk.tvd_from_ideal)

    assert float(np.mean(ideal_xebs)) > 0.7
    assert float(np.mean(xtalk_xebs)) < float(np.mean(ideal_xebs)) - 0.3
    assert float(np.mean(xtalk_tvds)) > float(np.mean(ideal_tvds)) + 0.15


def test_quantum_random_drop_in_and_persistence(tmp_path: Path) -> None:
    """QuantumRandom supports standard random API, refuses .seed(), and enforces pool exhaustion."""
    rng = np.random.default_rng(777)
    fake_extracted = rng.integers(0, 256, size=4096, dtype=np.uint8).tobytes()
    qrand = QuantumRandom(fake_extracted, certificate={"backend": "test"})

    vals = [qrand.randint(1, 6) for _ in range(100)]
    assert all(1 <= v <= 6 for v in vals)
    assert len(set(vals)) == 6

    floats = [qrand.random() for _ in range(100)]
    assert all(0.0 <= f < 1.0 for f in floats)

    deck = list(range(20))
    qrand.shuffle(deck)
    assert sorted(deck) == list(range(20))
    assert deck != list(range(20))

    assert isinstance(qrand.gauss(0.0, 1.0), float)

    # Save & reload pool round-trip.
    pool_file = tmp_path / "test.qpool.json"
    qrand.save_pool(pool_file)
    reloaded = QuantumRandom.from_pool(pool_file)
    assert reloaded.certificate["backend"] == "test"
    assert reloaded.remaining_bytes == qrand.remaining_bytes

    # Deterministic seeding and state replay must be rejected.
    with pytest.raises(NotImplementedError):
        qrand.seed(42)
    with pytest.raises(NotImplementedError):
        qrand.getstate()

    # Pool exhaustion must raise explicitly instead of falling back to PRNG.
    tiny = QuantumRandom(b"\xaa")
    assert tiny.getrandbits(8) == 0xAA
    with pytest.raises(QuantumPoolExhaustedError):
        tiny.getrandbits(1)


def test_connected_cumulants_vanish_for_independent_biased_qubits() -> None:
    """Biased independent qubits create huge raw weight-2/3 Walsh moments, but kappa_2 and kappa_3 vanish."""
    rng = np.random.default_rng(2026)
    probs_1 = np.array([0.80, 0.75, 0.20, 0.85, 0.30, 0.70])
    shots = (rng.random((40000, 6)) < probs_1).astype(np.uint8)
    report = audit_shots_fwht(shots)

    # Raw Walsh bands detect large product biases in weights 1, 2, AND 3.
    assert report.weight_bands[1].num_significant >= 5
    assert report.weight_bands[2].num_significant >= 5
    assert report.weight_bands[3].num_significant >= 3

    # Connected cumulants subtract out independent products -> 0 irreducible correlations!
    assert report.connected_cumulants[2].num_significant == 0
    assert report.connected_cumulants[3].num_significant == 0


def test_walsh_w3_filter_cancels_w1_and_w2_while_amplifying_w3() -> None:
    """4-frame Walsh-Hadamard W3 filter eliminates huge Z & ZZ errors and amplifies ZZZ 4x."""
    from qiskit.quantum_info import Statevector
    from run_ibm_weight3_filter import TRIPLE_1, TRIPLE_2, build_weight3_walsh_echo_circuit

    # Inject huge weight-1 Z (0.25/blk) and weight-2 ZZ (0.20/blk), plus small weight-3 ZZZ (0.05/blk).
    qc = build_weight3_walsh_echo_circuit(
        filtered=True,
        injected_z_per_block=[(q, 0.25) for q in range(8)],
        injected_zz_per_block=[
            (TRIPLE_1[0], TRIPLE_1[1], 0.20),
            (TRIPLE_1[1], TRIPLE_1[2], -0.18),
            (TRIPLE_2[0], TRIPLE_2[1], 0.22),
            (TRIPLE_2[1], TRIPLE_2[2], 0.15),
        ],
        injected_zzz_per_block=[
            (TRIPLE_1[0], TRIPLE_1[1], TRIPLE_1[2], 0.05),
            (TRIPLE_2[0], TRIPLE_2[1], TRIPLE_2[2], -0.04),
        ],
        measure=False,
    )
    probs = np.abs(Statevector.from_instruction(qc).data) ** 2
    coeffs = fwht(probs)

    # Every weight-1 and weight-2 Walsh coefficient must be identically 0!
    for q in range(8):
        assert abs(coeffs[1 << q]) < 1e-12
    for a, b in [(TRIPLE_1[0], TRIPLE_1[1]), (TRIPLE_1[1], TRIPLE_1[2]), (TRIPLE_2[0], TRIPLE_2[1])]:
        assert abs(coeffs[(1 << a) | (1 << b)]) < 1e-12

    # Both targeted weight-3 ZZZ modes must be amplified by exactly 4x!
    m1 = (1 << TRIPLE_1[0]) | (1 << TRIPLE_1[1]) | (1 << TRIPLE_1[2])
    m2 = (1 << TRIPLE_2[0]) | (1 << TRIPLE_2[1]) | (1 << TRIPLE_2[2])
    assert math.isclose(coeffs[m1], -math.sin(4.0 * 0.05), abs_tol=1e-12)
    assert math.isclose(coeffs[m2], -math.sin(4.0 * -0.04), abs_tol=1e-12)


def test_quantum_csprng_methods_reseed_and_security(tmp_path) -> None:
    """QuantumCSPRNG supports full random.Random + helpers, auto-reseed, and rejects state replay."""
    import uuid
    from qrng_fwht import QuantumCSPRNG

    seed = bytes(range(32))
    # Reject undersized quantum seeds (< 256 bits).
    with pytest.raises(ValueError):
        QuantumCSPRNG(b"\x01" * 16)

    # With OS mixing enabled, even identical quantum seeds produce distinct streams.
    c1 = QuantumCSPRNG(seed, mix_os_entropy=True)
    c2 = QuantumCSPRNG(seed, mix_os_entropy=True)
    assert c1.token_bytes(32) != c2.token_bytes(32)

    # Full random.Random + practical real-world helpers.
    u = c1.uuid4()
    parsed = uuid.UUID(u)
    assert parsed.version == 4
    assert len(c1.token_hex(32)) == 64
    assert len(c1.token_urlsafe(24)) >= 32
    assert len(c1.password(24)) == 24
    assert 0.0 <= c1.random() < 1.0
    assert 1 <= c1.randint(1, 100) <= 100
    assert isinstance(c1.gauss(0.0, 1.0), float)

    # Must block PRNG seeding & state replay.
    with pytest.raises(NotImplementedError):
        c1.seed(42)
    with pytest.raises(NotImplementedError):
        c1.getstate()
    with pytest.raises(NotImplementedError):
        c1.setstate(None)

    # Auto-reseed triggers cleanly at reseed_interval_bytes.
    reseed_calls = 0

    def next_qseed() -> bytes:
        nonlocal reseed_calls
        reseed_calls += 1
        return bytes([(reseed_calls * 37 + i) % 256 for i in range(32)])

    c_auto = QuantumCSPRNG(seed, reseed_interval_bytes=64, reseed_fn=next_qseed)
    c_auto.randbytes(64)
    assert c_auto.reseed_count == 0
    c_auto.randbytes(32)
    assert c_auto.reseed_count == 1
    assert reseed_calls == 1


def test_audit_receipt_tamper_detection_and_atomic_pool_consumption(tmp_path) -> None:
    """Receipts detect any tampering, and disk pool consumption never reuses quantum bytes."""
    import json
    from qrng_fwht import (
        QuantumAuditReceipt,
        QuantumCSPRNG,
        consume_pool_bytes_atomic,
        save_verified_pool,
    )

    qc = build_y_basis_qrng_circuit(num_qubits=6)
    batch = sample_aer(qc, num_shots=4096, seed_simulator=42)
    audit_b, ext_b = batch.split(0.5)
    report = audit_shots_fwht(audit_b.shots)
    ext = ToeplitzFFTExtractor(security_epsilon=2.0 ** -64).extract(
        ext_b.shots.reshape(-1),
        certified_entropy_rate_per_bit=report.certified_entropy_per_shot / 6.0,
    )
    pool_bytes = ext.to_bytes()

    receipt = QuantumAuditReceipt.create(
        backend_name="aer_simulator",
        circuit_type="y_basis_qrng",
        num_qubits=6,
        num_audit_shots=audit_b.num_shots,
        num_extract_shots=ext_b.num_shots,
        audit_report=report,
        extraction=ext,
        audit_shots=audit_b.shots,
        ibm_job_id="test_job_123",
    )

    # 1. Valid receipt + untouched pool passes every check.
    assert receipt.verify(initial_pool_bytes=pool_bytes).ok is True

    # 2. Tampering with 1 character of metadata fails receipt_sha256_integrity.
    tampered = json.loads(json.dumps(receipt.payload))
    tampered["source"]["ibm_job_id"] = "forged_job_999"
    bad_ver = QuantumAuditReceipt(tampered).verify(initial_pool_bytes=pool_bytes)
    assert bad_ver.ok is False
    assert bad_ver.checks["receipt_sha256_integrity"] is False

    # 3. Tampering with 1 byte of pool fails pool_bytes_sha256_match.
    corrupted_pool = bytearray(pool_bytes)
    corrupted_pool[0] ^= 0xFF
    bad_pool_ver = receipt.verify(initial_pool_bytes=bytes(corrupted_pool))
    assert bad_pool_ver.ok is False
    assert bad_pool_ver.checks["pool_bytes_sha256_match"] is False

    # 4. Atomic disk consumption never reuses bytes and preserves initial commitment verification.
    pool_path, rec_path = save_verified_pool(
        pool_bytes, receipt, tmp_path / "test.qpool.json"
    )
    chunk1, p1 = consume_pool_bytes_atomic(pool_path, 32)
    chunk2, p2 = consume_pool_bytes_atomic(pool_path, 32)
    assert chunk1 != chunk2
    assert chunk1 == pool_bytes[:32]
    assert chunk2 == pool_bytes[32:64]
    assert p2["bytes_consumed"] == 64
    assert p2["remaining_bytes"] == len(pool_bytes) - 64

    loaded_receipt = QuantumAuditReceipt.load(rec_path)
    assert loaded_receipt.verify(pool_file_payload=p2).ok is True

    # Seeding QuantumCSPRNG from pool consumes another 32 fresh bytes atomically.
    csprng = QuantumCSPRNG.from_pool_file(pool_path, seed_bytes=32, consume=True)
    assert len(csprng.token_hex(16)) == 32
    p3 = json.loads(pool_path.read_text(encoding="utf-8"))
    assert p3["bytes_consumed"] == 96


def test_cli_end_to_end_harvest_verify_status_gen(tmp_path, capsys) -> None:
    """Full CLI workflow: harvest -> verify -> status -> gen (hybrid + strict)."""
    from qrng_fwht.cli import main as cli_main

    pool_path = tmp_path / "cli_test.qpool.json"
    assert cli_main(["harvest", "--sim", "--qubits", "6", "--shots", "4096", "--out", str(pool_path)]) == 0
    assert cli_main(["verify", str(pool_path)]) == 0
    assert cli_main(["status", "--pool", str(pool_path)]) == 0
    assert cli_main(["gen", "hex", "--pool", str(pool_path), "--bytes", "16"]) == 0
    assert cli_main(["gen", "password", "--pool", str(pool_path), "--length", "20", "--strict"]) == 0
    assert cli_main(["gen", "uuid", "--pool", str(pool_path)]) == 0
    assert cli_main(["gen", "int", "--pool", str(pool_path), "--min", "1", "--max", "1000", "--count", "3"]) == 0
    assert cli_main(["gen", "shuffle", "--pool", str(pool_path), "--items", "alpha,beta,gamma,delta"]) == 0


def test_parallel_chip_wide_w3_spectroscopy_circuits_exact() -> None:
    """Parallel 5-qubit T-junction Walsh-W3 circuits cancel Z & ZZ and amplify ZZZ 4x on all tiles."""
    from qiskit.quantum_info import DensityMatrix, partial_trace
    from qrng_fwht.spectroscopy import build_parallel_w3_spectroscopy_circuits

    # Test 2 disjoint 5-qubit tiles (10 qubits total) with huge injected Z and ZZ noise.
    circs = build_parallel_w3_spectroscopy_circuits(
        num_tiles=2,
        cz_echo_repeats=1,
        spectator_cz_per_block=4,
        cal_theta_per_block=0.05,
        injected_z_per_block=0.22,
        injected_zz_per_block=0.18,
        measure=False,
    )

    for key in ("walsh_w3_quiet", "walsh_w3_active_spectator"):
        rho = DensityMatrix.from_instruction(circs[key])
        for t in range(2):
            keep = [5 * t + 0, 5 * t + 1, 5 * t + 2]
            trace_out = [q for q in range(10) if q not in keep]
            probs = np.real(np.diag(partial_trace(rho, trace_out).data))
            coeffs = fwht(probs)
            # Every non-trivial Walsh coefficient must be identically 0!
            assert np.allclose(coeffs[1:], 0.0, atol=1e-12)

    # Calibrated circuit must cancel Z & ZZ to 0 and amplify ZZZ by exact 4x on BOTH tiles!
    rho_cal = DensityMatrix.from_instruction(circs["walsh_w3_cal_all_tiles"])
    expected_k3 = -math.sin(4.0 * 0.05)
    for t in range(2):
        keep = [5 * t + 0, 5 * t + 1, 5 * t + 2]
        trace_out = [q for q in range(10) if q not in keep]
        probs = np.real(np.diag(partial_trace(rho_cal, trace_out).data))
        coeffs = fwht(probs)
        assert np.allclose(coeffs[1:7], 0.0, atol=1e-12)
        assert math.isclose(float(coeffs[7]), expected_k3, abs_tol=1e-12)
