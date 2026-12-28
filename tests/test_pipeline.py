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


def test_sp800_90b_rct_and_apt_catch_stuck_and_starved_qubits() -> None:
    """NIST SP 800-90B RCT/APT cutoffs match specification and detect stuck & crosstalk-starved qubits."""
    from qrng_fwht.health_tests import (
        compute_apt_cutoff,
        compute_rct_cutoff,
        run_sp800_90b_health_tests,
    )

    # NIST SP 800-90B exact check: H=0.5, alpha=2^-20 => C_RCT = 1 + ceil(20 / 0.5) = 41
    assert compute_rct_cutoff(0.5, alpha=2.0 ** -20) == 41
    assert compute_rct_cutoff(1.0, alpha=2.0 ** -20) == 21
    apt_c = compute_apt_cutoff(0.85, window_size=512, alpha=2.0 ** -20)
    assert 300 < apt_c < 400

    rng = np.random.default_rng(2026)
    clean_shots = rng.integers(0, 2, size=(4096, 10), dtype=np.uint8)
    clean_rep = run_sp800_90b_health_tests(clean_shots, assumed_h_per_bit=0.80)
    assert clean_rep.passed
    assert clean_rep.failed_channels == []

    # Inject a stuck qubit (channel 0) -> must fail RCT; 1/10 = 10% still within 10% gate!
    stuck_shots = clean_shots.copy()
    stuck_shots[100:160, 0] = 1
    stuck_rep = run_sp800_90b_health_tests(stuck_shots, assumed_h_per_bit=0.80)
    assert not stuck_rep.channel_results[0].rct_passed
    assert 0 in stuck_rep.failed_channels
    assert stuck_rep.passed  # 10% <= 10% allowed

    # Inject Sharif (Dec 2026) crosstalk entropy starvation P(1)=0.21 on 2/10 channels -> APT catches & rejects batch!
    starved = clean_shots.copy()
    starved[:, 1] = (rng.random(4096) < 0.21).astype(np.uint8)
    starved[:, 2] = (rng.random(4096) < 0.21).astype(np.uint8)
    starved_rep = run_sp800_90b_health_tests(starved, assumed_h_per_bit=0.85)
    assert not starved_rep.channel_results[1].apt_passed
    assert not starved_rep.channel_results[2].apt_passed
    assert not starved_rep.passed  # 20% > 10% gate => fail-closed!


def test_qeaas_http_server_rbg3_ledger_and_fail_closed_503(tmp_path) -> None:
    """QEaaS HTTP daemon enforces RBG3 HKDF conditioning, signed hash-chained ledger, auth, and fail-closed 503."""
    import json
    import threading
    import urllib.error
    import urllib.request

    from qrng_fwht.csprng import QuantumAuditReceipt, save_verified_pool
    from qrng_fwht.server import (
        QEaaSClient,
        QEaaSEngine,
        create_qeaas_http_server,
        verify_ledger_chain,
    )

    # Create a small verified 96-byte quantum pool (enough for 3 x 32-byte RBG3 seeds: init + 2 PR reseeds).
    qc = build_y_basis_qrng_circuit(num_qubits=6)
    batch = sample_aer(qc, num_shots=2048, noise_model=None, seed_simulator=11)
    audit_b, ext_b = batch.split(0.5)
    report = audit_shots_fwht(audit_b.shots)
    ext = ToeplitzFFTExtractor(security_epsilon=2.0 ** -64).extract(
        ext_b.shots.reshape(-1), report.certified_entropy_rate
    )
    pool_bytes = ext.to_bytes()[:96]
    receipt = QuantumAuditReceipt.create(
        backend_name="aer_sim_test",
        circuit_type="y_basis_qrng",
        num_qubits=6,
        num_audit_shots=audit_b.num_shots,
        num_extract_shots=ext_b.num_shots,
        audit_report=report,
        extraction=ext,
        audit_shots=audit_b.shots,
    )

    pool_a = tmp_path / "srv_a" / "test.qpool.json"
    pool_b = tmp_path / "srv_b" / "test.qpool.json"
    save_verified_pool(pool_bytes, receipt, pool_a)
    save_verified_pool(pool_bytes, receipt, pool_b)

    # Two independent engines given the EXACT SAME raw quantum bytes (and mix_os_entropy=False)
    # must diverge completely because of their unique never-exported HKDF host secret keys!
    eng_a = QEaaSEngine(pool_a, state_dir=tmp_path / "srv_a", mix_os_entropy=False)
    eng_b = QEaaSEngine(pool_b, state_dir=tmp_path / "srv_b", mix_os_entropy=False)
    assert eng_a.generate_bytes(32).data != eng_b.generate_bytes(32).data

    # Start live HTTP server on ephemeral port with Bearer token authentication.
    token = "test-secret-bearer-token"
    srv = create_qeaas_http_server(eng_a, host="127.0.0.1", port=0, api_key=token)
    srv.verbose_logging = False
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        # Unauthenticated /v1/random must return 401
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{base_url}/v1/random?bytes=16")
        assert exc_info.value.code == 401

        client = QEaaSClient(base_url, api_key=token)
        h = client.health()
        assert h["status"] == "ok"
        assert h["hkdf_host_conditioned"] is True
        assert h["pool_remaining_bytes"] == 64  # 96 - 32 (init)

        # Normal /v1/random + 2 prediction-resistance /v1/seed calls exhaust remaining 64 bytes cleanly.
        b1, meta1 = client.fetch_bytes(32)
        assert len(b1) == 32
        assert meta1["reseed_epoch"] == 1

        s1, m1 = client.fetch_seed(32)
        assert len(s1) == 32 and m1["reseed_epoch"] == 2 and m1["rbg_mode"] == "RBG3-PredictionResistance"

        s2, m2 = client.fetch_seed(32)
        assert len(s2) == 32 and m2["reseed_epoch"] == 3 and m2["pool_remaining_bytes"] == 0

        # Next /v1/seed MUST FAIL CLOSED with HTTP 503 (QuantumPoolExhaustedError)!
        with pytest.raises(QuantumPoolExhaustedError):
            client.fetch_seed(32)

        # Verify hash-chained Ed25519-signed reseed ledger offline!
        ledger = client.ledger()
        assert ledger["chain_verified"] is True
        assert len(ledger["entries"]) == 3
        ok, errs = verify_ledger_chain(ledger["entries"], ledger["attestation_ed25519_public_key_b64"])
        assert ok and not errs

        # Tampering with one entry must break offline verification!
        tampered = json.loads(json.dumps(ledger["entries"]))
        tampered[1]["reason"] = "forged"
        ok_bad, errs_bad = verify_ledger_chain(tampered, ledger["attestation_ed25519_public_key_b64"])
        assert not ok_bad and len(errs_bad) > 0
    finally:
        srv.shutdown()
        srv.server_close()


def test_everyday_keygen_ssh_wireguard_symmetric_and_passphrase(tmp_path) -> None:
    """Quantum-seeded OpenSSH Ed25519, WireGuard X25519, AES-256, API keys, and checksummed passphrases."""
    import base64
    import os
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

    from qrng_fwht.csprng import QuantumCSPRNG
    from qrng_fwht.everyday import (
        generate_recovery_passphrase,
        generate_ssh_ed25519_keypair,
        generate_symmetric_key,
        generate_wireguard_keypair,
        verify_recovery_passphrase,
    )

    rng = QuantumCSPRNG(os.urandom(32), receipt={"source": {"backend_name": "ibm_kingston", "ibm_job_id": "job_demo"}})

    # 1. OpenSSH Ed25519 keypair
    ssh = generate_ssh_ed25519_keypair(rng, comment="hamza@ibm_kingston")
    priv_p, pub_p, rec_p = ssh.save(tmp_path / "id_ed25519_quantum")
    assert (priv_p.stat().st_mode & 0o777) == 0o600
    loaded_priv = serialization.load_ssh_private_key(priv_p.read_bytes(), password=None)
    loaded_pub = serialization.load_ssh_public_key(pub_p.read_bytes())
    sig = loaded_priv.sign(b"quantum-signed-message")
    loaded_pub.verify(sig, b"quantum-signed-message")
    rec_text = rec_p.read_text(encoding="utf-8")
    assert ssh.fingerprint_sha256 in rec_text
    assert "BEGIN OPENSSH PRIVATE KEY" not in rec_text  # receipt NEVER contains private material!

    # 2. WireGuard X25519 keypair
    wg = generate_wireguard_keypair(rng)
    raw_priv = base64.b64decode(wg.private_key_b64)
    assert len(raw_priv) == 32
    assert (raw_priv[0] & 7) == 0 and (raw_priv[31] & 128) == 0 and (raw_priv[31] & 64) == 64
    derived_pub = base64.b64encode(
        X25519PrivateKey.from_private_bytes(raw_priv).public_key().public_bytes(
            encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw
        )
    ).decode("ascii")
    assert derived_pub == wg.public_key_b64

    # 3. Symmetric key & prefixed API token
    api = generate_symmetric_key(rng, num_bytes=32, prefix="qrng_live_")
    assert api.token.startswith("qrng_live_")
    assert api.entropy_bits == 256
    assert api.key_id.startswith("qid_")

    # 4. Recovery passphrase + SHA-256 checksum validation
    pp = generate_recovery_passphrase(rng, num_entropy_words=16)
    assert pp.entropy_bits == 128
    assert len(pp.phrase.split()) == 17  # 16 entropy words + 1 checksum word
    assert verify_recovery_passphrase(pp.phrase) is True
    # Flip last word -> checksum must fail!
    bad_words = pp.phrase.split()
    bad_words[-1] = "acorn" if bad_words[-1] != "acorn" else "agate"
    assert verify_recovery_passphrase(" ".join(bad_words)) is False


def test_quantum_differential_privacy_laplace_and_gaussian_distributions() -> None:
    """QuantumDifferentialPrivacy produces statistically exact Laplace and Gaussian moments."""
    import os
    from qrng_fwht.csprng import QuantumCSPRNG
    from qrng_fwht.everyday import QuantumDifferentialPrivacy

    rng = QuantumCSPRNG(os.urandom(32))
    dp = QuantumDifferentialPrivacy(rng)

    # Laplace(0, b = sensitivity/epsilon = 4.0) -> mean 0, variance 2*b^2 = 32.0
    lap = np.array([dp.laplace_noise(sensitivity=2.0, epsilon=0.5) for _ in range(10000)])
    assert abs(float(np.mean(lap))) < 0.25
    assert abs(float(np.var(lap)) - 32.0) < 2.5

    # Gaussian(0, sigma^2) for sensitivity=1.0, eps=0.5, delta=1e-5
    sigma = dp.gaussian_sigma(sensitivity=1.0, epsilon=0.5, delta=1e-5)
    gau = np.array([dp.gaussian_noise(sensitivity=1.0, epsilon=0.5, delta=1e-5) for _ in range(10000)])
    assert abs(float(np.mean(gau))) < 0.35
    assert abs(float(np.std(gau)) - sigma) / sigma < 0.04


def test_cli_keygen_and_dp_via_live_qeaas_server(tmp_path, capsys) -> None:
    """Full end-to-end CLI: harvest (with SP 800-90B) -> live QEaaS server -> keygen & dp clients."""
    import json
    import threading
    from qrng_fwht.cli import main as cli_main
    from qrng_fwht.server import QEaaSEngine, create_qeaas_http_server

    pool_path = tmp_path / "e2e.qpool.json"
    assert cli_main(["harvest", "--sim", "--qubits", "6", "--shots", "4096", "--out", str(pool_path)]) == 0
    assert cli_main(["verify", str(pool_path)]) == 0

    engine = QEaaSEngine(pool_path, state_dir=tmp_path / "state")
    srv = create_qeaas_http_server(engine, host="127.0.0.1", port=0)
    srv.verbose_logging = False
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{port}"
        ssh_out = tmp_path / "my_quantum_id"
        capsys.readouterr()
        assert cli_main(["keygen", "ssh-ed25519", "--server", url, "--out", str(ssh_out), "--json"]) == 0
        out_ssh = json.loads(capsys.readouterr().out)
        assert out_ssh["fingerprint_sha256"].startswith("SHA256:")
        assert Path(out_ssh["private_key_path"]).exists()

        assert cli_main(["keygen", "wireguard", "--server", url, "--json"]) == 0
        out_wg = json.loads(capsys.readouterr().out)
        assert len(out_wg["public_key"]) == 44

        assert cli_main(["keygen", "passphrase", "--server", url, "--words", "16", "--json"]) == 0
        out_pp = json.loads(capsys.readouterr().out)
        assert out_pp["entropy_bits"] == 128

        assert cli_main(["dp", "laplace", "--server", url, "--value", "100", "--sensitivity", "1", "--epsilon", "0.5", "--json"]) == 0
        out_dp = json.loads(capsys.readouterr().out)
        assert out_dp["mechanism"] == "laplace"
        assert len(out_dp["results"]) == 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_qeaas_dashboard_keygen_dp_and_auto_refill_http_endpoints(tmp_path) -> None:
    """Live server serves HTML dashboard at `/`, POST keygen & DP APIs, and runs atomic background auto-refill."""
    import threading
    import time
    import urllib.request

    from qrng_fwht.csprng import QuantumAuditReceipt, save_verified_pool
    from qrng_fwht.server import (
        QEaaSClient,
        QEaaSEngine,
        RefillConfig,
        create_qeaas_http_server,
        verify_ledger_chain,
    )

    qc = build_y_basis_qrng_circuit(num_qubits=6)
    batch = sample_aer(qc, num_shots=2048, noise_model=None, seed_simulator=33)
    audit_b, ext_b = batch.split(0.5)
    report = audit_shots_fwht(audit_b.shots)
    ext = ToeplitzFFTExtractor(security_epsilon=2.0 ** -64).extract(
        ext_b.shots.reshape(-1), report.certified_entropy_rate
    )
    receipt = QuantumAuditReceipt.create(
        backend_name="aer_sim_refill",
        circuit_type="y_basis_qrng",
        num_qubits=6,
        num_audit_shots=audit_b.num_shots,
        num_extract_shots=ext_b.num_shots,
        audit_report=report,
        extraction=ext,
        audit_shots=audit_b.shots,
    )
    pool_path = tmp_path / "refill.qpool.json"
    save_verified_pool(ext.to_bytes()[:64], receipt, pool_path)

    refill_calls = {"count": 0}

    def fake_harvester():
        refill_calls["count"] += 1
        return ext.to_bytes()[64:320], receipt  # 256 fresh certified bytes

    cfg = RefillConfig(
        enabled=True,
        threshold_bytes=64,  # 64 - 32 (init) = 32 < 64 => triggers immediate background refill!
        custom_harvester=fake_harvester,
    )
    engine = QEaaSEngine(pool_path, state_dir=tmp_path / "state", refill_config=cfg)
    srv = create_qeaas_http_server(engine, host="127.0.0.1", port=0)
    srv.verbose_logging = False
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        # Wait briefly for background auto-refill thread to finish.
        for _ in range(50):
            if not engine.health_status()["auto_refill"]["in_progress"] and refill_calls["count"] >= 1:
                break
            time.sleep(0.02)

        assert refill_calls["count"] >= 1
        h = QEaaSClient(base_url).health()
        assert h["pool_remaining_bytes"] >= 256
        assert h["auto_refill"]["refill_count"] >= 1

        # Browser Accept: text/html gets the interactive HTML Dashboard!
        req_html = urllib.request.Request(f"{base_url}/", headers={"Accept": "text/html"})
        with urllib.request.urlopen(req_html) as resp:
            html = resp.read().decode("utf-8")
            assert "qrng-fwht" in html and "<html" in html

        client = QEaaSClient(base_url)
        ssh_res = client.keygen("ssh-ed25519", comment="web@test")
        assert ssh_res["fingerprint_sha256"].startswith("SHA256:")
        wg_res = client.keygen("wireguard")
        assert len(wg_res["public_key"]) == 44
        pp_res = client.keygen("passphrase", words=16)
        assert pp_res["entropy_bits"] == 128

        dp_lap = client.differential_privacy("laplace", value=500, sensitivity=1.0, epsilon=0.5, count=2)
        assert len(dp_lap["results"]) == 2
        dp_gau = client.differential_privacy("gaussian", value=500, sensitivity=1.0, epsilon=0.5, delta=1e-5)
        assert dp_gau["sigma"] > 0

        # Manual refill API works synchronously when wait=True
        rf = client.trigger_refill(wait=True)
        assert rf["started"] is True
        assert rf["refill_count"] >= 2

        # Ledger chain (including init + auto_refill + manual_refill) must verify cleanly!
        ledger = client.ledger()
        assert ledger["chain_verified"] is True
        ok, errs = verify_ledger_chain(ledger["entries"], ledger["attestation_ed25519_public_key_b64"])
        assert ok and not errs
    finally:
        srv.shutdown()
        srv.server_close()


def test_cli_install_service_macos_and_linux(tmp_path) -> None:
    """`qrng install-service` emits valid macOS LaunchAgent plist and Linux systemd unit files."""
    import xml.etree.ElementTree as ET
    from qrng_fwht.cli import main as cli_main

    plist_out = tmp_path / "com.qrng-fwht.daemon.plist"
    assert cli_main(["install-service", "--platform", "macos", "--auto-refill", "--out", str(plist_out)]) == 0
    ET.fromstring(plist_out.read_text(encoding="utf-8"))  # valid XML
    assert "--auto-refill" in plist_out.read_text(encoding="utf-8")

    unit_out = tmp_path / "qrng-fwht.service"
    assert cli_main(["install-service", "--platform", "linux", "--out", str(unit_out)]) == 0
    txt = unit_out.read_text(encoding="utf-8")
    assert "[Unit]" in txt and "ExecStart=" in txt


def test_audited_rsa_ml_kem_and_crypto_attack_lab(tmp_path) -> None:
    """Audited RSA-2048 passes RSA-PSS roundtrip, ML-KEM-768 CBD_2 matches FIPS 203, and GCD attack lab works."""
    from qrng_fwht.crypto_lab import (
        generate_audited_rsa_keypair,
        generate_ml_kem_seed_bundle,
        run_ml_kem_cbd_bias_audit,
        run_rsa_batch_gcd_attack_demo,
    )
    from qrng_fwht.csprng import QuantumCSPRNG

    rng = QuantumCSPRNG(b"Q" * 32, mix_os_entropy=False)

    # 1. Real quantum-seeded RSA-2048 keypair + RSA-PSS SHA-256 sign/verify roundtrip + file export
    rsa_bundle = generate_audited_rsa_keypair(rng, key_size=2048)
    assert rsa_bundle.verify_sign_roundtrip() is True
    assert rsa_bundle.modulus_sha256.startswith("SHA256:")
    assert rsa_bundle.receipt["details"]["fips_186_5_prime_separation_ok"] is True
    priv_p, pub_p, rec_p = rsa_bundle.save(tmp_path / "test_rsa2048")
    assert priv_p.exists() and pub_p.exists() and rec_p.exists()

    # 2. NIST FIPS 203 ML-KEM-768 seed pair (d, z)
    mlk = generate_ml_kem_seed_bundle(rng, param_set=768)
    assert len(bytes.fromhex(mlk.seed_d_hex)) == 32
    assert len(bytes.fromhex(mlk.seed_z_hex)) == 32
    assert all(-2 <= c <= 2 for c in mlk.sample_error_poly_preview)

    # 3. RSA Batch-GCD attack cracks unaudited low-entropy fleet, 0% on qrng-fwht
    gcd_res = run_rsa_batch_gcd_attack_demo(rng, num_keys=24, prime_bits=96)
    assert gcd_res["unaudited_low_entropy_rng"]["keys_compromised"] > 0
    assert gcd_res["unaudited_low_entropy_rng"]["sample_live_crack"]["decrypted_plaintext"] == "SECRET_KEY_STOLEN"
    assert gcd_res["qrng_fwht_audited_rng"]["keys_compromised"] == 0

    # 4. ML-KEM CBD_2 bias audit fails raw biased QPU stream and passes qrng-fwht stream
    cbd_res = run_ml_kem_cbd_bias_audit(rng, num_coefficients=4096, eta=2, raw_qubit_bias_p1=0.646)
    assert cbd_res["unaudited_biased_qpu_stream"]["passes_fips203_distribution_check"] is False
    assert cbd_res["unaudited_biased_qpu_stream"]["mean"] > 0.2
    assert cbd_res["qrng_fwht_audited_stream"]["passes_fips203_distribution_check"] is True
    assert abs(cbd_res["qrng_fwht_audited_stream"]["mean"]) < 0.08


def test_wide_chip_partitioned_fwht_multi_round_and_budget(tmp_path) -> None:
    """Wide-chip partitioned FWHT audits 24 qubits x 2 rounds, catches cross-block crosstalk, and CLI budget works."""
    from qrng_fwht.cli import main as cli_main
    from qrng_fwht.wide_harvest import (
        audit_and_extract_wide_shots,
        build_multi_round_y_basis_circuit,
        estimate_ibm_qpu_budget,
    )

    # 1. Multi-round circuit produces num_qubits * rounds classical bits per shot
    qc = build_multi_round_y_basis_circuit(num_qubits=6, rounds=2)
    assert qc.num_qubits == 6 and qc.num_clbits == 12
    batch = sample_aer(qc, num_shots=2048, noise_model=None, seed_simulator=77)
    wide_clean = audit_and_extract_wide_shots(
        batch.shots,
        num_qubits=6,
        rounds=2,
        block_size=3,
        audit_fraction=0.25,
    )
    assert len(wide_clean.blocks) == 2
    assert wide_clean.health_report.passed is True
    assert wide_clean.cross_block_flagged_pairs == 0
    assert wide_clean.extraction.extracted_bits_produced > 12_000

    # 2. Cross-block pairwise crosstalk injection across 24 qubits (3 x 8-qubit subsets) is detected & penalized!
    rng_np = np.random.default_rng(101)
    shots_24 = rng_np.integers(0, 2, size=(6000, 24), dtype=np.uint8)
    # Inject strong cross-block correlation between q[0] (block 0) and q[15] (block 1): agree 80% of the time
    flip = rng_np.random(6000) < 0.20
    shots_24[:, 15] = shots_24[:, 0] ^ flip.astype(np.uint8)
    wide_xtalk = audit_and_extract_wide_shots(
        shots_24,
        num_qubits=24,
        rounds=1,
        block_size=8,
        audit_fraction=0.3,
    )
    assert len(wide_xtalk.blocks) == 3
    assert wide_xtalk.cross_block_flagged_pairs >= 1
    assert wide_xtalk.cross_block_max_abs_corr > 0.45
    assert wide_xtalk.cross_block_entropy_penalty_per_bit > 0.0

    # 3. CLI `qrng harvest --sim --wide --rounds 2` + `qrng budget`
    out_pool = tmp_path / "wide.qpool.json"
    assert cli_main(["harvest", "--sim", "--wide", "--qubits", "8", "--rounds", "2", "--shots", "2048", "--audit-fraction", "0.25", "--out", str(out_pool)]) == 0
    assert out_pool.exists()
    est = estimate_ibm_qpu_budget(qpu_minutes=10.0, num_qubits=120, rounds=3, shots_per_job=100_000)
    assert est["total_certified_megabytes"] > 20.0
    assert cli_main(["budget", "--minutes", "10"]) == 0


def test_security_cors_default_closed_and_refilled_pool_receipt_verification(tmp_path) -> None:
    """Default server omits wildcard CORS, and refilled unconsumed pools verify cleanly."""
    import threading
    import urllib.request

    from qrng_fwht.csprng import QuantumAuditReceipt, append_pool_bytes_atomic, save_verified_pool
    from qrng_fwht.server import QEaaSEngine, create_qeaas_http_server

    qc = build_y_basis_qrng_circuit(num_qubits=6)
    batch = sample_aer(qc, num_shots=2048, noise_model=None, seed_simulator=55)
    ab, eb = batch.split(0.5)
    rep = audit_shots_fwht(ab.shots)
    ext = ToeplitzFFTExtractor(security_epsilon=2.0 ** -64).extract(eb.shots.reshape(-1), rep.certified_entropy_rate)
    receipt = QuantumAuditReceipt.create(
        backend_name="aer_sim_cors",
        circuit_type="y_basis_qrng",
        num_qubits=6,
        num_audit_shots=ab.num_shots,
        num_extract_shots=eb.num_shots,
        audit_report=rep,
        extraction=ext,
        audit_shots=ab.shots,
    )
    pool_path = tmp_path / "appended.qpool.json"
    b = ext.to_bytes()
    save_verified_pool(b, receipt, pool_path)
    updated_payload = append_pool_bytes_atomic(pool_path, b, receipt)
    assert updated_payload.get("bytes_consumed", 0) == 0
    assert receipt.verify(pool_file_payload=updated_payload).ok is True

    engine = QEaaSEngine(pool_path, state_dir=tmp_path / "state")
    srv = create_qeaas_http_server(engine, host="127.0.0.1", port=0)
    srv.verbose_logging = False
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/health") as resp:
            assert resp.headers.get("Access-Control-Allow-Origin") is None
            assert resp.headers.get("X-Content-Type-Options") == "nosniff"
            assert resp.headers.get("X-Frame-Options") == "DENY"
            assert resp.headers.get("Referrer-Policy") == "no-referrer"

        # Anti-DoS / validation guards
        with pytest.raises(ValueError, match="256 bits"):
            engine.generate_ints(0, 1 << 300, count=1)
        with pytest.raises(ValueError, match="finite"):
            engine.dp_api("laplace", {"value": float("nan"), "sensitivity": 1.0, "epsilon": 1.0})
        with pytest.raises(ValueError, match="between 16 and 1024"):
            engine.keygen_api("aes256", {"bytes": 999_999})
        with pytest.raises(ValueError, match="between 8 and 64"):
            engine.keygen_api("passphrase", {"words": 500})
    finally:
        srv.shutdown()
        srv.server_close()

    # Cross-thread / file-locked atomic pool pops must NEVER return identical quantum slices
    from concurrent.futures import ThreadPoolExecutor
    from qrng_fwht.csprng import consume_pool_bytes_atomic

    with ThreadPoolExecutor(max_workers=6) as ex:
        slices = list(ex.map(lambda _: consume_pool_bytes_atomic(pool_path, 32)[0], range(12)))
    assert len(set(slices)) == 12





