"""Chip-Wide Parallel Walsh-Hadamard Weight-3 Crosstalk Spectroscopy & Active Spectator Stress.

Automatically tiles any IBM heavy-hex quantum processor with disjoint 5-qubit T-junction probes:
    a --- b --- c      Target triple wrapped in the 4-frame Walsh-Hadamard W3 filter
          |
          s1 --- s2    Adjacent spectator coupler (quiet |00> vs. active |++> + CZ stress)

All K disjoint tiles execute simultaneously in one batched SamplerV2 job with zero SWAP overhead,
measuring:
  1. Unfiltered CZ-echo Stark shifts across the chip,
  2. Native quiet-spectator irreducible connected cumulants kappa_3(a, b, c),
  3. Active-spectator-driven dynamic weight-3 crosstalk Delta_kappa_3 = kappa_3^active - kappa_3^quiet,
  4. Per-location in-situ W3 coherent visibility V_t and calibrated milliradian upper bounds.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
from qiskit import QuantumCircuit

from .fwht_audit import fwht
from .quantum_source import _apply_zz_rotation, _apply_zzz_rotation

# 4-frame Walsh-Hadamard Weight-3 Filter on a local triple (0, 1, 2):
#   Weight-1 Z_0, Z_1, Z_2            -> signs sum to 0 (cancelled)
#   Weight-2 Z_0Z_1, Z_1Z_2, Z_0Z_2   -> signs sum to 0 (cancelled)
#   Weight-3 Z_0Z_1Z_2                -> signs are (+1, +1, +1, +1) -> amplified 4x!
TRIPLE_WALSH_W3_FRAMES: tuple[tuple[int, ...], ...] = (
    (),
    (0, 1),
    (1, 2),
    (0, 2),
)


@dataclass
class TJunctionTile:
    """One 5-qubit heavy-hex T-junction probe: target chain (a-b-c) + spectator branch (b-s1-s2)."""

    tile_id: int
    a: int
    b: int  # degree-3 hub
    c: int
    s1: int  # adjacent to hub b
    s2: int  # coupled to s1
    mean_cz_error: float
    mean_readout_error: float

    @property
    def all_qubits(self) -> list[int]:
        return [self.a, self.b, self.c, self.s1, self.s2]

    @property
    def triple_qubits(self) -> tuple[int, int, int]:
        return (self.a, self.b, self.c)

    @property
    def spectator_qubits(self) -> tuple[int, int]:
        return (self.s1, self.s2)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build_undirected_adj(backend: Any) -> dict[int, set[int]]:
    adj: dict[int, set[int]] = defaultdict(set)
    for u, v in backend.coupling_map.get_edges():
        adj[int(u)].add(int(v))
        adj[int(v)].add(int(u))
    return adj


def _safe_cz_error(target: Any, u: int, v: int) -> float:
    for gate_name in ("cz", "ecr", "cx"):
        if gate_name in target.operation_names:
            for pair in ((u, v), (v, u)):
                props = target[gate_name].get(pair)
                if props is not None and props.error is not None:
                    return float(props.error)
    return 0.01


def _safe_readout_error(target: Any, q: int) -> float:
    if "measure" in target.operation_names:
        props = target["measure"].get((q,))
        if props is not None and props.error is not None:
            return float(props.error)
    return 0.02


def discover_disjoint_t_junction_tiles(
    backend: Any,
    *,
    max_tiles: int = 8,
    min_hop_separation: int = 1,
) -> list[TJunctionTile]:
    """Find up to `max_tiles` highest-fidelity disjoint 5-qubit T-junction tiles on a backend.

    Every tile consists of:
      - a degree-3 hub `b` with 3 distinct neighbors `a`, `c`, `s1`
      - a 5th qubit `s2` adjacent to `s1` (not in `{a, b, c}`)
    so `(a, b, c)` is a contiguous 3-qubit chain and `(s1, s2)` is an immediately adjacent
    spectator coupler that can execute CZ gates in parallel with `(a, b)` and `(b, c)`.
    """
    adj = _build_undirected_adj(backend)
    target = backend.target

    candidates: list[tuple[float, int, int, int, int, int, float, float]] = []
    for b, nbrs in sorted(adj.items()):
        if len(nbrs) < 3:
            continue
        nbr_list = sorted(nbrs)
        # Try each choice of spectator root s1 among neighbors of b.
        for s1 in nbr_list:
            remaining = [q for q in nbr_list if q != s1]
            if len(remaining) < 2:
                continue
            a, c = remaining[0], remaining[1]
            s2_options = [q for q in sorted(adj[s1]) if q not in (a, b, c, s1)]
            for s2 in s2_options:
                cz_errs = [
                    _safe_cz_error(target, a, b),
                    _safe_cz_error(target, b, c),
                    _safe_cz_error(target, s1, s2),
                ]
                ro_errs = [
                    _safe_readout_error(target, a),
                    _safe_readout_error(target, b),
                    _safe_readout_error(target, c),
                ]
                mean_cz = float(np.mean(cz_errs))
                mean_ro = float(np.mean(ro_errs))
                # Penalize any faulty/offline link heavily.
                if max(cz_errs) >= 0.5 or max(ro_errs) >= 0.35:
                    continue
                score = mean_cz * 3.0 + mean_ro
                candidates.append((score, a, b, c, s1, s2, mean_cz, mean_ro))

    candidates.sort(key=lambda t: t[0])

    selected: list[TJunctionTile] = []
    blocked: set[int] = set()

    for _, a, b, c, s1, s2, mean_cz, mean_ro in candidates:
        tile_nodes = {a, b, c, s1, s2}
        if tile_nodes & blocked:
            continue
        selected.append(
            TJunctionTile(
                tile_id=len(selected),
                a=a,
                b=b,
                c=c,
                s1=s1,
                s2=s2,
                mean_cz_error=mean_cz,
                mean_readout_error=mean_ro,
            )
        )
        # Mark tile qubits + optional hop buffer as blocked so tiles are spatially isolated.
        frontier = set(tile_nodes)
        blocked |= frontier
        for _ in range(min_hop_separation):
            nxt: set[int] = set()
            for node in frontier:
                nxt |= adj[node]
            blocked |= nxt
            frontier = nxt

        if len(selected) >= max_tiles:
            break

    return selected


def snapshot_backend_calibration(backend: Any, qubits: Sequence[int]) -> dict[str, Any]:
    """Capture a reproducible JSON-serializable calibration snapshot for the probed qubits."""
    target = backend.target
    q_set = sorted({int(q) for q in qubits})
    qubit_info: dict[str, dict[str, Any]] = {}
    for q in q_set:
        qp = target.qubit_properties[q] if target.qubit_properties else None
        qubit_info[str(q)] = {
            "t1_us": None if (qp is None or qp.t1 is None) else float(qp.t1 * 1e6),
            "t2_us": None if (qp is None or qp.t2 is None) else float(qp.t2 * 1e6),
            "frequency_ghz": None if (qp is None or qp.frequency is None) else float(qp.frequency / 1e9),
            "readout_error": _safe_readout_error(target, q),
        }

    edge_cz_errors: dict[str, float] = {}
    q_lookup = set(q_set)
    for u, v in backend.coupling_map.get_edges():
        if u in q_lookup and v in q_lookup and u < v:
            edge_cz_errors[f"{u}-{v}"] = _safe_cz_error(target, u, v)

    props = backend.properties()
    last_update = str(props.last_update_date) if props is not None else None

    return {
        "backend_name": backend.name,
        "num_qubits_total": int(backend.num_qubits),
        "last_calibration_update": last_update,
        "probed_qubits": qubit_info,
        "probed_edge_cz_errors": edge_cz_errors,
    }


def build_parallel_w3_spectroscopy_circuits(
    num_tiles: int,
    *,
    cz_echo_repeats: int = 2,
    spectator_cz_per_block: int = 8,
    cal_theta_per_block: float = 0.045,
    injected_z_per_block: float = 0.0,
    injected_zz_per_block: float = 0.0,
    measure: bool = True,
) -> dict[str, QuantumCircuit]:
    """Build the 4 matched parallel 5*K-qubit spectroscopy circuits.

    Logical qubit indexing for tile t in [0, K-1]:
      5*t + 0 -> a
      5*t + 1 -> b (hub)
      5*t + 2 -> c
      5*t + 3 -> s1 (spectator adjacent to hub b)
      5*t + 4 -> s2 (spectator partner)

    Only the 3*K target triple qubits `(a, b, c)` are measured (classical bits `3*t + 0..2`),
    yielding exact 8-state distributions per tile with zero exponential shot blowup.
    """
    n_qubits = 5 * num_tiles
    n_clbits = 3 * num_tiles if measure else 0

    def _build_one(
        name: str,
        *,
        filtered: bool,
        active_spectator: bool,
        calibrate_zzz: bool,
    ) -> QuantumCircuit:
        qc = QuantumCircuit(n_qubits, n_clbits, name=name)

        # Prepare |+> on all target triples; if active_spectator, also prepare |++> on spectators
        # so spectator qubits populate |1> and actively entangle during CZ stress pulses.
        for t in range(num_tiles):
            base = 5 * t
            qc.h(base + 0)
            qc.h(base + 1)
            qc.h(base + 2)
            if active_spectator:
                qc.h(base + 3)
                qc.h(base + 4)
        qc.barrier()

        frames = TRIPLE_WALSH_W3_FRAMES if filtered else ((), (), (), ())
        for frame in frames:
            if frame:
                for t in range(num_tiles):
                    base = 5 * t
                    for offset in frame:
                        qc.x(base + offset)
                qc.barrier()

            # Target triple CZ echo: `cz_echo_repeats` pairs of (CZ(a,b)^2, CZ(b,c)^2).
            # In active_spectator mode, hammer CZ(s1, s2) in parallel during every CZ layer!
            spec_remaining = spectator_cz_per_block if active_spectator else 0
            for _ in range(cz_echo_repeats):
                # Layer 1: CZ(a, b) + parallel spectator CZ(s1, s2)
                for _pair in range(2):
                    for t in range(num_tiles):
                        base = 5 * t
                        qc.cz(base + 0, base + 1)
                        if spec_remaining > 0:
                            qc.cz(base + 3, base + 4)
                    if spec_remaining > 0:
                        spec_remaining -= 1
                    qc.barrier()

                # Layer 2: CZ(b, c) + parallel spectator CZ(s1, s2)
                for _pair in range(2):
                    for t in range(num_tiles):
                        base = 5 * t
                        qc.cz(base + 1, base + 2)
                        if spec_remaining > 0:
                            qc.cz(base + 3, base + 4)
                    if spec_remaining > 0:
                        spec_remaining -= 1
                    qc.barrier()

            # Any leftover spectator CZs (always kept even so ideal spectator state is preserved).
            while spec_remaining > 0:
                for t in range(num_tiles):
                    base = 5 * t
                    qc.cz(base + 3, base + 4)
                spec_remaining -= 1
                qc.barrier()

            # Optional test/calibration coherent interactions (zero in native hardware runs).
            if injected_z_per_block != 0.0:
                for t in range(num_tiles):
                    base = 5 * t
                    qc.rz(injected_z_per_block, base + 0)
                    qc.rz(-0.8 * injected_z_per_block, base + 1)
                    qc.rz(1.1 * injected_z_per_block, base + 2)
            if injected_zz_per_block != 0.0:
                for t in range(num_tiles):
                    base = 5 * t
                    _apply_zz_rotation(qc, base + 0, base + 1, injected_zz_per_block)
                    _apply_zz_rotation(qc, base + 1, base + 2, -0.9 * injected_zz_per_block)
            if calibrate_zzz:
                for t in range(num_tiles):
                    base = 5 * t
                    _apply_zzz_rotation(qc, base + 0, base + 1, base + 2, cal_theta_per_block)

            if frame:
                qc.barrier()
                for t in range(num_tiles):
                    base = 5 * t
                    for offset in frame:
                        qc.x(base + offset)
            qc.barrier()

        # Rotate all target triples into the phase-sensitive Y basis and measure.
        for t in range(num_tiles):
            base = 5 * t
            qc.sdg(base + 0)
            qc.sdg(base + 1)
            qc.sdg(base + 2)
            qc.h(base + 0)
            qc.h(base + 1)
            qc.h(base + 2)
            if measure:
                qc.measure(base + 0, 3 * t + 0)
                qc.measure(base + 1, 3 * t + 1)
                qc.measure(base + 2, 3 * t + 2)

        return qc

    return {
        "plain_echo": _build_one("plain_echo", filtered=False, active_spectator=False, calibrate_zzz=False),
        "walsh_w3_quiet": _build_one("walsh_w3_quiet", filtered=True, active_spectator=False, calibrate_zzz=False),
        "walsh_w3_active_spectator": _build_one(
            "walsh_w3_active_spectator", filtered=True, active_spectator=True, calibrate_zzz=False
        ),
        "walsh_w3_cal_all_tiles": _build_one(
            "walsh_w3_cal_all_tiles", filtered=True, active_spectator=False, calibrate_zzz=True
        ),
    }


def _tile_walsh_and_cumulants(tile_shots: np.ndarray) -> dict[str, Any]:
    """Compute exact 3-qubit FWHT moments and connected cumulants (kappa_2, kappa_3) on one tile."""
    m = int(tile_shots.shape[0])
    idx = (
        tile_shots[:, 0].astype(np.int64)
        | (tile_shots[:, 1].astype(np.int64) << 1)
        | (tile_shots[:, 2].astype(np.int64) << 2)
    )
    probs = np.bincount(idx, minlength=8).astype(np.float64) / float(m)
    c = fwht(probs)

    m0, m1, m2 = float(c[1]), float(c[2]), float(c[4])
    m01, m02, m12 = float(c[3]), float(c[5]), float(c[6])
    m012 = float(c[7])

    k2_01 = m01 - m0 * m1
    k2_02 = m02 - m0 * m2
    k2_12 = m12 - m1 * m2
    k3 = m012 - m0 * m12 - m1 * m02 - m2 * m01 + 2.0 * m0 * m1 * m2

    var_k3 = max((1.0 - m0 * m0) * (1.0 - m1 * m1) * (1.0 - m2 * m2), 1e-6) / float(m)
    se_k3 = math.sqrt(var_k3)

    w1_energy_raw = m0 * m0 + m1 * m1 + m2 * m2
    w1_energy_unbiased = max(0.0, (m * w1_energy_raw - 3.0) / max(m - 1, 1))
    h2_unbiased = -math.log2(max((m * float(np.sum(probs * probs)) - 1.0) / max(m - 1, 1), 1.0 / 8.0))

    return {
        "w1": [m0, m1, m2],
        "w1_max_abs": float(max(abs(m0), abs(m1), abs(m2))),
        "w1_energy_unbiased": float(w1_energy_unbiased),
        "k2": [k2_01, k2_02, k2_12],
        "k2_max_abs": float(max(abs(k2_01), abs(k2_02), abs(k2_12))),
        "k3": float(k3),
        "k3_se": float(se_k3),
        "k3_z": float(abs(k3) / se_k3),
        "h2_unbiased": float(h2_unbiased),
    }


def analyze_chip_wide_spectroscopy(
    shots_by_circuit: dict[str, np.ndarray],
    tiles: Sequence[TJunctionTile],
    *,
    cal_theta_per_block: float = 0.045,
    cz_layers_per_block: int = 4,
) -> dict[str, Any]:
    """Analyze all K tiles across plain, quiet-W3, active-spectator-W3, and calibrated-W3 circuits."""
    ideal_cal_k3 = math.sin(4.0 * cal_theta_per_block)
    per_tile: list[dict[str, Any]] = []

    for t, tile in enumerate(tiles):
        sl = slice(3 * t, 3 * t + 3)
        st_plain = _tile_walsh_and_cumulants(shots_by_circuit["plain_echo"][:, sl])
        st_quiet = _tile_walsh_and_cumulants(shots_by_circuit["walsh_w3_quiet"][:, sl])
        st_active = _tile_walsh_and_cumulants(shots_by_circuit["walsh_w3_active_spectator"][:, sl])
        st_cal = _tile_walsh_and_cumulants(shots_by_circuit["walsh_w3_cal_all_tiles"][:, sl])

        # Differential spectator-induced weight-3 crosstalk shift:
        delta_k3 = st_active["k3"] - st_quiet["k3"]
        se_delta = math.sqrt(st_active["k3_se"] ** 2 + st_quiet["k3_se"] ** 2)
        z_delta = abs(delta_k3) / se_delta

        # Local in-situ visibility V_t from calibrated ZZZ injection on this exact tile:
        measured_cal_delta = abs(st_cal["k3"] - st_quiet["k3"])
        visibility = measured_cal_delta / ideal_cal_k3 if ideal_cal_k3 > 0 else 0.0

        # 95% (2-sigma) upper bound on |theta_ZZZ| in milliradians per CZ layer:
        denom = max(4.0 * visibility, 1e-6)
        quiet_bound_mrad = (abs(st_quiet["k3"]) + 2.0 * st_quiet["k3_se"]) / denom / cz_layers_per_block * 1000.0
        active_bound_mrad = (abs(st_active["k3"]) + 2.0 * st_active["k3_se"]) / denom / cz_layers_per_block * 1000.0

        w1_suppression = (
            st_plain["w1_energy_unbiased"] / max(st_quiet["w1_energy_unbiased"], 1e-6)
        )

        per_tile.append(
            {
                "tile": tile.to_dict(),
                "plain": st_plain,
                "quiet": st_quiet,
                "active": st_active,
                "calibrated": st_cal,
                "w1_energy_suppression_x": float(w1_suppression),
                "spectator_delta_k3": float(delta_k3),
                "spectator_delta_z": float(z_delta),
                "in_situ_visibility": float(visibility),
                "quiet_95pct_bound_mrad_per_cz_layer": float(quiet_bound_mrad),
                "active_95pct_bound_mrad_per_cz_layer": float(active_bound_mrad),
            }
        )

    # Chip-wide summary statistics across all K tiles (Bonferroni threshold for K tiles at alpha=0.01):
    k_tiles = len(per_tile)
    z_bonf = math.sqrt(2.0 * math.log(2.0 * max(k_tiles, 1) / 0.01))
    summary = {
        "num_tiles": k_tiles,
        "num_parallel_qubits": 5 * k_tiles,
        "bonferroni_z_threshold_alpha_0p01": float(z_bonf),
        "median_w1_plain_max_abs": float(np.median([r["plain"]["w1_max_abs"] for r in per_tile])),
        "median_w1_quiet_max_abs": float(np.median([r["quiet"]["w1_max_abs"] for r in per_tile])),
        "median_w1_energy_suppression_x": float(np.median([r["w1_energy_suppression_x"] for r in per_tile])),
        "mean_in_situ_visibility": float(np.mean([r["in_situ_visibility"] for r in per_tile])),
        "min_in_situ_visibility": float(np.min([r["in_situ_visibility"] for r in per_tile])),
        "max_in_situ_visibility": float(np.max([r["in_situ_visibility"] for r in per_tile])),
        "max_abs_k3_quiet": float(np.max([abs(r["quiet"]["k3"]) for r in per_tile])),
        "max_z_k3_quiet": float(np.max([r["quiet"]["k3_z"] for r in per_tile])),
        "num_sig_k3_quiet": int(sum(r["quiet"]["k3_z"] > z_bonf for r in per_tile)),
        "max_abs_k3_active": float(np.max([abs(r["active"]["k3"]) for r in per_tile])),
        "max_z_k3_active": float(np.max([r["active"]["k3_z"] for r in per_tile])),
        "num_sig_k3_active": int(sum(r["active"]["k3_z"] > z_bonf for r in per_tile)),
        "max_abs_spectator_delta_k3": float(np.max([abs(r["spectator_delta_k3"]) for r in per_tile])),
        "max_z_spectator_delta_k3": float(np.max([r["spectator_delta_z"] for r in per_tile])),
        "num_sig_spectator_delta": int(sum(r["spectator_delta_z"] > z_bonf for r in per_tile)),
        "median_quiet_bound_mrad_per_cz_layer": float(
            np.median([r["quiet_95pct_bound_mrad_per_cz_layer"] for r in per_tile])
        ),
        "median_active_bound_mrad_per_cz_layer": float(
            np.median([r["active_95pct_bound_mrad_per_cz_layer"] for r in per_tile])
        ),
    }

    return {"summary": summary, "tiles": per_tile}
