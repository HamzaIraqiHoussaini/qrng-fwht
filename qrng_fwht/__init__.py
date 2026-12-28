"""Quantum True Random Number Generator with FWHT Crosstalk Audit and FFT Toeplitz Extraction."""

from .csprng import (
    QuantumAuditReceipt,
    QuantumCSPRNG,
    ReceiptVerificationResult,
    consume_pool_bytes_atomic,
    save_verified_pool,
)
from .fwht_audit import ConnectedCumulantStats, FWHTAuditReport, audit_shots_fwht, fwht
from .quantum_random import QuantumPoolExhaustedError, QuantumRandom
from .quantum_source import (
    PorterThomasAnalysis,
    QuantumShotBatch,
    build_crosstalk_noise_model,
    build_rcs_circuit,
    build_y_basis_qrng_circuit,
    compute_porter_thomas_xeb,
    sample_aer,
    sample_ibm_hardware,
)
from .toeplitz_fft import ExtractionResult, ToeplitzFFTExtractor

__all__ = [
    "ConnectedCumulantStats",
    "ExtractionResult",
    "FWHTAuditReport",
    "PorterThomasAnalysis",
    "QuantumAuditReceipt",
    "QuantumCSPRNG",
    "QuantumPoolExhaustedError",
    "QuantumRandom",
    "QuantumShotBatch",
    "ReceiptVerificationResult",
    "ToeplitzFFTExtractor",
    "audit_shots_fwht",
    "build_crosstalk_noise_model",
    "build_rcs_circuit",
    "build_y_basis_qrng_circuit",
    "compute_porter_thomas_xeb",
    "consume_pool_bytes_atomic",
    "fwht",
    "sample_aer",
    "sample_ibm_hardware",
    "save_verified_pool",
]
