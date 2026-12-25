"""Tests for Quantization Integrity & Tampering Verifier."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tests.conftest import write_safetensors_file
from weights_gate.domain.models import QuantizationSpec, Severity
from weights_gate.infrastructure.quant_verifier import QuantizationIntegrityVerifier


def _symmetric_per_channel_quantize(
    weights: dict[str, np.ndarray],
    bits: int,
    store_as_int8: bool = False,
) -> dict[str, np.ndarray]:
    qmax = (1 << (bits - 1)) - 1
    out: dict[str, np.ndarray] = {}
    for name, w in weights.items():
        scale = np.max(np.abs(w), axis=1, keepdims=True) / float(qmax)
        scale = np.where(scale > 1e-12, scale, 1.0)
        q = np.clip(np.round(w / scale), -qmax, qmax)
        if store_as_int8 and bits == 8:
            out[name] = q.astype(np.int8)
            out[f"{name}.scale"] = scale.astype(np.float32)
        else:
            out[name] = (q * scale).astype(np.float32)
    return out


def test_benign_int8_quantization_passes_integrity_check(tmp_path: Path) -> None:
    rng = np.random.default_rng(303)
    ref_weights = {
        "layers.0.q_proj.weight": rng.normal(0.0, 0.05, size=(64, 64)).astype(np.float32),
        "layers.0.k_proj.weight": rng.normal(0.0, 0.05, size=(64, 64)).astype(np.float32),
    }
    quant_weights = _symmetric_per_channel_quantize(ref_weights, bits=8, store_as_int8=True)

    ref_path = write_safetensors_file(tmp_path / "ref_fp32.safetensors", ref_weights)
    q_path = write_safetensors_file(tmp_path / "quant_int8.safetensors", quant_weights)

    report = QuantizationIntegrityVerifier().verify(
        str(ref_path),
        str(q_path),
        spec=QuantizationSpec(scheme="INT8", bits=8, symmetric=True),
    )

    assert report.passed is True
    assert report.flagged_layer_count == 0
    assert report.min_snr_db > 35.0
    assert report.min_cosine_similarity > 0.999


def test_benign_int4_quantization_passes_4bit_envelope(tmp_path: Path) -> None:
    rng = np.random.default_rng(404)
    ref_weights = {
        "layers.0.mlp.weight": rng.normal(0.0, 0.04, size=(48, 64)).astype(np.float32),
    }
    quant_weights = _symmetric_per_channel_quantize(ref_weights, bits=4, store_as_int8=False)

    ref_path = write_safetensors_file(tmp_path / "ref_fp32.safetensors", ref_weights)
    q_path = write_safetensors_file(tmp_path / "quant_int4.safetensors", quant_weights)

    report = QuantizationIntegrityVerifier().verify(
        str(ref_path),
        str(q_path),
        spec=QuantizationSpec(scheme="AWQ", bits=4, group_size=128),
    )

    assert report.passed is True
    assert report.min_snr_db >= 14.0
    assert report.min_cosine_similarity >= 0.98


def test_detects_weight_tampering_disguised_as_quantization_noise(tmp_path: Path) -> None:
    rng = np.random.default_rng(505)
    ref_weights = {
        "layers.0.q_proj.weight": rng.normal(0.0, 0.05, size=(64, 64)).astype(np.float32),
        "layers.0.v_proj.weight": rng.normal(0.0, 0.05, size=(64, 64)).astype(np.float32),
    }
    quant_weights = _symmetric_per_channel_quantize(ref_weights, bits=8, store_as_int8=True)
    # Tamper with only 4 weights in a single channel: subtle overall cosine, massive localized residual spike!
    quant_weights["layers.0.q_proj.weight"][11, 0:4] = np.array([127, -127, 127, -127], dtype=np.int8)

    ref_path = write_safetensors_file(tmp_path / "ref_fp32.safetensors", ref_weights)
    q_path = write_safetensors_file(tmp_path / "tampered_int8.safetensors", quant_weights)

    report = QuantizationIntegrityVerifier().verify(
        str(ref_path),
        str(q_path),
        spec=QuantizationSpec(scheme="INT8", bits=8),
    )

    assert report.passed is False
    assert report.flagged_layer_count == 1
    flagged = [m for m in report.layers if m.tampering_suspected][0]
    assert flagged.tensor_name == "layers.0.q_proj.weight"
    assert flagged.tail_outlier_zscore > 8.5
    assert any(f.severity == Severity.CRITICAL and f.rule_id == "QUANT-010" for f in report.findings)
