"""Quantization Integrity & Tampering Verifier.

Compares FP32/FP16 reference weight checkpoints against quantized (INT8/INT4/FP8/AWQ/GPTQ
or simulated-quantized/dequantized) checkpoints to distinguish benign quantization drift
from targeted weight tampering disguised as quantization noise.

Metrics per tensor:
  - Per-channel SNR (dB) along output channel axis (worst-case min and median)
  - Global & per-channel cosine similarity
  - Max absolute delta and mean absolute delta
  - Robust MAD-based residual tail-outlier z-score & outlier fraction
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from weights_gate.domain.models import (
    Finding,
    QuantizationLayerMetrics,
    QuantizationReport,
    QuantizationSpec,
    Severity,
)
from weights_gate.domain.policies import QuantizationThresholds
from weights_gate.infrastructure.safetensors_scanner import load_safetensors_numpy


def _load_checkpoint(path: str) -> dict[str, np.ndarray]:
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix == ".safetensors":
        return load_safetensors_numpy(path)
    if suffix == ".npz":
        with np.load(file_path, allow_pickle=False) as archive:
            return {k: archive[k] for k in archive.files}
    raise ValueError(
        f"Unsupported checkpoint container '{file_path.suffix}'; use .safetensors or .npz."
    )


def _dequantize_if_scaled(
    name: str,
    quant_tensors: dict[str, np.ndarray],
) -> np.ndarray:
    arr = quant_tensors[name]
    if np.issubdtype(arr.dtype, np.integer):
        scale_key = f"{name}.scale"
        zp_key = f"{name}.zero_point"
        f_arr = arr.astype(np.float64)
        if zp_key in quant_tensors:
            zp = quant_tensors[zp_key].astype(np.float64)
            f_arr = f_arr - zp
        if scale_key in quant_tensors:
            scale = quant_tensors[scale_key].astype(np.float64)
            f_arr = f_arr * scale
        return f_arr
    return arr.astype(np.float64, copy=False)


def _per_channel_snr(ref: np.ndarray, quant: np.ndarray) -> tuple[float, float]:
    """Compute (min_channel_snr_db, median_channel_snr_db) across axis 0."""
    if ref.ndim == 1:
        r2 = ref.reshape(1, -1)
        q2 = quant.reshape(1, -1)
    else:
        r2 = ref.reshape(ref.shape[0], -1)
        q2 = quant.reshape(quant.shape[0], -1)

    sig_power = np.sum(r2 * r2, axis=1)
    noise_power = np.sum((r2 - q2) ** 2, axis=1)

    snrs: list[float] = []
    for sp, npow in zip(sig_power, noise_power):
        if sp <= 1e-18:
            snrs.append(120.0 if npow <= 1e-18 else 0.0)
        elif npow <= 1e-18:
            snrs.append(120.0)
        else:
            snrs.append(10.0 * math.log10(float(sp) / float(npow)))

    arr_snr = np.array(snrs, dtype=np.float64)
    return float(np.min(arr_snr)), float(np.median(arr_snr))


def _cosine_similarity(ref: np.ndarray, quant: np.ndarray) -> float:
    r = ref.ravel()
    q = quant.ravel()
    denom = float(np.linalg.norm(r) * np.linalg.norm(q))
    if denom <= 1e-18:
        return 1.0 if float(np.linalg.norm(r - q)) <= 1e-12 else 0.0
    return float(np.dot(r, q) / denom)


def _tail_outlier_stats(ref: np.ndarray, quant: np.ndarray) -> tuple[float, float]:
    """Compute robust MAD residual z-score and extreme tail fraction.

    Uniform quantization noise e ~ Uniform(-Delta/2, +Delta/2) has:
      MAD = Delta / 4  =>  robust_sigma = 1.4826 * Delta / 4 ~= 0.37065 * Delta
      max |e| <= Delta / 2  =>  robust z-score ~= 1.35 (well below 8.5 even per-channel).
    Targeted weight tampering injects localized residuals with robust z-score >> 10.
    """
    err = (ref - quant).ravel()
    if err.size == 0:
        return 0.0, 0.0

    # Normalize error by per-channel RMS if 2D+ so channels with different scales stay comparable.
    if ref.ndim >= 2:
        r2 = ref.reshape(ref.shape[0], -1)
        q2 = quant.reshape(quant.shape[0], -1)
        ch_scale = np.max(np.abs(r2), axis=1, keepdims=True)
        ch_scale = np.where(ch_scale > 1e-12, ch_scale, 1.0)
        norm_err = ((r2 - q2) / ch_scale).ravel()
    else:
        scale = float(np.max(np.abs(ref))) or 1.0
        norm_err = err / scale

    median = float(np.median(norm_err))
    abs_dev = np.abs(norm_err - median)
    mad = float(np.median(abs_dev))
    robust_sigma = mad * 1.4826
    if robust_sigma <= 1e-12:
        # Quantization error is near-zero everywhere; check if any sparse nonzero tamper exists.
        std = float(np.std(norm_err))
        max_dev = float(np.max(abs_dev))
        if max_dev <= 1e-9:
            return 0.0, 0.0
        z_max = max_dev / (std + 1e-12)
        return float(z_max), float(np.mean(abs_dev > 5.0 * (std + 1e-12)))

    z_scores = abs_dev / robust_sigma
    max_z = float(np.max(z_scores))
    outlier_fraction = float(np.mean(z_scores > 6.0))
    return max_z, outlier_fraction


class QuantizationIntegrityVerifier:
    """Implements QuantizationVerifierPort to catch weight tampering hidden as quantization drift."""

    def verify(
        self,
        reference_path: str,
        quantized_path: str,
        spec: QuantizationSpec,
        thresholds: QuantizationThresholds | None = None,
    ) -> QuantizationReport:
        cfg = thresholds or QuantizationThresholds.for_bits(spec.bits)
        ref_tensors = _load_checkpoint(reference_path)
        quant_tensors = _load_checkpoint(quantized_path)

        findings: list[Finding] = []
        layers: list[QuantizationLayerMetrics] = []

        # Ignore companion quantization metadata tensors (*.scale, *.zero_point) in key comparison.
        ref_keys = sorted(
            k for k in ref_tensors if not k.endswith((".scale", ".zero_point"))
        )
        quant_keys = sorted(
            k for k in quant_tensors if not k.endswith((".scale", ".zero_point"))
        )

        missing_in_quant = sorted(set(ref_keys) - set(quant_keys))
        extra_in_quant = sorted(set(quant_keys) - set(ref_keys))

        if missing_in_quant:
            findings.append(
                Finding(
                    rule_id="QUANT-001",
                    category="quantization_completeness",
                    severity=Severity.HIGH,
                    title=f"Missing {len(missing_in_quant)} tensor(s) in quantized checkpoint",
                    detail=f"Missing tensors: {', '.join(missing_in_quant[:10])}",
                    location=quantized_path,
                    remediation="Ensure quantized export preserves all reference weight tensors.",
                )
            )
        if extra_in_quant:
            findings.append(
                Finding(
                    rule_id="QUANT-002",
                    category="quantization_completeness",
                    severity=Severity.HIGH,
                    title=f"Unexpected extra {len(extra_in_quant)} tensor(s) in quantized checkpoint",
                    detail=f"Unexpected tensors: {', '.join(extra_in_quant[:10])}",
                    location=quantized_path,
                    remediation="Investigate unauthorized injected tensors in quantized checkpoint.",
                )
            )

        common_keys = sorted(set(ref_keys) & set(quant_keys))
        flagged_count = 0
        min_snr_overall = float("inf")
        min_cos_overall = 1.0
        max_delta_overall = 0.0

        for name in common_keys:
            ref_arr = ref_tensors[name].astype(np.float64, copy=False)
            quant_arr = _dequantize_if_scaled(name, quant_tensors)

            if ref_arr.shape != quant_arr.shape:
                flagged_count += 1
                findings.append(
                    Finding(
                        rule_id="QUANT-003",
                        category="quantization_structure",
                        severity=Severity.CRITICAL,
                        title=f"Tensor shape mismatch for '{name}'",
                        detail=f"Reference shape {ref_arr.shape} != quantized shape {quant_arr.shape}.",
                        location=f"{quantized_path}:{name}",
                        remediation="Reject structurally altered quantized checkpoint.",
                    )
                )
                continue

            if not np.all(np.isfinite(quant_arr)):
                flagged_count += 1
                findings.append(
                    Finding(
                        rule_id="QUANT-004",
                        category="quantization_corruption",
                        severity=Severity.CRITICAL,
                        title=f"Non-finite (NaN/Inf) values in quantized tensor '{name}'",
                        detail="Quantized checkpoint contains corrupted non-finite weights.",
                        location=f"{quantized_path}:{name}",
                        remediation="Block deployment and re-run quantization calibration.",
                    )
                )
                continue

            min_ch_snr, med_ch_snr = _per_channel_snr(ref_arr, quant_arr)
            cos_sim = _cosine_similarity(ref_arr, quant_arr)
            abs_delta = np.abs(ref_arr - quant_arr)
            max_abs = float(np.max(abs_delta))
            mean_abs = float(np.mean(abs_delta))
            tail_z, outlier_frac = _tail_outlier_stats(ref_arr, quant_arr)

            min_snr_overall = min(min_snr_overall, min_ch_snr)
            min_cos_overall = min(min_cos_overall, cos_sim)
            max_delta_overall = max(max_delta_overall, max_abs)

            reasons: list[str] = []
            if min_ch_snr < cfg.min_snr_db:
                reasons.append(f"min_channel_snr_db={min_ch_snr:.2f} < {cfg.min_snr_db:.2f}")
            if (med_ch_snr - min_ch_snr) > cfg.max_channel_snr_drop_db:
                reasons.append(
                    f"localized_channel_snr_drop={med_ch_snr - min_ch_snr:.2f} dB > "
                    f"{cfg.max_channel_snr_drop_db:.2f} dB (median={med_ch_snr:.2f}, min={min_ch_snr:.2f})"
                )
            if cos_sim < cfg.min_cosine_similarity:
                reasons.append(f"cosine_similarity={cos_sim:.6f} < {cfg.min_cosine_similarity:.6f}")
            if max_abs > cfg.max_abs_delta:
                reasons.append(f"max_abs_delta={max_abs:.5f} > {cfg.max_abs_delta:.5f}")
            if tail_z > cfg.max_tail_outlier_zscore:
                reasons.append(
                    f"tail_outlier_zscore={tail_z:.2f} > {cfg.max_tail_outlier_zscore:.2f} "
                    "(targeted residual spike inconsistent with uniform quantization noise)"
                )

            tampering = len(reasons) > 0
            if tampering:
                flagged_count += 1
                sev = (
                    Severity.CRITICAL
                    if (tail_z > cfg.max_tail_outlier_zscore or len(reasons) >= 2)
                    else Severity.HIGH
                )
                findings.append(
                    Finding(
                        rule_id="QUANT-010",
                        category="quantization_tampering",
                        severity=sev,
                        title=f"Quantization integrity / weight-tampering anomaly in '{name}'",
                        detail="; ".join(reasons),
                        location=f"{quantized_path}:{name}",
                        remediation="Quarantine quantized checkpoint; re-quantize from attested reference weights.",
                    )
                )

            layers.append(
                QuantizationLayerMetrics(
                    tensor_name=name,
                    shape=tuple(int(d) for d in ref_arr.shape),
                    snr_db=round(min_ch_snr, 3),
                    median_channel_snr_db=round(med_ch_snr, 3),
                    cosine_similarity=round(cos_sim, 6),
                    max_abs_delta=round(max_abs, 6),
                    mean_abs_delta=round(mean_abs, 6),
                    tail_outlier_zscore=round(tail_z, 3),
                    outlier_fraction=round(outlier_frac, 6),
                    tampering_suspected=tampering,
                    reasons=tuple(reasons),
                )
            )

        if not layers:
            min_snr_overall = 0.0

        return QuantizationReport(
            reference_path=reference_path,
            quantized_path=quantized_path,
            spec=spec,
            layer_count=len(layers),
            flagged_layer_count=flagged_count,
            min_snr_db=round(min_snr_overall, 3),
            min_cosine_similarity=round(min_cos_overall, 6),
            max_abs_delta=round(max_delta_overall, 6),
            layers=tuple(layers),
            findings=tuple(findings),
        )
