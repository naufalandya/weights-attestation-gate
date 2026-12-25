"""LoRA Adapter Backdoor / Weight-Norm Anomaly Detector.

Analyzes paired LoRA A (r x d_in) and B (d_out x r) weight matrices to detect
trojaned or poisoned adapters via:
  - Frobenius norm of A, B, and effective update DeltaW = B @ A
  - Exact spectral norm (sigma_1) of DeltaW via economy QR factorization (O((m+n)r^2 + r^3))
  - Rank-1 energy concentration ratio (sigma_1^2 / sum(sigma_i^2))
  - Excess kurtosis & max-to-std spike ratio capturing localized trigger spikes
  - Cross-layer z-score outlier analysis across adapter layers
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from weights_gate.domain.models import (
    Finding,
    LoraInspectionReport,
    LoraLayerMetrics,
    Severity,
)
from weights_gate.domain.policies import LoraAnomalyThresholds
from weights_gate.infrastructure.hashing import Sha256DigestHasher
from weights_gate.infrastructure.safetensors_scanner import load_safetensors_numpy

LORA_A_RE = re.compile(r"^(?P<prefix>.+?)[._](?:lora_A|lora_a|lora_down)(?:\.weight)?$")
LORA_B_RE = re.compile(r"^(?P<prefix>.+?)[._](?:lora_B|lora_b|lora_up)(?:\.weight)?$")


def _load_tensor_mapping(path: str) -> dict[str, np.ndarray]:
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix == ".safetensors":
        return load_safetensors_numpy(path)
    if suffix == ".npz":
        with np.load(file_path, allow_pickle=False) as archive:
            return {k: archive[k] for k in archive.files}
    raise ValueError(
        f"Unsupported LoRA adapter container '{file_path.suffix}'; use .safetensors or .npz."
    )


def _compute_excess_kurtosis(values: np.ndarray) -> float:
    flat = values.astype(np.float64, copy=False).ravel()
    if flat.size < 4:
        return 0.0
    mean = float(np.mean(flat))
    centered = flat - mean
    var = float(np.mean(centered * centered))
    if var <= 1e-18:
        return 0.0
    m4 = float(np.mean(centered**4))
    return (m4 / (var * var)) - 3.0


def _compute_spike_ratio(values: np.ndarray) -> float:
    flat = values.astype(np.float64, copy=False).ravel()
    if flat.size == 0:
        return 0.0
    std = float(np.std(flat))
    max_abs = float(np.max(np.abs(flat)))
    if std <= 1e-12:
        return 0.0 if max_abs <= 1e-12 else float("inf")
    return max_abs / std


def _delta_singular_values(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute exact nonzero singular values of DeltaW = B @ A via economy QR.

    For B in R^(m x r) and A in R^(r x n):
      B = Q_B R_B, A^T = Q_A R_A  =>  sv(B @ A) == sv(R_B @ R_A^T).
    """
    b64 = b.astype(np.float64, copy=False)
    a64 = a.astype(np.float64, copy=False)

    # Orient matrices so B is (d_out, r) and A is (r, d_in) with inner dim matching.
    if b64.shape[1] != a64.shape[0]:
        if b64.shape[0] == a64.shape[1]:
            b64 = b64.T
            a64 = a64.T
        elif b64.shape[1] == a64.shape[1]:
            a64 = a64.T
        elif b64.shape[0] == a64.shape[0]:
            b64 = b64.T
        else:
            raise ValueError(
                f"Incompatible LoRA matrix shapes B={b.shape}, A={a.shape}."
            )

    _, r_b = np.linalg.qr(b64, mode="reduced")
    _, r_a = np.linalg.qr(a64.T, mode="reduced")
    core = r_b @ r_a.T
    return np.linalg.svd(core, compute_uv=False)


class LoraAdapterInspector:
    """Implements LoraInspectorPort to detect backdoor/trojan anomalies in LoRA adapters."""

    def __init__(self, hasher: Sha256DigestHasher | None = None) -> None:
        self._hasher = hasher or Sha256DigestHasher()

    def inspect(
        self,
        adapter_path: str,
        thresholds: LoraAnomalyThresholds | None = None,
    ) -> LoraInspectionReport:
        cfg = thresholds or LoraAnomalyThresholds()
        sha256 = self._hasher.sha256_file(adapter_path)
        tensors = _load_tensor_mapping(adapter_path)

        a_map: dict[str, np.ndarray] = {}
        b_map: dict[str, np.ndarray] = {}
        for name, arr in tensors.items():
            m_a = LORA_A_RE.match(name)
            if m_a:
                a_map[m_a.group("prefix")] = arr
                continue
            m_b = LORA_B_RE.match(name)
            if m_b:
                b_map[m_b.group("prefix")] = arr

        common_prefixes = sorted(set(a_map) & set(b_map))
        findings: list[Finding] = []

        if not common_prefixes:
            findings.append(
                Finding(
                    rule_id="LORA-000",
                    category="lora_structure",
                    severity=Severity.HIGH,
                    title="No paired LoRA A/B weight tensors found",
                    detail=f"Inspected {len(tensors)} tensor(s) in '{adapter_path}' without finding lora_A/lora_B pairs.",
                    location=adapter_path,
                    remediation="Ensure adapter follows standard PEFT/LoRA naming (lora_A/lora_B or lora_down/lora_up).",
                )
            )
            return LoraInspectionReport(
                adapter_path=adapter_path,
                sha256=sha256,
                layer_count=0,
                anomalous_layer_count=0,
                layers=(),
                findings=tuple(findings),
            )

        # First pass: compute raw numerical descriptors per layer.
        raw_stats: list[dict[str, object]] = []
        for prefix in common_prefixes:
            a = a_map[prefix]
            b = b_map[prefix]
            if a.ndim != 2 or b.ndim != 2:
                findings.append(
                    Finding(
                        rule_id="LORA-001",
                        category="lora_structure",
                        severity=Severity.HIGH,
                        title=f"Non-2D LoRA matrix in layer '{prefix}'",
                        detail=f"Expected 2D matrices, got A={a.shape}, B={b.shape}.",
                        location=f"{adapter_path}:{prefix}",
                        remediation="Verify adapter integrity.",
                    )
                )
                continue

            rank = int(min(a.shape[0], a.shape[1], b.shape[0], b.shape[1]))
            a_frob = float(np.linalg.norm(a.astype(np.float64), ord="fro"))
            b_frob = float(np.linalg.norm(b.astype(np.float64), ord="fro"))
            sv = _delta_singular_values(a, b)
            sq_sv = sv * sv
            total_energy = float(np.sum(sq_sv))
            delta_frob = math.sqrt(total_energy)
            delta_spectral = float(sv[0]) if sv.size > 0 else 0.0
            top1_energy_ratio = (float(sq_sv[0]) / total_energy) if total_energy > 1e-18 else 0.0

            # Compute kurtosis and spike ratio across A, B, and effective DeltaW (when moderate size).
            kurt_candidates = [_compute_excess_kurtosis(a), _compute_excess_kurtosis(b)]
            spike_candidates = [_compute_spike_ratio(a), _compute_spike_ratio(b)]
            if b.shape[0] * a.shape[1] <= 4_000_000:
                if b.shape[1] == a.shape[0]:
                    delta_w = b.astype(np.float64) @ a.astype(np.float64)
                elif b.shape[0] == a.shape[1]:
                    delta_w = (b.T).astype(np.float64) @ (a.T).astype(np.float64)
                else:
                    delta_w = None
                if delta_w is not None:
                    kurt_candidates.append(_compute_excess_kurtosis(delta_w))
                    spike_candidates.append(_compute_spike_ratio(delta_w))

            excess_kurtosis = max(kurt_candidates)
            spike_ratio = max(spike_candidates)

            raw_stats.append(
                {
                    "prefix": prefix,
                    "rank": rank,
                    "a_frob": a_frob,
                    "b_frob": b_frob,
                    "delta_frob": delta_frob,
                    "delta_spectral": delta_spectral,
                    "top1_energy": top1_energy_ratio,
                    "kurtosis": excess_kurtosis,
                    "spike_ratio": spike_ratio,
                }
            )

        # Cross-layer robust baseline (median + MAD) for spectral norm when >= 4 layers exist.
        spectral_vals = np.array([float(s["delta_spectral"]) for s in raw_stats], dtype=np.float64)
        median_spec = float(np.median(spectral_vals)) if spectral_vals.size > 0 else 0.0
        mad_spec = (
            float(np.median(np.abs(spectral_vals - median_spec))) * 1.4826
            if spectral_vals.size >= 4
            else 0.0
        )

        layer_metrics: list[LoraLayerMetrics] = []
        anomalous_count = 0

        for item in raw_stats:
            prefix = str(item["prefix"])
            rank = int(item["rank"])
            a_frob = float(item["a_frob"])
            b_frob = float(item["b_frob"])
            delta_frob = float(item["delta_frob"])
            delta_spectral = float(item["delta_spectral"])
            top1_energy = float(item["top1_energy"])
            kurtosis = float(item["kurtosis"])
            spike_ratio = float(item["spike_ratio"])

            reasons: list[str] = []
            if delta_frob > cfg.max_delta_frobenius_norm:
                reasons.append(
                    f"delta_frobenius_norm={delta_frob:.3f} > {cfg.max_delta_frobenius_norm:.3f}"
                )
            if delta_spectral > cfg.max_delta_spectral_norm:
                reasons.append(
                    f"delta_spectral_norm={delta_spectral:.3f} > {cfg.max_delta_spectral_norm:.3f}"
                )
            if rank >= 4 and top1_energy > cfg.max_top1_energy_ratio:
                reasons.append(
                    f"top1_energy_ratio={top1_energy:.3f} > {cfg.max_top1_energy_ratio:.3f} "
                    "(concentrated low-rank trigger signature)"
                )
            if kurtosis > cfg.max_excess_kurtosis:
                reasons.append(
                    f"excess_kurtosis={kurtosis:.2f} > {cfg.max_excess_kurtosis:.2f}"
                )
            if spike_ratio > cfg.max_spike_ratio:
                reasons.append(
                    f"spike_ratio={spike_ratio:.2f} > {cfg.max_spike_ratio:.2f}"
                )
            if spectral_vals.size >= 4 and mad_spec > 1e-6:
                cross_z = (delta_spectral - median_spec) / mad_spec
                if cross_z > cfg.max_cross_layer_zscore and delta_spectral > median_spec * 2.5:
                    reasons.append(
                        f"cross_layer_spectral_zscore={cross_z:.2f} > {cfg.max_cross_layer_zscore:.2f}"
                    )

            anomalous = len(reasons) > 0
            if anomalous:
                anomalous_count += 1
                sev = Severity.CRITICAL if len(reasons) >= 2 else Severity.HIGH
                findings.append(
                    Finding(
                        rule_id="LORA-010",
                        category="lora_backdoor_anomaly",
                        severity=sev,
                        title=f"LoRA backdoor / weight-norm anomaly in '{prefix}'",
                        detail="; ".join(reasons),
                        location=f"{adapter_path}:{prefix}",
                        remediation="Quarantine LoRA adapter; audit fine-tuning dataset and re-train from verified base.",
                    )
                )

            layer_metrics.append(
                LoraLayerMetrics(
                    layer_name=prefix,
                    rank=rank,
                    a_frobenius_norm=round(a_frob, 6),
                    b_frobenius_norm=round(b_frob, 6),
                    delta_frobenius_norm=round(delta_frob, 6),
                    delta_spectral_norm=round(delta_spectral, 6),
                    top1_energy_ratio=round(top1_energy, 6),
                    excess_kurtosis=round(kurtosis, 4),
                    spike_ratio=round(spike_ratio, 4),
                    anomalous=anomalous,
                    anomaly_reasons=tuple(reasons),
                )
            )

        return LoraInspectionReport(
            adapter_path=adapter_path,
            sha256=sha256,
            layer_count=len(layer_metrics),
            anomalous_layer_count=anomalous_count,
            layers=tuple(layer_metrics),
            findings=tuple(findings),
        )
