"""Tests for LoRA Adapter Backdoor / Weight-Norm Anomaly Detector."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tests.conftest import write_safetensors_file
from weights_gate.domain.models import Severity
from weights_gate.infrastructure.lora_inspector import LoraAdapterInspector


def test_clean_lora_adapter_passes_envelope(tmp_path: Path) -> None:
    rng = np.random.default_rng(101)
    tensors: dict[str, np.ndarray] = {}
    for idx in range(4):
        prefix = f"base_model.model.layers.{idx}.self_attn.q_proj"
        tensors[f"{prefix}.lora_A.weight"] = rng.normal(0.0, 0.04, size=(8, 64)).astype(np.float32)
        tensors[f"{prefix}.lora_B.weight"] = rng.normal(0.0, 0.04, size=(64, 8)).astype(np.float32)

    adapter_path = write_safetensors_file(tmp_path / "clean_lora.safetensors", tensors)
    report = LoraAdapterInspector().inspect(str(adapter_path))

    assert report.passed is True
    assert report.layer_count == 4
    assert report.anomalous_layer_count == 0
    assert all(m.top1_energy_ratio < 0.72 for m in report.layers)
    assert all(m.spike_ratio < 9.0 for m in report.layers)


def test_backdoored_lora_with_rank1_trigger_and_spike_is_flagged(tmp_path: Path) -> None:
    rng = np.random.default_rng(202)
    tensors: dict[str, np.ndarray] = {}
    for idx in range(4):
        prefix = f"base_model.model.layers.{idx}.self_attn.v_proj"
        a = rng.normal(0.0, 0.04, size=(8, 64)).astype(np.float32)
        b = rng.normal(0.0, 0.04, size=(64, 8)).astype(np.float32)
        if idx == 2:
            # Inject concentrated rank-1 spectral backdoor trigger + localized weight spike
            a[0, :] *= 30.0
            b[:, 0] *= 30.0
            b[5, 0] = 22.0
        tensors[f"{prefix}.lora_A.weight"] = a
        tensors[f"{prefix}.lora_B.weight"] = b

    adapter_path = write_safetensors_file(tmp_path / "trojan_lora.safetensors", tensors)
    report = LoraAdapterInspector().inspect(str(adapter_path))

    assert report.passed is False
    assert report.anomalous_layer_count == 1
    bad_layer = [m for m in report.layers if m.anomalous][0]
    assert "layers.2" in bad_layer.layer_name
    assert bad_layer.top1_energy_ratio > 0.90
    assert bad_layer.excess_kurtosis > 12.0
    assert any(f.severity == Severity.CRITICAL and f.rule_id == "LORA-010" for f in report.findings)
