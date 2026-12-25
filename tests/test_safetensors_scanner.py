"""Tests for SafeTensors structural, header-bounds, offset, and numerical integrity scanner."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from tests.conftest import write_safetensors_file
from weights_gate.domain.models import ArtifactFormat, Severity
from weights_gate.infrastructure.safetensors_scanner import SafeTensorsScanner


def test_clean_safetensors_passes_with_zero_findings(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    st_path = write_safetensors_file(
        tmp_path / "clean.safetensors",
        {
            "layer0.weight": rng.normal(0.0, 0.05, size=(32, 32)).astype(np.float32),
            "layer0.bias": np.zeros((32,), dtype=np.float16),
        },
        metadata={"format": "pt", "author": "verified-ci"},
    )

    report = SafeTensorsScanner().scan(str(st_path))
    assert report.artifact_format == ArtifactFormat.SAFETENSORS
    assert len(report.findings) == 0
    assert report.metadata_dict()["tensor_count"] == "2"


def test_detects_oversized_header_length_bounds_violation(tmp_path: Path) -> None:
    bad_path = tmp_path / "header_dos.safetensors"
    # Declare 500 MiB header in an 16-byte file
    bad_path.write_bytes(struct.pack("<Q", 500 * 1024 * 1024) + b"{}")

    report = SafeTensorsScanner().scan(str(bad_path))
    rule_ids = {f.rule_id for f in report.findings}
    assert "ST-003" in rule_ids
    assert report.max_severity == Severity.CRITICAL


def test_detects_overlapping_and_out_of_bounds_tensor_offsets(tmp_path: Path) -> None:
    bad_path = tmp_path / "overlap.safetensors"
    header = {
        "a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
        "b": {"dtype": "F32", "shape": [4], "data_offsets": [8, 24]},  # overlaps 'a'
        "c": {"dtype": "F32", "shape": [4], "data_offsets": [16, 64]},  # out of bounds
    }
    hbytes = json.dumps(header).encode("utf-8")
    payload = np.zeros(6, dtype=np.float32).tobytes()  # 24 bytes total
    bad_path.write_bytes(struct.pack("<Q", len(hbytes)) + hbytes + payload)

    report = SafeTensorsScanner().scan(str(bad_path))
    rule_ids = {f.rule_id for f in report.findings}
    assert "ST-011" in rule_ids  # out-of-bounds
    assert "ST-013" in rule_ids  # overlap
    assert report.max_severity == Severity.CRITICAL


def test_detects_nan_inf_extreme_outliers_and_suspicious_metadata(tmp_path: Path) -> None:
    w_nan = np.array([0.1, float("nan"), 0.2, 0.3], dtype=np.float32)
    w_inf = np.array([0.1, float("inf"), -0.2, 0.3], dtype=np.float32)
    w_out = np.array([0.1, 2.5e6, -0.1, 0.2], dtype=np.float32)

    st_path = write_safetensors_file(
        tmp_path / "corrupt.safetensors",
        {"t_nan": w_nan, "t_inf": w_inf, "t_out": w_out},
        metadata={"hook": "eval(__import__('os').system('id'))"},
        trailing_bytes=b"SMUGGLED_PAYLOAD",
    )

    report = SafeTensorsScanner().scan(str(st_path))
    rule_ids = {f.rule_id for f in report.findings}
    assert "ST-015" in rule_ids  # NaN
    assert "ST-016" in rule_ids  # Inf
    assert "ST-017" in rule_ids  # extreme outlier
    assert "ST-META-003" in rule_ids  # suspicious metadata
    assert "ST-014" in rule_ids  # trailing unreferenced bytes
