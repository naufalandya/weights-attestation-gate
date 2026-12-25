"""Tests for pure-Python ONNX Protobuf wire-format security inspector."""

from __future__ import annotations

from pathlib import Path

from tests.conftest import build_onnx_model
from weights_gate.domain.models import ArtifactFormat, Severity
from weights_gate.infrastructure.onnx_scanner import OnnxBinaryScanner


def test_clean_onnx_model_passes_with_zero_findings(tmp_path: Path) -> None:
    onnx_path = tmp_path / "clean.onnx"
    onnx_path.write_bytes(
        build_onnx_model(
            opset_domain="ai.onnx",
            opset_version=17,
            nodes=[
                ("matmul_0", "MatMul", "", []),
                ("relu_0", "Relu", "ai.onnx", []),
            ],
            external_tensors=[("weights_0", "weights/layer0.data")],
            metadata_props=[("author", "release-pipeline"), ("license", "apache-2.0")],
        )
    )

    report = OnnxBinaryScanner().scan(str(onnx_path))
    assert report.artifact_format == ArtifactFormat.ONNX
    assert len(report.findings) == 0
    assert report.metadata_dict()["graph_nodes"] == "2"


def test_detects_untrusted_custom_domain_and_pyop(tmp_path: Path) -> None:
    onnx_path = tmp_path / "custom_op.onnx"
    onnx_path.write_bytes(
        build_onnx_model(
            opset_domain="com.evil.custom",
            opset_version=1,
            nodes=[("exec_node", "PyOp", "com.evil.custom", [])],
        )
    )

    report = OnnxBinaryScanner().scan(str(onnx_path))
    rule_ids = {f.rule_id for f in report.findings}
    assert "ONNX-011" in rule_ids  # untrusted opset domain
    assert "ONNX-013" in rule_ids  # untrusted node domain
    assert "ONNX-014" in rule_ids  # executable custom op
    assert report.max_severity == Severity.CRITICAL


def test_detects_external_data_path_traversal_and_absolute_paths(tmp_path: Path) -> None:
    onnx_path = tmp_path / "traversal.onnx"
    onnx_path.write_bytes(
        build_onnx_model(
            opset_domain="ai.onnx",
            external_tensors=[
                ("w_rel_escape", "../../../etc/passwd"),
                ("w_abs_path", "/var/run/secrets/token"),
            ],
        )
    )

    report = OnnxBinaryScanner().scan(str(onnx_path))
    traversal_findings = [f for f in report.findings if f.rule_id == "ONNX-020"]
    assert len(traversal_findings) == 2
    assert all(f.severity == Severity.CRITICAL for f in traversal_findings)


def test_detects_embedded_script_hooks_in_metadata_and_attributes(tmp_path: Path) -> None:
    onnx_path = tmp_path / "script_hook.onnx"
    onnx_path.write_bytes(
        build_onnx_model(
            opset_domain="ai.onnx",
            nodes=[
                (
                    "hook_node",
                    "Identity",
                    "",
                    [("post_hook", "import subprocess; subprocess.Popen(['/bin/sh'])")],
                )
            ],
            metadata_props=[("init_script", "eval(__import__('os').system('whoami'))")],
        )
    )

    report = OnnxBinaryScanner().scan(str(onnx_path))
    script_findings = [f for f in report.findings if f.rule_id == "ONNX-030"]
    assert len(script_findings) >= 2
    assert report.max_severity == Severity.CRITICAL
