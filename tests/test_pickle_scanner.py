"""Tests for static Pickle & PyTorch ZIP bytecode disassembler."""

from __future__ import annotations

import pickle
import zipfile
from pathlib import Path

from weights_gate.domain.models import ArtifactFormat, Severity
from weights_gate.infrastructure.pickle_scanner import PickleBytecodeScanner


def test_benign_pickle_passes_without_high_findings(tmp_path: Path) -> None:
    pkl_path = tmp_path / "benign.pkl"
    data = {"weights_meta": [1, 2, 3], "name": "demo", "scale": 0.5}
    pkl_path.write_bytes(pickle.dumps(data, protocol=4))

    scanner = PickleBytecodeScanner()
    report = scanner.scan(str(pkl_path))

    assert report.artifact_format == ArtifactFormat.PICKLE
    assert not any(f.severity in (Severity.HIGH, Severity.CRITICAL) for f in report.findings)
    assert int(report.metadata_dict()["pickle_opcodes_scanned"]) > 0


def test_detects_global_os_system_reduce_exploit(tmp_path: Path) -> None:
    # Protocol 2 GLOBAL 'os\nsystem\n' + SHORT_BINSTRING 'id' + TUPLE1 + REDUCE + STOP
    payload = b"\x80\x02cos\nsystem\nU\x02id\x85R."
    pkl_path = tmp_path / "exploit_global.pkl"
    pkl_path.write_bytes(payload)

    report = PickleBytecodeScanner().scan(str(pkl_path))

    rule_ids = {f.rule_id for f in report.findings}
    assert "PKL-001" in rule_ids
    assert "PKL-005" in rule_ids
    assert report.max_severity == Severity.CRITICAL


def test_detects_obfuscated_stack_global_with_memo_recall(tmp_path: Path) -> None:
    # Protocol 4 obfuscated STACK_GLOBAL using MEMOIZE + BINGET to evade simple pattern matching:
    # push 'subprocess', MEMOIZE (0), push 'Popen', MEMOIZE (1), POP, POP,
    # BINGET 0, BINGET 1, STACK_GLOBAL, push 'whoami', TUPLE1, REDUCE, STOP
    payload = (
        b"\x80\x04"
        b"\x8c\x0asubprocess\x94"
        b"\x8c\x05Popen\x94"
        b"00"
        b"h\x00h\x01\x93"
        b"\x8c\x06whoami\x85R."
    )
    pkl_path = tmp_path / "exploit_stack_global.pkl"
    pkl_path.write_bytes(payload)

    report = PickleBytecodeScanner().scan(str(pkl_path))

    rule_ids = {f.rule_id for f in report.findings}
    assert "PKL-002" in rule_ids
    assert "PKL-005" in rule_ids
    assert any("subprocess.Popen" in f.title for f in report.findings)
    assert report.max_severity == Severity.CRITICAL


def test_detects_builtins_eval_and_operator_attrgetter_and_torch_utils(tmp_path: Path) -> None:
    # Craft multi-gadget stream referencing builtins.eval, operator.attrgetter, and torch._utils._rebuild_tensor
    payload = (
        b"\x80\x04"
        b"\x8c\x08builtins\x8c\x04eval\x93"
        b"\x8c\x031+1\x85R"
        b"0"
        b"\x8c\x08operator\x8c\x0aattrgetter\x93"
        b"\x8c\x06system\x85R"
        b"0"
        b"\x8c\x0ctorch._utils\x8c\x0f_rebuild_tensor\x93"
        b"."
    )
    pkl_path = tmp_path / "gadgets.pkl"
    pkl_path.write_bytes(payload)

    report = PickleBytecodeScanner().scan(str(pkl_path))

    titles = " ".join(f.title for f in report.findings)
    assert "builtins.eval" in titles
    assert "operator.attrgetter" in titles
    assert "torch._utils._rebuild_tensor" in titles
    assert report.max_severity == Severity.CRITICAL


def test_detects_pytorch_zip_embedded_exploit_and_zip_slip(tmp_path: Path) -> None:
    pt_path = tmp_path / "model.pt"
    malicious_pkl = b"\x80\x04\x8c\x05posix\x8c\x06system\x93\x8c\x02id\x85R."
    with zipfile.ZipFile(pt_path, "w") as zf:
        zf.writestr("archive/data.pkl", malicious_pkl)
        zf.writestr("../../evil_escape.txt", b"escape")

    report = PickleBytecodeScanner().scan(str(pt_path))

    assert report.artifact_format == ArtifactFormat.PYTORCH_ZIP
    rule_ids = {f.rule_id for f in report.findings}
    assert "PKL-ZIP-001" in rule_ids
    assert "PKL-002" in rule_ids
    assert "PKL-005" in rule_ids
    assert report.metadata_dict()["pickle_members_scanned"] == "1"
