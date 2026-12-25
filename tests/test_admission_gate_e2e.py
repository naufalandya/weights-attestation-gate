"""End-to-end tests for AdmissionGateUseCase (GO / NO_GO) and CLI subcommands."""

from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np

from tests.conftest import build_onnx_model, write_safetensors_file
from weights_gate.application.use_cases import (
    AdmissionGateRequest,
    AdmissionGateUseCase,
    SignAndVerifyAttestationUseCase,
)
from weights_gate.domain.models import GateVerdict, QuantizationSpec
from weights_gate.domain.policies import AdmissionPolicy
from weights_gate.infrastructure.attestation import Ed25519AttestationService
from weights_gate.infrastructure.composite_scanner import CompositeArtifactScanner
from weights_gate.infrastructure.hashing import Sha256DigestHasher
from weights_gate.infrastructure.lora_inspector import LoraAdapterInspector
from weights_gate.infrastructure.quant_verifier import QuantizationIntegrityVerifier
from weights_gate.interfaces.cli import main as cli_main


def _build_gate() -> tuple[AdmissionGateUseCase, SignAndVerifyAttestationUseCase]:
    hasher = Sha256DigestHasher()
    att_service = Ed25519AttestationService(hasher)
    gate = AdmissionGateUseCase(
        scanner=CompositeArtifactScanner(hasher),
        lora_inspector=LoraAdapterInspector(hasher),
        quant_verifier=QuantizationIntegrityVerifier(),
        attestation_service=att_service,
        hasher=hasher,
    )
    signer = SignAndVerifyAttestationUseCase(att_service, hasher)
    return gate, signer


def test_admission_gate_returns_go_for_clean_attested_release(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    base_weights = {
        "layers.0.proj.weight": rng.normal(0.0, 0.04, size=(32, 32)).astype(np.float32),
    }
    base_path = write_safetensors_file(tmp_path / "base.safetensors", base_weights)

    scales = np.max(np.abs(base_weights["layers.0.proj.weight"]), axis=1, keepdims=True) / 127.0
    q_int8 = np.clip(np.round(base_weights["layers.0.proj.weight"] / scales), -127, 127).astype(np.int8)
    quant_path = write_safetensors_file(
        tmp_path / "quant.safetensors",
        {"layers.0.proj.weight": q_int8, "layers.0.proj.weight.scale": scales.astype(np.float32)},
    )

    lora_path = write_safetensors_file(
        tmp_path / "lora.safetensors",
        {
            "layers.0.q_proj.lora_A.weight": rng.normal(0.0, 0.04, size=(8, 32)).astype(np.float32),
            "layers.0.q_proj.lora_B.weight": rng.normal(0.0, 0.04, size=(32, 8)).astype(np.float32),
        },
    )

    gate, signer = _build_gate()
    priv_pem, pub_pem = signer.generate_keypair()
    qspec = QuantizationSpec(scheme="INT8", bits=8)
    att = signer.build_and_sign(
        model_id="org/edge-llm",
        model_version="1.0.0",
        base_model_path=str(base_path),
        dataset_lineage_hash=hashlib.sha256(b"clean-dataset").hexdigest(),
        private_key_pem=priv_pem,
        lora_adapter_paths={"default": str(lora_path)},
        quantization_spec=qspec,
    )

    decision = gate.execute(
        AdmissionGateRequest(
            artifact_paths=(str(base_path), str(quant_path), str(lora_path)),
            policy=AdmissionPolicy(require_valid_attestation=True, allow_pickle_artifacts=False),
            lora_adapter_path=str(lora_path),
            quant_reference_path=str(base_path),
            quant_target_path=str(quant_path),
            quant_spec=qspec,
            attestation=att,
            attestation_public_key_pem=pub_pem,
            attestation_file_bindings={"base_model": str(base_path), "lora:default": str(lora_path)},
        )
    )

    assert decision.verdict == GateVerdict.GO
    assert decision.attestation_verification is not None
    assert decision.attestation_verification.valid is True


def test_admission_gate_returns_no_go_on_hostile_artifacts_and_policy_blocks_pickle(tmp_path: Path) -> None:
    benign_pkl = tmp_path / "benign.pkl"
    benign_pkl.write_bytes(pickle.dumps({"ok": True}, protocol=4))

    bad_onnx = tmp_path / "bad.onnx"
    bad_onnx.write_bytes(
        build_onnx_model(
            opset_domain="com.evil.ops",
            external_tensors=[("w", "../../etc/passwd")],
        )
    )

    gate, _ = _build_gate()
    decision = gate.execute(
        AdmissionGateRequest(
            artifact_paths=(str(benign_pkl), str(bad_onnx)),
            policy=AdmissionPolicy(allow_pickle_artifacts=False, require_valid_attestation=True),
        )
    )

    assert decision.verdict == GateVerdict.NO_GO
    joined_reasons = " ".join(decision.reasons)
    assert "Disallowed pickle-based artifact format" in joined_reasons
    assert "ONNX-020" in joined_reasons
    assert "requires a valid cryptographic attestation" in joined_reasons


def test_cli_demo_generates_valid_attestation_and_markdown_report(tmp_path: Path) -> None:
    report_dir = tmp_path / "reports"
    exit_code = cli_main(["demo", "--report-dir", str(report_dir)])
    assert exit_code == 0

    att_file = report_dir / "sample_attestation.json"
    md_file = report_dir / "admission_gate_report.md"
    assert att_file.exists()
    assert md_file.exists()

    att_data = json.loads(att_file.read_text(encoding="utf-8"))
    assert att_data["gate_verdict"] == "GO"
    assert len(att_data["merkle_root"]) == 64
    assert att_data["signature_b64"]

    # Verify the generated attestation via CLI `verify`
    verify_code = cli_main(["verify", str(att_file)])
    assert verify_code == 0

    md_text = md_file.read_text(encoding="utf-8")
    assert "Scenario A" in md_text
    assert "Scenario B" in md_text
    assert "**GO**" in md_text
    assert "**NO_GO**" in md_text


def test_cli_scan_sign_verify_and_gate_subcommands(tmp_path: Path) -> None:
    rng = np.random.default_rng(909)
    st_path = write_safetensors_file(
        tmp_path / "model.safetensors",
        {"w": rng.normal(0.0, 0.03, size=(16, 16)).astype(np.float32)},
    )
    scan_out = tmp_path / "scan.json"
    assert cli_main(["scan", str(st_path), "--out", str(scan_out)]) == 0
    assert json.loads(scan_out.read_text(encoding="utf-8"))["artifact_format"] == "safetensors"

    att_out = tmp_path / "att.json"
    pub_out = tmp_path / "pub.pem"
    assert (
        cli_main(
            [
                "sign",
                "--model-id",
                "org/cli-test",
                "--base-model",
                str(st_path),
                "--dataset-hash",
                hashlib.sha256(b"ds").hexdigest(),
                "--pub-out",
                str(pub_out),
                "--out",
                str(att_out),
            ]
        )
        == 0
    )

    assert (
        cli_main(
            [
                "verify",
                str(att_out),
                "--public-key",
                str(pub_out),
                "--bind",
                f"base_model={st_path}",
            ]
        )
        == 0
    )

    gate_json = tmp_path / "gate.json"
    gate_md = tmp_path / "gate.md"
    assert (
        cli_main(
            [
                "gate",
                "--artifact",
                str(st_path),
                "--attestation",
                str(att_out),
                "--public-key",
                str(pub_out),
                "--bind",
                f"base_model={st_path}",
                "--require-attestation",
                "--out-json",
                str(gate_json),
                "--out-md",
                str(gate_md),
            ]
        )
        == 0
    )
    assert json.loads(gate_json.read_text(encoding="utf-8"))["verdict"] == "GO"
    assert "# Admission Gate Report" in gate_md.read_text(encoding="utf-8")

