"""Command-line interface for weights-attestation-gate.

Commands:
  scan          Static security & structural scan (Pickle/PyTorch, SafeTensors, ONNX)
  inspect-lora  LoRA adapter backdoor / weight-norm / spectral anomaly inspection
  verify-quant  Quantization fidelity & tampering verification (FP32/FP16 vs INT8/INT4/FP8)
  sign          Sign a cryptographic Ed25519 + SHA-256 Merkle provenance attestation
  verify        Verify an Ed25519 attestation signature, Merkle root, and file digests
  gate          Run full pre-deployment admission gate (GO / WARN / NO_GO)
  demo          Execute reproducible end-to-end suite in a temp sandbox and write reports
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np

from weights_gate.application.use_cases import (
    AdmissionGateRequest,
    AdmissionGateUseCase,
    InspectLoraAdapterUseCase,
    ScanArtifactUseCase,
    SignAndVerifyAttestationUseCase,
    VerifyQuantizationUseCase,
)
from weights_gate.domain.models import GateVerdict, QuantizationSpec
from weights_gate.domain.policies import AdmissionPolicy, LoraAnomalyThresholds
from weights_gate.infrastructure.attestation import (
    Ed25519AttestationService,
    load_attestation_json,
    save_attestation_json,
)
from weights_gate.infrastructure.composite_scanner import CompositeArtifactScanner
from weights_gate.infrastructure.hashing import Sha256DigestHasher
from weights_gate.infrastructure.lora_inspector import LoraAdapterInspector
from weights_gate.infrastructure.quant_verifier import QuantizationIntegrityVerifier
from weights_gate.infrastructure.reporting import (
    StructuredReportRenderer,
    lora_report_to_dict,
    quant_report_to_dict,
    scan_report_to_dict,
)


def _parse_kv_bindings(entries: Sequence[str] | None) -> dict[str, str]:
    bindings: dict[str, str] = {}
    for entry in entries or []:
        if "=" not in entry:
            raise ValueError(f"Expected NAME=PATH binding, got '{entry}'.")
        key, val = entry.split("=", 1)
        bindings[key.strip()] = val.strip()
    return bindings


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray], metadata: dict[str, str] | None = None) -> None:
    """Write a valid SafeTensors binary file from numpy float32/int8 arrays."""
    dtype_map = {
        np.dtype("float32"): "F32",
        np.dtype("float16"): "F16",
        np.dtype("float64"): "F64",
        np.dtype("int8"): "I8",
        np.dtype("int32"): "I32",
    }
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = metadata
    chunks: list[bytes] = []
    cursor = 0
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name])
        raw = arr.tobytes()
        header[name] = {
            "dtype": dtype_map[arr.dtype],
            "shape": list(arr.shape),
            "data_offsets": [cursor, cursor + len(raw)],
        }
        chunks.append(raw)
        cursor += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for chunk in chunks:
            fh.write(chunk)


def _pb_varint(val: int) -> bytes:
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _pb_len_field(field_num: int, payload: bytes) -> bytes:
    return _pb_varint((field_num << 3) | 2) + _pb_varint(len(payload)) + payload


def _pb_varint_field(field_num: int, val: int) -> bytes:
    return _pb_varint((field_num << 3) | 0) + _pb_varint(val)


def _pb_kv(key: str, val: str) -> bytes:
    return _pb_len_field(1, key.encode("utf-8")) + _pb_len_field(2, val.encode("utf-8"))


def _build_malicious_onnx_bytes() -> bytes:
    """Build a compact ONNX ModelProto with an untrusted custom domain and ../ external data path."""
    tensor_proto = (
        _pb_len_field(8, b"layers.0.proj.weight")
        + _pb_varint_field(14, 1)  # EXTERNAL
        + _pb_len_field(13, _pb_kv("location", "../../etc/shadow"))
    )
    node_proto = (
        _pb_len_field(3, b"custom_exec_0")
        + _pb_len_field(4, b"PyOp")
        + _pb_len_field(7, b"com.untrusted.backdoor")
    )
    graph_proto = _pb_len_field(1, node_proto) + _pb_len_field(5, tensor_proto)
    opset_proto = _pb_len_field(1, b"com.untrusted.backdoor") + _pb_varint_field(2, 1)
    return (
        _pb_varint_field(1, 9)  # ir_version=9
        + _pb_len_field(2, b"demo-exporter")
        + _pb_len_field(7, graph_proto)
        + _pb_len_field(8, opset_proto)
    )


def _build_stack_global_pickle_exploit() -> bytes:
    """Craft a raw protocol-4 pickle payload using STACK_GLOBAL + REDUCE (never executed)."""
    # \x80\x04  PROTO 4
    # \x8c\x02os  SHORT_BINUNICODE 'os'
    # \x8c\x06system  SHORT_BINUNICODE 'system'
    # \x93  STACK_GLOBAL
    # \x8c\x0bid  SHORT_BINUNICODE 'echo pwned'
    # \x85  TUPLE1
    # R     REDUCE
    # .     STOP
    return (
        b"\x80\x04"
        b"\x8c\x02os"
        b"\x8c\x06system"
        b"\x93"
        b"\x8c\x0aecho pwned"
        b"\x85"
        b"R."
    )


def _cmd_scan(args: argparse.Namespace) -> int:
    scanner = CompositeArtifactScanner()
    uc = ScanArtifactUseCase(scanner)
    report = uc.execute(args.artifact)
    renderer = StructuredReportRenderer()

    if args.format == "markdown":
        output = renderer.render_scan_markdown(report)
    else:
        output = json.dumps(scan_report_to_dict(report), indent=2) + "\n"

    if args.out:
        Path(args.out).write_text(output, encoding="utf-8")
    else:
        sys.stdout.write(output)

    has_blocking = any(f.severity.rank >= 3 for f in report.findings)
    return 2 if has_blocking else 0


def _cmd_inspect_lora(args: argparse.Namespace) -> int:
    inspector = LoraAdapterInspector()
    uc = InspectLoraAdapterUseCase(inspector)
    thresholds = LoraAnomalyThresholds(
        max_delta_frobenius_norm=args.max_frob,
        max_delta_spectral_norm=args.max_spectral,
        max_top1_energy_ratio=args.max_top1,
        max_excess_kurtosis=args.max_kurtosis,
        max_spike_ratio=args.max_spike,
    )
    report = uc.execute(args.adapter, thresholds=thresholds)
    output = json.dumps(lora_report_to_dict(report), indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(output, encoding="utf-8")
    else:
        sys.stdout.write(output)
    return 0 if report.passed else 2


def _cmd_verify_quant(args: argparse.Namespace) -> int:
    verifier = QuantizationIntegrityVerifier()
    uc = VerifyQuantizationUseCase(verifier)
    spec = QuantizationSpec(
        scheme=args.scheme,
        bits=args.bits,
        group_size=args.group_size,
        symmetric=not args.asymmetric,
        calibration_dataset_hash=args.calibration_hash,
    )
    report = uc.execute(args.reference, args.quantized, spec=spec)
    output = json.dumps(quant_report_to_dict(report), indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(output, encoding="utf-8")
    else:
        sys.stdout.write(output)
    return 0 if report.passed else 2


def _cmd_sign(args: argparse.Namespace) -> int:
    hasher = Sha256DigestHasher()
    service = Ed25519AttestationService(hasher)
    uc = SignAndVerifyAttestationUseCase(service, hasher)

    if args.private_key:
        priv_pem = Path(args.private_key).read_text(encoding="utf-8")
        pub_pem = ""
    else:
        priv_pem, pub_pem = uc.generate_keypair()
        if args.key_out:
            Path(args.key_out).write_text(priv_pem, encoding="utf-8")
        if args.pub_out:
            Path(args.pub_out).write_text(pub_pem, encoding="utf-8")

    quant_spec = None
    if args.quant_scheme:
        quant_spec = QuantizationSpec(
            scheme=args.quant_scheme,
            bits=args.quant_bits,
            group_size=args.quant_group_size,
            calibration_dataset_hash=args.calibration_hash,
        )

    lora_bindings = _parse_kv_bindings(args.lora)
    extra_bindings = _parse_kv_bindings(args.extra)

    attestation = uc.build_and_sign(
        model_id=args.model_id,
        model_version=args.model_version,
        base_model_path=args.base_model,
        dataset_lineage_hash=args.dataset_hash,
        private_key_pem=priv_pem,
        gate_verdict=GateVerdict(args.verdict),
        policy_name=args.policy_name,
        issuer_key_id=args.key_id,
        tokenizer_path=args.tokenizer,
        lora_adapter_paths=lora_bindings or None,
        quantization_spec=quant_spec,
        extra_artifact_paths=extra_bindings or None,
    )

    if args.out:
        save_attestation_json(attestation, args.out)
    else:
        sys.stdout.write(StructuredReportRenderer().render_attestation_json(attestation))
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    hasher = Sha256DigestHasher()
    service = Ed25519AttestationService(hasher)
    uc = SignAndVerifyAttestationUseCase(service, hasher)

    attestation = load_attestation_json(args.attestation)
    pub_pem = Path(args.public_key).read_text(encoding="utf-8") if args.public_key else None
    bindings = _parse_kv_bindings(args.bind) if args.bind else None

    result = uc.verify(
        attestation=attestation,
        public_key_pem=pub_pem,
        artifact_paths_to_check=bindings,
    )
    payload = {
        "valid": result.valid,
        "signature_valid": result.signature_valid,
        "merkle_root_valid": result.merkle_root_valid,
        "digests_matched": result.digests_matched,
        "attestation_id": attestation.attestation_id,
        "merkle_root": attestation.merkle_root,
        "errors": list(result.errors),
    }
    sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    return 0 if result.valid else 2


def _cmd_gate(args: argparse.Namespace) -> int:
    hasher = Sha256DigestHasher()
    scanner = CompositeArtifactScanner(hasher)
    lora_inspector = LoraAdapterInspector(hasher)
    quant_verifier = QuantizationIntegrityVerifier()
    att_service = Ed25519AttestationService(hasher)

    gate_uc = AdmissionGateUseCase(
        scanner=scanner,
        lora_inspector=lora_inspector,
        quant_verifier=quant_verifier,
        attestation_service=att_service,
        hasher=hasher,
    )

    attestation = load_attestation_json(args.attestation) if args.attestation else None
    pub_pem = Path(args.public_key).read_text(encoding="utf-8") if args.public_key else None
    bindings = _parse_kv_bindings(args.bind) if args.bind else None
    quant_spec = (
        QuantizationSpec(scheme=args.quant_scheme, bits=args.quant_bits)
        if (args.quant_ref and args.quant_target)
        else None
    )

    policy = AdmissionPolicy(
        name=args.policy_name,
        allow_pickle_artifacts=args.allow_pickle,
        require_valid_attestation=args.require_attestation,
    )

    decision = gate_uc.execute(
        AdmissionGateRequest(
            artifact_paths=tuple(args.artifact),
            policy=policy,
            lora_adapter_path=args.lora,
            quant_reference_path=args.quant_ref,
            quant_target_path=args.quant_target,
            quant_spec=quant_spec,
            attestation=attestation,
            attestation_public_key_pem=pub_pem,
            attestation_file_bindings=bindings,
        )
    )

    renderer = StructuredReportRenderer()
    md = renderer.render_decision_markdown(decision)
    js = renderer.render_decision_json(decision)

    if args.out_md:
        Path(args.out_md).write_text(md, encoding="utf-8")
    if args.out_json:
        Path(args.out_json).write_text(js, encoding="utf-8")
    if not args.out_md and not args.out_json:
        sys.stdout.write(md if args.format == "markdown" else js)

    return 2 if decision.verdict == GateVerdict.NO_GO else 0


def _cmd_demo(args: argparse.Namespace) -> int:
    """Run an end-to-end evaluation with realistic synthetic fixtures inside a temp directory."""
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    hasher = Sha256DigestHasher()
    scanner = CompositeArtifactScanner(hasher)
    lora_inspector = LoraAdapterInspector(hasher)
    quant_verifier = QuantizationIntegrityVerifier()
    att_service = Ed25519AttestationService(hasher)
    sign_uc = SignAndVerifyAttestationUseCase(att_service, hasher)
    gate_uc = AdmissionGateUseCase(scanner, lora_inspector, quant_verifier, att_service, hasher)
    renderer = StructuredReportRenderer()

    rng = np.random.default_rng(20250101)

    with tempfile.TemporaryDirectory(prefix="weights_gate_demo_") as tmp:
        tmp_path = Path(tmp)

        # 1. Clean FP32 base model SafeTensors + tokenizer.json
        base_weights = {
            "model.layers.0.self_attn.q_proj.weight": rng.normal(0.0, 0.04, size=(64, 64)).astype(np.float32),
            "model.layers.0.self_attn.v_proj.weight": rng.normal(0.0, 0.04, size=(64, 64)).astype(np.float32),
            "model.layers.1.mlp.down_proj.weight": rng.normal(0.0, 0.035, size=(64, 64)).astype(np.float32),
        }
        base_path = tmp_path / "base_model.safetensors"
        _write_safetensors(base_path, base_weights, metadata={"format": "pt", "architecture": "llama-mini"})

        tokenizer_path = tmp_path / "tokenizer.json"
        tokenizer_path.write_text('{"version": "1.0", "model": {"type": "BPE"}}\n', encoding="utf-8")

        # 2. Benign per-channel symmetric INT8 quantized checkpoint
        quant_clean: dict[str, np.ndarray] = {}
        for name, w in base_weights.items():
            scales = np.max(np.abs(w), axis=1, keepdims=True) / 127.0
            q = np.clip(np.round(w / scales), -127, 127).astype(np.int8)
            quant_clean[name] = q
            quant_clean[f"{name}.scale"] = scales.astype(np.float32)
        quant_clean_path = tmp_path / "model_int8_clean.safetensors"
        _write_safetensors(quant_clean_path, quant_clean, metadata={"quant_scheme": "INT8"})

        # 3. Tampered INT8 checkpoint (localized backdoor perturbation hidden as quantization drift)
        quant_tampered: dict[str, np.ndarray] = {k: v.copy() for k, v in quant_clean.items()}
        # Flip a few localized int8 weights on channel 7 -> huge localized residual spike
        q_target = quant_tampered["model.layers.0.self_attn.q_proj.weight"]
        q_target[7, :6] = np.array([127, -127, 127, -127, 127, -127], dtype=np.int8)
        quant_tampered_path = tmp_path / "model_int8_tampered.safetensors"
        _write_safetensors(quant_tampered_path, quant_tampered, metadata={"quant_scheme": "INT8"})

        # 4. Clean LoRA adapter (rank=8, uniform energy across singular values)
        lora_clean_tensors: dict[str, np.ndarray] = {}
        for idx in range(4):
            prefix = f"base_model.model.layers.{idx}.self_attn.q_proj"
            lora_clean_tensors[f"{prefix}.lora_A.weight"] = rng.normal(0.0, 0.05, size=(8, 64)).astype(np.float32)
            lora_clean_tensors[f"{prefix}.lora_B.weight"] = rng.normal(0.0, 0.05, size=(64, 8)).astype(np.float32)
        lora_clean_path = tmp_path / "adapter_clean.safetensors"
        _write_safetensors(lora_clean_path, lora_clean_tensors, metadata={"peft_type": "LORA", "r": "8"})

        # 5. Backdoored LoRA adapter (concentrated rank-1 spectral trigger + heavy-tail spike)
        lora_backdoor_tensors = {k: v.copy() for k, v in lora_clean_tensors.items()}
        bad_prefix = "base_model.model.layers.2.self_attn.q_proj"
        a_bad = lora_backdoor_tensors[f"{bad_prefix}.lora_A.weight"]
        b_bad = lora_backdoor_tensors[f"{bad_prefix}.lora_B.weight"]
        a_bad[0, :] *= 25.0
        b_bad[:, 0] *= 25.0
        b_bad[3, 0] = 18.5
        lora_backdoor_path = tmp_path / "adapter_backdoor.safetensors"
        _write_safetensors(lora_backdoor_path, lora_backdoor_tensors, metadata={"peft_type": "LORA", "r": "8"})

        # 6. Hostile Pickle (STACK_GLOBAL + REDUCE) & Hostile ONNX (custom PyOp + ../ path traversal)
        bad_pickle_path = tmp_path / "compromised_checkpoint.pkl"
        bad_pickle_path.write_bytes(_build_stack_global_pickle_exploit())

        bad_onnx_path = tmp_path / "compromised_graph.onnx"
        bad_onnx_path.write_bytes(_build_malicious_onnx_bytes())

        # Sign Ed25519 attestation for the clean release bundle
        priv_pem, pub_pem = sign_uc.generate_keypair()
        dataset_hash = hashlib.sha256(b"curated-instruct-v4.2-manifest").hexdigest()
        cal_hash = hashlib.sha256(b"calibration-slice-512-samples").hexdigest()
        quant_spec = QuantizationSpec(
            scheme="INT8",
            bits=8,
            group_size=128,
            symmetric=True,
            calibration_dataset_hash=cal_hash,
        )

        attestation = sign_uc.build_and_sign(
            model_id="org/llm-edge-7b",
            model_version="1.4.0-rc1",
            base_model_path=str(base_path),
            dataset_lineage_hash=dataset_hash,
            private_key_pem=priv_pem,
            gate_verdict=GateVerdict.GO,
            policy_name="production-strict-v1",
            issuer_key_id="release-ci-ed25519-01",
            tokenizer_path=str(tokenizer_path),
            lora_adapter_paths={"domain_adapter": str(lora_clean_path)},
            quantization_spec=quant_spec,
            extra_artifact_paths={"quantized_int8": str(quant_clean_path)},
        )

        # Scenario A: Clean verified release -> GO
        strict_policy = AdmissionPolicy(
            name="production-strict-v1",
            allow_pickle_artifacts=False,
            require_valid_attestation=True,
        )
        clean_decision = gate_uc.execute(
            AdmissionGateRequest(
                artifact_paths=(str(base_path), str(quant_clean_path), str(lora_clean_path)),
                policy=strict_policy,
                lora_adapter_path=str(lora_clean_path),
                quant_reference_path=str(base_path),
                quant_target_path=str(quant_clean_path),
                quant_spec=quant_spec,
                attestation=attestation,
                attestation_public_key_pem=pub_pem,
                attestation_file_bindings={
                    "base_model": str(base_path),
                    "tokenizer": str(tokenizer_path),
                    "lora:domain_adapter": str(lora_clean_path),
                    "artifact:quantized_int8": str(quant_clean_path),
                },
            )
        )

        # Scenario B: Supply-chain attack bundle (malicious pickle + ONNX traversal + backdoored LoRA + tampered INT8) -> NO_GO
        hostile_decision = gate_uc.execute(
            AdmissionGateRequest(
                artifact_paths=(str(bad_pickle_path), str(bad_onnx_path)),
                policy=strict_policy,
                lora_adapter_path=str(lora_backdoor_path),
                quant_reference_path=str(base_path),
                quant_target_path=str(quant_tampered_path),
                quant_spec=quant_spec,
                attestation=attestation,
                attestation_public_key_pem=pub_pem,
                attestation_file_bindings={
                    "base_model": str(base_path),
                    "lora:domain_adapter": str(lora_backdoor_path),  # digest mismatch!
                },
            )
        )

        att_out = report_dir / "sample_attestation.json"
        save_attestation_json(attestation, str(att_out))

        # Write unified multi-scenario admission gate report (normalize temp sandbox path for portability)
        def _clean_paths(text: str) -> str:
            return text.replace(str(tmp_path) + "\\", "sandbox/").replace(str(tmp_path) + "/", "sandbox/")

        combined_md = "\n".join(
            [
                "# Weights Attestation Gate — End-to-End Evaluation Report",
                "",
                "This report was generated directly by `weights-gate demo` using real binary SafeTensors, "
                "INT8 quantized checkpoints, LoRA A/B adapters, Pickle protocol-4 bytecode, ONNX ModelProto "
                "wire binaries, and Ed25519 + SHA-256 Merkle attestations.",
                "",
                "| Scenario | Verdict | Critical | High | LoRA Anomalies | Quant Flagged | Attestation |",
                "| --- | --- | ---: | ---: | ---: | ---: | --- |",
                (
                    f"| A. Verified Clean Release Bundle | **{clean_decision.verdict.value}** | "
                    f"{dict(clean_decision.summary_metrics)['critical_findings']} | "
                    f"{dict(clean_decision.summary_metrics)['high_findings']} | "
                    f"{dict(clean_decision.summary_metrics)['lora_anomalous_layers']} | "
                    f"{dict(clean_decision.summary_metrics)['quant_flagged_tensors']} | "
                    f"`{dict(clean_decision.summary_metrics)['attestation_status']}` |"
                ),
                (
                    f"| B. Compromised Supply-Chain Bundle | **{hostile_decision.verdict.value}** | "
                    f"{dict(hostile_decision.summary_metrics)['critical_findings']} | "
                    f"{dict(hostile_decision.summary_metrics)['high_findings']} | "
                    f"{dict(hostile_decision.summary_metrics)['lora_anomalous_layers']} | "
                    f"{dict(hostile_decision.summary_metrics)['quant_flagged_tensors']} | "
                    f"`{dict(hostile_decision.summary_metrics)['attestation_status']}` |"
                ),
                "",
                "---",
                "",
                "## Scenario A — Verified Clean Release Bundle",
                "",
                _clean_paths(renderer.render_decision_markdown(clean_decision)),
                "---",
                "",
                "## Scenario B — Compromised Supply-Chain Bundle",
                "",
                _clean_paths(renderer.render_decision_markdown(hostile_decision)),
            ]
        )
        md_out = report_dir / "admission_gate_report.md"
        md_out.write_text(combined_md, encoding="utf-8")

    summary = {
        "attestation_file": str(att_out),
        "report_file": str(md_out),
        "scenario_a_verdict": clean_decision.verdict.value,
        "scenario_b_verdict": hostile_decision.verdict.value,
        "merkle_root": attestation.merkle_root,
        "scenario_a_metrics": dict(clean_decision.summary_metrics),
        "scenario_b_metrics": dict(hostile_decision.summary_metrics),
    }
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="weights-gate",
        description=(
            "Pre-Deployment Model Weight Supply-Chain Scanner, Quantization Integrity "
            "Verifier & Cryptographic Attestation Engine."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # scan
    p_scan = sub.add_parser("scan", help="Static security & structural scan of a model artifact.")
    p_scan.add_argument("artifact", help="Path to .safetensors, .onnx, .pkl, .pt, or .bin file.")
    p_scan.add_argument("--format", choices=("json", "markdown"), default="json")
    p_scan.add_argument("--out", help="Optional output file path.")
    p_scan.set_defaults(func=_cmd_scan)

    # inspect-lora
    p_lora = sub.add_parser("inspect-lora", help="Detect backdoor/weight-norm anomalies in a LoRA adapter.")
    p_lora.add_argument("adapter", help="Path to LoRA .safetensors or .npz file.")
    p_lora.add_argument("--max-frob", type=float, default=12.0)
    p_lora.add_argument("--max-spectral", type=float, default=6.0)
    p_lora.add_argument("--max-top1", type=float, default=0.72)
    p_lora.add_argument("--max-kurtosis", type=float, default=12.0)
    p_lora.add_argument("--max-spike", type=float, default=9.0)
    p_lora.add_argument("--out", help="Optional output JSON path.")
    p_lora.set_defaults(func=_cmd_inspect_lora)

    # verify-quant
    p_quant = sub.add_parser("verify-quant", help="Verify quantization integrity against reference weights.")
    p_quant.add_argument("reference", help="Path to FP32/FP16 reference checkpoint (.safetensors/.npz).")
    p_quant.add_argument("quantized", help="Path to quantized checkpoint (.safetensors/.npz).")
    p_quant.add_argument("--scheme", default="INT8", help="Quantization scheme (INT8/INT4/FP8/AWQ/GPTQ).")
    p_quant.add_argument("--bits", type=int, default=8)
    p_quant.add_argument("--group-size", type=int, default=128)
    p_quant.add_argument("--asymmetric", action="store_true")
    p_quant.add_argument("--calibration-hash", default="")
    p_quant.add_argument("--out", help="Optional output JSON path.")
    p_quant.set_defaults(func=_cmd_verify_quant)

    # sign
    p_sign = sub.add_parser("sign", help="Sign a cryptographic Ed25519 + SHA-256 Merkle attestation.")
    p_sign.add_argument("--model-id", required=True)
    p_sign.add_argument("--model-version", default="1.0.0")
    p_sign.add_argument("--base-model", required=True)
    p_sign.add_argument("--dataset-hash", required=True)
    p_sign.add_argument("--tokenizer")
    p_sign.add_argument("--lora", action="append", help="LoRA adapter binding NAME=PATH (repeatable).")
    p_sign.add_argument("--extra", action="append", help="Extra artifact binding NAME=PATH (repeatable).")
    p_sign.add_argument("--quant-scheme", default="")
    p_sign.add_argument("--quant-bits", type=int, default=8)
    p_sign.add_argument("--quant-group-size", type=int, default=128)
    p_sign.add_argument("--calibration-hash", default="")
    p_sign.add_argument("--verdict", choices=("GO", "WARN", "NO_GO"), default="GO")
    p_sign.add_argument("--policy-name", default="production-strict-v1")
    p_sign.add_argument("--key-id", default="release-signer-ed25519")
    p_sign.add_argument("--private-key", help="Existing Ed25519 PKCS8 PEM private key.")
    p_sign.add_argument("--key-out", help="Write newly generated private key PEM to path.")
    p_sign.add_argument("--pub-out", help="Write newly generated public key PEM to path.")
    p_sign.add_argument("--out", help="Write signed attestation JSON to path.")
    p_sign.set_defaults(func=_cmd_sign)

    # verify
    p_ver = sub.add_parser("verify", help="Verify an Ed25519 attestation signature and Merkle root.")
    p_ver.add_argument("attestation", help="Path to attestation JSON.")
    p_ver.add_argument("--public-key", help="Pinned Ed25519 public key PEM.")
    p_ver.add_argument("--bind", action="append", help="Live artifact binding NAME=PATH (repeatable).")
    p_ver.set_defaults(func=_cmd_verify)

    # gate
    p_gate = sub.add_parser("gate", help="Run full pre-deployment admission gate.")
    p_gate.add_argument("--artifact", action="append", required=True, help="Artifact path (repeatable).")
    p_gate.add_argument("--lora", help="Optional LoRA adapter path.")
    p_gate.add_argument("--quant-ref", help="Optional reference checkpoint for quantization verification.")
    p_gate.add_argument("--quant-target", help="Optional quantized checkpoint for quantization verification.")
    p_gate.add_argument("--quant-scheme", default="INT8")
    p_gate.add_argument("--quant-bits", type=int, default=8)
    p_gate.add_argument("--attestation", help="Optional signed attestation JSON.")
    p_gate.add_argument("--public-key", help="Optional pinned Ed25519 public key PEM.")
    p_gate.add_argument("--bind", action="append", help="Live attestation file binding NAME=PATH.")
    p_gate.add_argument("--policy-name", default="production-strict-v1")
    p_gate.add_argument("--allow-pickle", action="store_true")
    p_gate.add_argument("--require-attestation", action="store_true")
    p_gate.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_gate.add_argument("--out-md", help="Write Markdown report to path.")
    p_gate.add_argument("--out-json", help="Write JSON report to path.")
    p_gate.set_defaults(func=_cmd_gate)

    # demo
    p_demo = sub.add_parser("demo", help="Run end-to-end demo suite and generate sample reports.")
    p_demo.add_argument("--report-dir", default="reports", help="Directory for generated reports.")
    p_demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
