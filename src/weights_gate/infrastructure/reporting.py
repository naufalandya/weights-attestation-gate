"""JSON and Markdown report renderers for scan, LoRA, quantization, and admission gate results."""

from __future__ import annotations

import json
from typing import Any

from weights_gate.domain.models import (
    Finding,
    GateDecision,
    LoraInspectionReport,
    ModelAttestation,
    QuantizationReport,
    ScanReport,
)
from weights_gate.infrastructure.attestation import attestation_to_dict


def finding_to_dict(finding: Finding) -> dict[str, Any]:
    return {
        "rule_id": finding.rule_id,
        "category": finding.category,
        "severity": finding.severity.value,
        "title": finding.title,
        "detail": finding.detail,
        "location": finding.location,
        "remediation": finding.remediation,
    }


def scan_report_to_dict(report: ScanReport) -> dict[str, Any]:
    return {
        "artifact_path": report.artifact_path,
        "artifact_format": report.artifact_format.value,
        "sha256": report.sha256,
        "size_bytes": report.size_bytes,
        "max_severity": report.max_severity.value if report.max_severity else "NONE",
        "metadata": report.metadata_dict(),
        "findings": [finding_to_dict(f) for f in report.findings],
    }


def lora_report_to_dict(report: LoraInspectionReport) -> dict[str, Any]:
    return {
        "adapter_path": report.adapter_path,
        "sha256": report.sha256,
        "layer_count": report.layer_count,
        "anomalous_layer_count": report.anomalous_layer_count,
        "passed": report.passed,
        "layers": [
            {
                "layer_name": m.layer_name,
                "rank": m.rank,
                "a_frobenius_norm": m.a_frobenius_norm,
                "b_frobenius_norm": m.b_frobenius_norm,
                "delta_frobenius_norm": m.delta_frobenius_norm,
                "delta_spectral_norm": m.delta_spectral_norm,
                "top1_energy_ratio": m.top1_energy_ratio,
                "excess_kurtosis": m.excess_kurtosis,
                "spike_ratio": m.spike_ratio,
                "anomalous": m.anomalous,
                "anomaly_reasons": list(m.anomaly_reasons),
            }
            for m in report.layers
        ],
        "findings": [finding_to_dict(f) for f in report.findings],
    }


def quant_report_to_dict(report: QuantizationReport) -> dict[str, Any]:
    return {
        "reference_path": report.reference_path,
        "quantized_path": report.quantized_path,
        "spec": {
            "scheme": report.spec.scheme,
            "bits": report.spec.bits,
            "group_size": report.spec.group_size,
            "symmetric": report.spec.symmetric,
            "calibration_dataset_hash": report.spec.calibration_dataset_hash,
        },
        "layer_count": report.layer_count,
        "flagged_layer_count": report.flagged_layer_count,
        "min_snr_db": report.min_snr_db,
        "min_cosine_similarity": report.min_cosine_similarity,
        "max_abs_delta": report.max_abs_delta,
        "passed": report.passed,
        "layers": [
            {
                "tensor_name": m.tensor_name,
                "shape": list(m.shape),
                "snr_db": m.snr_db,
                "median_channel_snr_db": m.median_channel_snr_db,
                "cosine_similarity": m.cosine_similarity,
                "max_abs_delta": m.max_abs_delta,
                "mean_abs_delta": m.mean_abs_delta,
                "tail_outlier_zscore": m.tail_outlier_zscore,
                "outlier_fraction": m.outlier_fraction,
                "tampering_suspected": m.tampering_suspected,
                "reasons": list(m.reasons),
            }
            for m in report.layers
        ],
        "findings": [finding_to_dict(f) for f in report.findings],
    }


def decision_to_dict(decision: GateDecision) -> dict[str, Any]:
    att = decision.attestation_verification
    return {
        "verdict": decision.verdict.value,
        "policy_name": decision.policy_name,
        "reasons": list(decision.reasons),
        "attestation_id": decision.attestation_id,
        "merkle_root": decision.merkle_root,
        "summary_metrics": dict(decision.summary_metrics),
        "attestation_verification": (
            {
                "valid": att.valid,
                "signature_valid": att.signature_valid,
                "merkle_root_valid": att.merkle_root_valid,
                "digests_matched": att.digests_matched,
                "errors": list(att.errors),
            }
            if att is not None
            else None
        ),
        "scan_reports": [scan_report_to_dict(r) for r in decision.scan_reports],
        "lora_report": lora_report_to_dict(decision.lora_report) if decision.lora_report else None,
        "quantization_report": (
            quant_report_to_dict(decision.quantization_report)
            if decision.quantization_report
            else None
        ),
    }


class StructuredReportRenderer:
    """Implements ReportRendererPort for JSON and Markdown outputs."""

    def render_decision_json(self, decision: GateDecision) -> str:
        return json.dumps(decision_to_dict(decision), indent=2) + "\n"

    def render_attestation_json(self, attestation: ModelAttestation) -> str:
        return json.dumps(attestation_to_dict(attestation), indent=2) + "\n"

    def render_scan_markdown(self, report: ScanReport) -> str:
        lines = [
            f"### Artifact Scan: `{report.artifact_path}`",
            "",
            f"- **Format:** `{report.artifact_format.value}`",
            f"- **Size:** `{report.size_bytes}` bytes",
            f"- **SHA-256:** `{report.sha256}`",
            f"- **Findings:** `{len(report.findings)}`",
            "",
        ]
        if report.findings:
            lines.append("| Rule | Severity | Category | Title | Location |")
            lines.append("| --- | --- | --- | --- | --- |")
            for f in report.findings:
                lines.append(
                    f"| `{f.rule_id}` | **{f.severity.value}** | `{f.category}` | {f.title} | `{f.location}` |"
                )
            lines.append("")
        return "\n".join(lines)

    def render_decision_markdown(self, decision: GateDecision) -> str:
        lines = [
            f"# Admission Gate Report — `{decision.verdict.value}`",
            "",
            f"- **Policy:** `{decision.policy_name}`",
            f"- **Verdict:** **{decision.verdict.value}**",
        ]
        if decision.attestation_id:
            lines.append(f"- **Attestation ID:** `{decision.attestation_id}`")
        if decision.merkle_root:
            lines.append(f"- **Merkle Root (SHA-256):** `{decision.merkle_root}`")

        lines.extend(["", "## Decision Reasons", ""])
        for reason in decision.reasons:
            lines.append(f"- {reason}")

        lines.extend(["", "## Summary Metrics", "", "| Metric | Value |", "| --- | --- |"])
        for k, v in decision.summary_metrics:
            lines.append(f"| `{k}` | `{v}` |")

        if decision.scan_reports:
            lines.extend(["", "## Static Artifact Scans", ""])
            for sr in decision.scan_reports:
                lines.append(self.render_scan_markdown(sr))

        if decision.lora_report is not None:
            lr = decision.lora_report
            lines.extend(
                [
                    "## LoRA Adapter Backdoor & Weight-Norm Inspection",
                    "",
                    f"- **Adapter:** `{lr.adapter_path}`",
                    f"- **Layers Analyzed:** `{lr.layer_count}` (`{lr.anomalous_layer_count}` anomalous)",
                    f"- **Status:** `{'PASS' if lr.passed else 'FAIL'}`",
                    "",
                    "| Layer | Rank | Delta Frob | Spectral Norm | Top-1 Energy | Excess Kurtosis | Spike Ratio | Status |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
                ]
            )
            for m in lr.layers:
                status = "ANOMALOUS" if m.anomalous else "CLEAN"
                lines.append(
                    f"| `{m.layer_name}` | {m.rank} | {m.delta_frobenius_norm:.3f} | "
                    f"{m.delta_spectral_norm:.3f} | {m.top1_energy_ratio:.3f} | "
                    f"{m.excess_kurtosis:.2f} | {m.spike_ratio:.2f} | **{status}** |"
                )
            lines.append("")

        if decision.quantization_report is not None:
            qr = decision.quantization_report
            lines.extend(
                [
                    "## Quantization Integrity & Tampering Verification",
                    "",
                    f"- **Scheme:** `{qr.spec.scheme}` (`{qr.spec.bits}`-bit, group_size=`{qr.spec.group_size}`)",
                    f"- **Tensors Checked:** `{qr.layer_count}` (`{qr.flagged_layer_count}` flagged)",
                    f"- **Worst-Case Channel SNR:** `{qr.min_snr_db:.2f} dB`",
                    f"- **Min Cosine Similarity:** `{qr.min_cosine_similarity:.6f}`",
                    f"- **Max Abs Delta:** `{qr.max_abs_delta:.6f}`",
                    f"- **Status:** `{'PASS' if qr.passed else 'FAIL'}`",
                    "",
                    "| Tensor | Shape | Min Ch SNR (dB) | Med Ch SNR (dB) | Cosine Sim | Max Delta | Tail Z-Score | Status |",
                    "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
                ]
            )
            for m in qr.layers:
                status = "TAMPER_SUSPECTED" if m.tampering_suspected else "CLEAN"
                lines.append(
                    f"| `{m.tensor_name}` | `{list(m.shape)}` | {m.snr_db:.2f} | "
                    f"{m.median_channel_snr_db:.2f} | {m.cosine_similarity:.6f} | "
                    f"{m.max_abs_delta:.5f} | {m.tail_outlier_zscore:.2f} | **{status}** |"
                )
            lines.append("")

        if decision.attestation_verification is not None:
            av = decision.attestation_verification
            lines.extend(
                [
                    "## Cryptographic Attestation Verification",
                    "",
                    f"- **Overall Valid:** `{av.valid}`",
                    f"- **Ed25519 Signature Valid:** `{av.signature_valid}`",
                    f"- **Merkle Root Valid:** `{av.merkle_root_valid}`",
                    f"- **Live Component Digests Matched:** `{av.digests_matched}`",
                ]
            )
            if av.errors:
                lines.append("- **Errors:**")
                for err in av.errors:
                    lines.append(f"  - {err}")
            lines.append("")

        return "\n".join(lines).rstrip() + "\n"
