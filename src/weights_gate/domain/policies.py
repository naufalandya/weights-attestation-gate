"""Pure domain admission policies and evaluation logic.

Zero external I/O or third-party dependencies are permitted in this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from weights_gate.domain.models import (
    ArtifactFormat,
    AttestationVerificationResult,
    Finding,
    GateDecision,
    GateVerdict,
    LoraInspectionReport,
    QuantizationReport,
    ScanReport,
    Severity,
)


@dataclass(frozen=True)
class LoraAnomalyThresholds:
    """Envelope thresholds distinguishing clean LoRA adapters from trojaned adapters."""

    max_delta_frobenius_norm: float = 12.0
    max_delta_spectral_norm: float = 6.0
    max_top1_energy_ratio: float = 0.72
    max_excess_kurtosis: float = 12.0
    max_spike_ratio: float = 9.0
    max_cross_layer_zscore: float = 4.0


@dataclass(frozen=True)
class QuantizationThresholds:
    """Thresholds separating expected quantization noise from localized weight tampering."""

    min_snr_db: float = 28.0
    min_cosine_similarity: float = 0.995
    max_abs_delta: float = 0.08
    max_tail_outlier_zscore: float = 8.5
    max_channel_snr_drop_db: float = 10.0

    @classmethod
    def for_bits(cls, bits: int) -> QuantizationThresholds:
        """Return calibrated integrity thresholds appropriate for the quantization bit width."""
        if bits >= 16:
            return cls(
                min_snr_db=55.0,
                min_cosine_similarity=0.9999,
                max_abs_delta=0.01,
                max_tail_outlier_zscore=8.0,
                max_channel_snr_drop_db=8.0,
            )
        if bits >= 8:
            return cls(
                min_snr_db=28.0,
                min_cosine_similarity=0.997,
                max_abs_delta=0.06,
                max_tail_outlier_zscore=8.5,
                max_channel_snr_drop_db=10.0,
            )
        # 4-bit (INT4 / AWQ / GPTQ) has wider uniform quantization step but still rejects
        # localized tampering spikes and severe channel collapses.
        return cls(
            min_snr_db=14.0,
            min_cosine_similarity=0.98,
            max_abs_delta=0.35,
            max_tail_outlier_zscore=9.5,
            max_channel_snr_drop_db=10.0,
        )


@dataclass(frozen=True)
class AdmissionPolicy:
    """Pre-deployment policy controlling GO / WARN / NO_GO gate decisions."""

    name: str = "production-strict-v1"
    fail_on_severities: frozenset[Severity] = field(
        default_factory=lambda: frozenset({Severity.HIGH, Severity.CRITICAL})
    )
    warn_on_severities: frozenset[Severity] = field(
        default_factory=lambda: frozenset({Severity.MEDIUM})
    )
    allow_pickle_artifacts: bool = False
    require_valid_attestation: bool = False
    lora_thresholds: LoraAnomalyThresholds = field(default_factory=LoraAnomalyThresholds)
    quant_thresholds: QuantizationThresholds = field(default_factory=QuantizationThresholds)


class PolicyEvaluator:
    """Evaluates scan, LoRA, quantization, and attestation evidence against an AdmissionPolicy."""

    @staticmethod
    def evaluate(
        policy: AdmissionPolicy,
        scan_reports: tuple[ScanReport, ...] = (),
        lora_report: LoraInspectionReport | None = None,
        quantization_report: QuantizationReport | None = None,
        attestation_verification: AttestationVerificationResult | None = None,
        attestation_id: str = "",
        merkle_root: str = "",
    ) -> GateDecision:
        block_reasons: list[str] = []
        warn_reasons: list[str] = []

        all_findings: list[Finding] = []
        for report in scan_reports:
            all_findings.extend(report.findings)
            if not policy.allow_pickle_artifacts and report.artifact_format in (
                ArtifactFormat.PICKLE,
                ArtifactFormat.PYTORCH_ZIP,
            ):
                block_reasons.append(
                    f"Disallowed pickle-based artifact format ({report.artifact_format.value}): "
                    f"{report.artifact_path}"
                )

        if lora_report is not None:
            all_findings.extend(lora_report.findings)
            if lora_report.anomalous_layer_count > 0:
                block_reasons.append(
                    f"LoRA backdoor/weight-norm anomaly detected in "
                    f"{lora_report.anomalous_layer_count}/{lora_report.layer_count} layer(s)"
                )

        if quantization_report is not None:
            all_findings.extend(quantization_report.findings)
            if quantization_report.flagged_layer_count > 0:
                block_reasons.append(
                    f"Quantization integrity/tampering violation in "
                    f"{quantization_report.flagged_layer_count}/{quantization_report.layer_count} tensor(s)"
                )

        for finding in all_findings:
            if finding.severity in policy.fail_on_severities:
                block_reasons.append(
                    f"[{finding.severity.value}] {finding.rule_id}: {finding.title}"
                )
            elif finding.severity in policy.warn_on_severities:
                warn_reasons.append(
                    f"[{finding.severity.value}] {finding.rule_id}: {finding.title}"
                )

        if policy.require_valid_attestation:
            if attestation_verification is None:
                block_reasons.append("Policy requires a valid cryptographic attestation, but none was provided.")
            elif not attestation_verification.valid:
                detail = "; ".join(attestation_verification.errors) or "verification failed"
                block_reasons.append(f"Attestation verification failed: {detail}")
        elif attestation_verification is not None and not attestation_verification.valid:
            detail = "; ".join(attestation_verification.errors) or "verification failed"
            block_reasons.append(f"Provided attestation failed verification: {detail}")

        # Deduplicate while preserving deterministic ordering.
        unique_blocks = tuple(dict.fromkeys(block_reasons))
        unique_warns = tuple(dict.fromkeys(warn_reasons))

        if unique_blocks:
            verdict = GateVerdict.NO_GO
            reasons = unique_blocks
        elif unique_warns:
            verdict = GateVerdict.WARN
            reasons = unique_warns
        else:
            verdict = GateVerdict.GO
            reasons = ("All supply-chain, structural, weight-integrity, and attestation checks passed.",)

        severity_counts = {sev: 0 for sev in Severity}
        for f in all_findings:
            severity_counts[f.severity] += 1

        summary_metrics = (
            ("artifacts_scanned", str(len(scan_reports))),
            ("total_findings", str(len(all_findings))),
            ("critical_findings", str(severity_counts[Severity.CRITICAL])),
            ("high_findings", str(severity_counts[Severity.HIGH])),
            ("medium_findings", str(severity_counts[Severity.MEDIUM])),
            ("lora_anomalous_layers", str(lora_report.anomalous_layer_count if lora_report else 0)),
            (
                "quant_flagged_tensors",
                str(quantization_report.flagged_layer_count if quantization_report else 0),
            ),
            (
                "attestation_status",
                "VERIFIED"
                if (attestation_verification and attestation_verification.valid)
                else ("FAILED" if attestation_verification else "NOT_PROVIDED"),
            ),
        )

        return GateDecision(
            verdict=verdict,
            policy_name=policy.name,
            reasons=reasons,
            scan_reports=scan_reports,
            lora_report=lora_report,
            quantization_report=quantization_report,
            attestation_verification=attestation_verification,
            attestation_id=attestation_id,
            merkle_root=merkle_root,
            summary_metrics=summary_metrics,
        )
