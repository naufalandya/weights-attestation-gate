"""Pure domain entities, value objects, and verdicts.

Zero external I/O or third-party dependencies are permitted in this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Severity(str, Enum):
    """Normalized finding severity levels ordered from lowest to highest impact."""

    INFO = "INFO"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"

    @property
    def rank(self) -> int:
        order = {
            Severity.INFO: 0,
            Severity.LOW: 1,
            Severity.MEDIUM: 2,
            Severity.HIGH: 3,
            Severity.CRITICAL: 4,
        }
        return order[self]


class ArtifactFormat(str, Enum):
    """Supported model weight and serialization container formats."""

    PICKLE = "pickle"
    PYTORCH_ZIP = "pytorch_zip"
    SAFETENSORS = "safetensors"
    ONNX = "onnx"
    UNKNOWN = "unknown"


class GateVerdict(str, Enum):
    """Pre-deployment admission decision."""

    GO = "GO"
    WARN = "WARN"
    NO_GO = "NO_GO"


@dataclass(frozen=True)
class Finding:
    """Single security, structural, or integrity finding produced by an inspector."""

    rule_id: str
    category: str
    severity: Severity
    title: str
    detail: str
    location: str = ""
    remediation: str = ""


@dataclass(frozen=True)
class ScanReport:
    """Result of static security & structural inspection of a model artifact."""

    artifact_path: str
    artifact_format: ArtifactFormat
    sha256: str
    size_bytes: int
    findings: tuple[Finding, ...] = ()
    metadata: tuple[tuple[str, str], ...] = ()

    @property
    def max_severity(self) -> Severity | None:
        if not self.findings:
            return None
        return max((f.severity for f in self.findings), key=lambda s: s.rank)

    def metadata_dict(self) -> dict[str, str]:
        return dict(self.metadata)


@dataclass(frozen=True)
class LoraLayerMetrics:
    """Spectral, norm, and tail-distribution metrics for a single LoRA A/B layer pair."""

    layer_name: str
    rank: int
    a_frobenius_norm: float
    b_frobenius_norm: float
    delta_frobenius_norm: float
    delta_spectral_norm: float
    top1_energy_ratio: float
    excess_kurtosis: float
    spike_ratio: float
    anomalous: bool = False
    anomaly_reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class LoraInspectionReport:
    """Result of inspecting a LoRA adapter for backdoor / trojan weight-norm anomalies."""

    adapter_path: str
    sha256: str
    layer_count: int
    anomalous_layer_count: int
    layers: tuple[LoraLayerMetrics, ...] = ()
    findings: tuple[Finding, ...] = ()

    @property
    def passed(self) -> bool:
        return self.anomalous_layer_count == 0 and not any(
            f.severity in (Severity.HIGH, Severity.CRITICAL) for f in self.findings
        )


@dataclass(frozen=True)
class QuantizationSpec:
    """Metadata describing the quantization configuration applied to a model."""

    scheme: str  # e.g. INT8, INT4, FP8, AWQ, GPTQ, FP16, BF16
    bits: int
    group_size: int = 128
    symmetric: bool = True
    calibration_dataset_hash: str = ""


@dataclass(frozen=True)
class QuantizationLayerMetrics:
    """Per-tensor quantization fidelity and tampering-detection metrics."""

    tensor_name: str
    shape: tuple[int, ...]
    snr_db: float
    median_channel_snr_db: float
    cosine_similarity: float
    max_abs_delta: float
    mean_abs_delta: float
    tail_outlier_zscore: float
    outlier_fraction: float
    tampering_suspected: bool = False
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class QuantizationReport:
    """Result of comparing reference weights against a quantized checkpoint."""

    reference_path: str
    quantized_path: str
    spec: QuantizationSpec
    layer_count: int
    flagged_layer_count: int
    min_snr_db: float
    min_cosine_similarity: float
    max_abs_delta: float
    layers: tuple[QuantizationLayerMetrics, ...] = ()
    findings: tuple[Finding, ...] = ()

    @property
    def passed(self) -> bool:
        return self.flagged_layer_count == 0 and not any(
            f.severity in (Severity.HIGH, Severity.CRITICAL) for f in self.findings
        )


@dataclass(frozen=True)
class ProvenanceLineage:
    """Immutable supply-chain lineage record for a deployable model bundle."""

    model_id: str
    model_version: str
    base_model_digest: str
    dataset_lineage_hash: str
    tokenizer_digest: str = ""
    lora_adapter_digests: tuple[tuple[str, str], ...] = ()
    quantization_spec: QuantizationSpec | None = None
    extra_artifacts: tuple[tuple[str, str], ...] = ()

    def lora_digests_dict(self) -> dict[str, str]:
        return dict(self.lora_adapter_digests)

    def extra_artifacts_dict(self) -> dict[str, str]:
        return dict(self.extra_artifacts)


@dataclass(frozen=True)
class ModelAttestation:
    """Cryptographically signed model provenance and integrity attestation."""

    schema_version: str
    attestation_id: str
    issued_at_utc: str
    issuer_key_id: str
    lineage: ProvenanceLineage
    component_digests: tuple[tuple[str, str], ...]
    merkle_root: str
    gate_verdict: GateVerdict
    policy_name: str
    signature_b64: str = ""
    public_key_pem: str = ""

    def component_digests_dict(self) -> dict[str, str]:
        return dict(self.component_digests)


@dataclass(frozen=True)
class AttestationVerificationResult:
    """Outcome of verifying an attestation's Ed25519 signature, Merkle root, and component digests."""

    valid: bool
    signature_valid: bool
    merkle_root_valid: bool
    digests_matched: bool
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class GateDecision:
    """Final pre-deployment admission gate decision aggregating all inspections."""

    verdict: GateVerdict
    policy_name: str
    reasons: tuple[str, ...] = ()
    scan_reports: tuple[ScanReport, ...] = ()
    lora_report: LoraInspectionReport | None = None
    quantization_report: QuantizationReport | None = None
    attestation_verification: AttestationVerificationResult | None = None
    attestation_id: str = ""
    merkle_root: str = ""
    summary_metrics: tuple[tuple[str, str], ...] = field(default_factory=tuple)

    def all_findings(self) -> tuple[Finding, ...]:
        items: list[Finding] = []
        for report in self.scan_reports:
            items.extend(report.findings)
        if self.lora_report is not None:
            items.extend(self.lora_report.findings)
        if self.quantization_report is not None:
            items.extend(self.quantization_report.findings)
        return tuple(items)
