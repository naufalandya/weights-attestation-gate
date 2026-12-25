"""Domain port protocols for dependency inversion.

Zero external I/O or third-party dependencies are permitted in this module.
"""

from __future__ import annotations

from typing import Protocol

from weights_gate.domain.models import (
    AttestationVerificationResult,
    GateDecision,
    GateVerdict,
    LoraInspectionReport,
    ModelAttestation,
    ProvenanceLineage,
    QuantizationReport,
    QuantizationSpec,
    ScanReport,
)
from weights_gate.domain.policies import LoraAnomalyThresholds, QuantizationThresholds


class DigestHasherPort(Protocol):
    """Computes cryptographic file digests and deterministic Merkle roots."""

    def sha256_file(self, path: str) -> str: ...

    def compute_merkle_root(self, component_digests: dict[str, str]) -> str: ...


class ArtifactScannerPort(Protocol):
    """Performs static security and structural inspection of a model artifact."""

    def scan(self, artifact_path: str) -> ScanReport: ...


class LoraInspectorPort(Protocol):
    """Inspects a LoRA adapter for weight-norm, spectral, and kurtosis backdoor anomalies."""

    def inspect(
        self,
        adapter_path: str,
        thresholds: LoraAnomalyThresholds | None = None,
    ) -> LoraInspectionReport: ...


class QuantizationVerifierPort(Protocol):
    """Compares reference and quantized checkpoints for fidelity and tampering."""

    def verify(
        self,
        reference_path: str,
        quantized_path: str,
        spec: QuantizationSpec,
        thresholds: QuantizationThresholds | None = None,
    ) -> QuantizationReport: ...


class AttestationServicePort(Protocol):
    """Generates Ed25519 keys, signs model attestations, and verifies signatures and Merkle roots."""

    def generate_keypair_pem(self) -> tuple[str, str]: ...

    def sign(
        self,
        lineage: ProvenanceLineage,
        component_digests: dict[str, str],
        gate_verdict: GateVerdict,
        policy_name: str,
        private_key_pem: str,
        issuer_key_id: str = "default-ed25519",
    ) -> ModelAttestation: ...

    def verify(
        self,
        attestation: ModelAttestation,
        public_key_pem: str | None = None,
        live_digests: dict[str, str] | None = None,
    ) -> AttestationVerificationResult: ...


class ReportRendererPort(Protocol):
    """Serializes domain reports and gate decisions into JSON or Markdown."""

    def render_decision_markdown(self, decision: GateDecision) -> str: ...

    def render_decision_json(self, decision: GateDecision) -> str: ...

    def render_attestation_json(self, attestation: ModelAttestation) -> str: ...
