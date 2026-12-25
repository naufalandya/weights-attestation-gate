"""Application use-cases implementing dependency-inverted security workflows.

This module imports ONLY from weights_gate.domain and pure stdlib types.
"""

from __future__ import annotations

from dataclasses import dataclass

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
from weights_gate.domain.policies import (
    AdmissionPolicy,
    LoraAnomalyThresholds,
    PolicyEvaluator,
    QuantizationThresholds,
)
from weights_gate.domain.ports import (
    ArtifactScannerPort,
    AttestationServicePort,
    DigestHasherPort,
    LoraInspectorPort,
    QuantizationVerifierPort,
)


class ScanArtifactUseCase:
    """Runs static security & structural verification on one or more model weight files."""

    def __init__(self, scanner: ArtifactScannerPort) -> None:
        self._scanner = scanner

    def execute(self, artifact_path: str) -> ScanReport:
        return self._scanner.scan(artifact_path)

    def execute_many(self, artifact_paths: tuple[str, ...] | list[str]) -> tuple[ScanReport, ...]:
        return tuple(self._scanner.scan(path) for path in artifact_paths)


class InspectLoraAdapterUseCase:
    """Runs spectral, weight-norm, and tail-kurtosis anomaly checks on a LoRA adapter."""

    def __init__(self, inspector: LoraInspectorPort) -> None:
        self._inspector = inspector

    def execute(
        self,
        adapter_path: str,
        thresholds: LoraAnomalyThresholds | None = None,
    ) -> LoraInspectionReport:
        return self._inspector.inspect(
            adapter_path=adapter_path,
            thresholds=thresholds or LoraAnomalyThresholds(),
        )


class VerifyQuantizationUseCase:
    """Compares FP32/FP16 reference weights against quantized checkpoints for tampering."""

    def __init__(self, verifier: QuantizationVerifierPort) -> None:
        self._verifier = verifier

    def execute(
        self,
        reference_path: str,
        quantized_path: str,
        spec: QuantizationSpec,
        thresholds: QuantizationThresholds | None = None,
    ) -> QuantizationReport:
        resolved = thresholds or QuantizationThresholds.for_bits(spec.bits)
        return self._verifier.verify(
            reference_path=reference_path,
            quantized_path=quantized_path,
            spec=spec,
            thresholds=resolved,
        )


class SignAndVerifyAttestationUseCase:
    """Builds SHA-256 component digests, signs Ed25519 attestations, and verifies provenance."""

    def __init__(
        self,
        attestation_service: AttestationServicePort,
        hasher: DigestHasherPort,
    ) -> None:
        self._service = attestation_service
        self._hasher = hasher

    def generate_keypair(self) -> tuple[str, str]:
        return self._service.generate_keypair_pem()

    def build_and_sign(
        self,
        model_id: str,
        model_version: str,
        base_model_path: str,
        dataset_lineage_hash: str,
        private_key_pem: str,
        gate_verdict: GateVerdict = GateVerdict.GO,
        policy_name: str = "production-strict-v1",
        issuer_key_id: str = "release-signer-ed25519",
        tokenizer_path: str | None = None,
        lora_adapter_paths: dict[str, str] | None = None,
        quantization_spec: QuantizationSpec | None = None,
        extra_artifact_paths: dict[str, str] | None = None,
    ) -> ModelAttestation:
        base_digest = self._hasher.sha256_file(base_model_path)
        component_digests: dict[str, str] = {
            "base_model": base_digest,
            "dataset_lineage": dataset_lineage_hash,
        }

        tokenizer_digest = ""
        if tokenizer_path:
            tokenizer_digest = self._hasher.sha256_file(tokenizer_path)
            component_digests["tokenizer"] = tokenizer_digest

        lora_digests: list[tuple[str, str]] = []
        if lora_adapter_paths:
            for name, path in sorted(lora_adapter_paths.items()):
                digest = self._hasher.sha256_file(path)
                lora_digests.append((name, digest))
                component_digests[f"lora:{name}"] = digest

        extra_digests: list[tuple[str, str]] = []
        if extra_artifact_paths:
            for name, path in sorted(extra_artifact_paths.items()):
                digest = self._hasher.sha256_file(path)
                extra_digests.append((name, digest))
                component_digests[f"artifact:{name}"] = digest

        if quantization_spec is not None and quantization_spec.calibration_dataset_hash:
            component_digests["quantization_calibration_dataset"] = (
                quantization_spec.calibration_dataset_hash
            )

        lineage = ProvenanceLineage(
            model_id=model_id,
            model_version=model_version,
            base_model_digest=base_digest,
            dataset_lineage_hash=dataset_lineage_hash,
            tokenizer_digest=tokenizer_digest,
            lora_adapter_digests=tuple(lora_digests),
            quantization_spec=quantization_spec,
            extra_artifacts=tuple(extra_digests),
        )

        return self._service.sign(
            lineage=lineage,
            component_digests=component_digests,
            gate_verdict=gate_verdict,
            policy_name=policy_name,
            private_key_pem=private_key_pem,
            issuer_key_id=issuer_key_id,
        )

    def verify(
        self,
        attestation: ModelAttestation,
        public_key_pem: str | None = None,
        artifact_paths_to_check: dict[str, str] | None = None,
    ) -> AttestationVerificationResult:
        live_digests: dict[str, str] | None = None
        if artifact_paths_to_check:
            live_digests = {
                name: self._hasher.sha256_file(path)
                for name, path in sorted(artifact_paths_to_check.items())
            }
        return self._service.verify(
            attestation=attestation,
            public_key_pem=public_key_pem,
            live_digests=live_digests,
        )


@dataclass(frozen=True)
class AdmissionGateRequest:
    """Inputs to a full pre-deployment admission gate evaluation."""

    artifact_paths: tuple[str, ...]
    policy: AdmissionPolicy = AdmissionPolicy()
    lora_adapter_path: str | None = None
    quant_reference_path: str | None = None
    quant_target_path: str | None = None
    quant_spec: QuantizationSpec | None = None
    attestation: ModelAttestation | None = None
    attestation_public_key_pem: str | None = None
    attestation_file_bindings: dict[str, str] | None = None


class AdmissionGateUseCase:
    """End-to-end pre-deployment admission gate producing a GO / WARN / NO_GO decision."""

    def __init__(
        self,
        scanner: ArtifactScannerPort,
        lora_inspector: LoraInspectorPort,
        quant_verifier: QuantizationVerifierPort,
        attestation_service: AttestationServicePort,
        hasher: DigestHasherPort,
    ) -> None:
        self._scan_uc = ScanArtifactUseCase(scanner)
        self._lora_uc = InspectLoraAdapterUseCase(lora_inspector)
        self._quant_uc = VerifyQuantizationUseCase(quant_verifier)
        self._attest_uc = SignAndVerifyAttestationUseCase(attestation_service, hasher)

    def execute(self, request: AdmissionGateRequest) -> GateDecision:
        scan_reports = self._scan_uc.execute_many(request.artifact_paths)

        lora_report: LoraInspectionReport | None = None
        if request.lora_adapter_path:
            lora_report = self._lora_uc.execute(
                adapter_path=request.lora_adapter_path,
                thresholds=request.policy.lora_thresholds,
            )

        quant_report: QuantizationReport | None = None
        if request.quant_reference_path and request.quant_target_path:
            spec = request.quant_spec or QuantizationSpec(scheme="INT8", bits=8)
            quant_thresholds = QuantizationThresholds.for_bits(spec.bits)
            quant_report = self._quant_uc.execute(
                reference_path=request.quant_reference_path,
                quantized_path=request.quant_target_path,
                spec=spec,
                thresholds=quant_thresholds,
            )

        attestation_result: AttestationVerificationResult | None = None
        attestation_id = ""
        merkle_root = ""
        if request.attestation is not None:
            attestation_id = request.attestation.attestation_id
            merkle_root = request.attestation.merkle_root
            attestation_result = self._attest_uc.verify(
                attestation=request.attestation,
                public_key_pem=request.attestation_public_key_pem,
                artifact_paths_to_check=request.attestation_file_bindings,
            )

        return PolicyEvaluator.evaluate(
            policy=request.policy,
            scan_reports=scan_reports,
            lora_report=lora_report,
            quantization_report=quant_report,
            attestation_verification=attestation_result,
            attestation_id=attestation_id,
            merkle_root=merkle_root,
        )
