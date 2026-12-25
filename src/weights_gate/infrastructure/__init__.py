"""Infrastructure adapters implementing domain ports."""

from weights_gate.infrastructure.attestation import (
    Ed25519AttestationService,
    attestation_from_dict,
    attestation_to_dict,
    load_attestation_json,
    save_attestation_json,
)
from weights_gate.infrastructure.composite_scanner import CompositeArtifactScanner
from weights_gate.infrastructure.hashing import Sha256DigestHasher
from weights_gate.infrastructure.lora_inspector import LoraAdapterInspector
from weights_gate.infrastructure.onnx_scanner import OnnxBinaryScanner
from weights_gate.infrastructure.pickle_scanner import PickleBytecodeScanner
from weights_gate.infrastructure.quant_verifier import QuantizationIntegrityVerifier
from weights_gate.infrastructure.reporting import (
    StructuredReportRenderer,
    decision_to_dict,
    lora_report_to_dict,
    quant_report_to_dict,
    scan_report_to_dict,
)
from weights_gate.infrastructure.safetensors_scanner import (
    SafeTensorsScanner,
    load_safetensors_numpy,
)

__all__ = [
    "CompositeArtifactScanner",
    "Ed25519AttestationService",
    "LoraAdapterInspector",
    "OnnxBinaryScanner",
    "PickleBytecodeScanner",
    "QuantizationIntegrityVerifier",
    "SafeTensorsScanner",
    "Sha256DigestHasher",
    "StructuredReportRenderer",
    "attestation_from_dict",
    "attestation_to_dict",
    "decision_to_dict",
    "load_attestation_json",
    "load_safetensors_numpy",
    "lora_report_to_dict",
    "quant_report_to_dict",
    "save_attestation_json",
    "scan_report_to_dict",
]
