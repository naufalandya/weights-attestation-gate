"""Cryptographic Attestation & Model Provenance Manifest using Ed25519 + SHA-256 Merkle Ledger."""

from __future__ import annotations

import base64
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

from weights_gate.domain.models import (
    AttestationVerificationResult,
    GateVerdict,
    ModelAttestation,
    ProvenanceLineage,
    QuantizationSpec,
)
from weights_gate.infrastructure.hashing import Sha256DigestHasher

ATTESTATION_SCHEMA_VERSION = "1.0.0"
SIGNING_DOMAIN_PREFIX = b"weights-attestation-gate:ed25519:v1:"


def _lineage_to_dict(lineage: ProvenanceLineage) -> dict[str, Any]:
    quant: dict[str, Any] | None = None
    if lineage.quantization_spec is not None:
        qs = lineage.quantization_spec
        quant = {
            "scheme": qs.scheme,
            "bits": qs.bits,
            "group_size": qs.group_size,
            "symmetric": qs.symmetric,
            "calibration_dataset_hash": qs.calibration_dataset_hash,
        }
    return {
        "model_id": lineage.model_id,
        "model_version": lineage.model_version,
        "base_model_digest": lineage.base_model_digest,
        "dataset_lineage_hash": lineage.dataset_lineage_hash,
        "tokenizer_digest": lineage.tokenizer_digest,
        "lora_adapter_digests": dict(sorted(lineage.lora_adapter_digests)),
        "quantization_spec": quant,
        "extra_artifacts": dict(sorted(lineage.extra_artifacts)),
    }


def _lineage_from_dict(data: dict[str, Any]) -> ProvenanceLineage:
    qraw = data.get("quantization_spec")
    qspec = None
    if isinstance(qraw, dict):
        qspec = QuantizationSpec(
            scheme=str(qraw["scheme"]),
            bits=int(qraw["bits"]),
            group_size=int(qraw.get("group_size", 128)),
            symmetric=bool(qraw.get("symmetric", True)),
            calibration_dataset_hash=str(qraw.get("calibration_dataset_hash", "")),
        )
    lora_map = data.get("lora_adapter_digests") or {}
    extra_map = data.get("extra_artifacts") or {}
    return ProvenanceLineage(
        model_id=str(data["model_id"]),
        model_version=str(data["model_version"]),
        base_model_digest=str(data["base_model_digest"]),
        dataset_lineage_hash=str(data["dataset_lineage_hash"]),
        tokenizer_digest=str(data.get("tokenizer_digest", "")),
        lora_adapter_digests=tuple(sorted((str(k), str(v)) for k, v in lora_map.items())),
        quantization_spec=qspec,
        extra_artifacts=tuple(sorted((str(k), str(v)) for k, v in extra_map.items())),
    )


def attestation_to_dict(attestation: ModelAttestation) -> dict[str, Any]:
    return {
        "schema_version": attestation.schema_version,
        "attestation_id": attestation.attestation_id,
        "issued_at_utc": attestation.issued_at_utc,
        "issuer_key_id": attestation.issuer_key_id,
        "lineage": _lineage_to_dict(attestation.lineage),
        "component_digests": dict(sorted(attestation.component_digests)),
        "merkle_root": attestation.merkle_root,
        "gate_verdict": attestation.gate_verdict.value,
        "policy_name": attestation.policy_name,
        "signature_b64": attestation.signature_b64,
        "public_key_pem": attestation.public_key_pem,
    }


def attestation_from_dict(data: dict[str, Any]) -> ModelAttestation:
    comp = data.get("component_digests") or {}
    return ModelAttestation(
        schema_version=str(data["schema_version"]),
        attestation_id=str(data["attestation_id"]),
        issued_at_utc=str(data["issued_at_utc"]),
        issuer_key_id=str(data["issuer_key_id"]),
        lineage=_lineage_from_dict(data["lineage"]),
        component_digests=tuple(sorted((str(k), str(v)) for k, v in comp.items())),
        merkle_root=str(data["merkle_root"]),
        gate_verdict=GateVerdict(str(data["gate_verdict"])),
        policy_name=str(data["policy_name"]),
        signature_b64=str(data.get("signature_b64", "")),
        public_key_pem=str(data.get("public_key_pem", "")),
    )


def save_attestation_json(attestation: ModelAttestation, path: str) -> None:
    Path(path).write_text(
        json.dumps(attestation_to_dict(attestation), indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )


def load_attestation_json(path: str) -> ModelAttestation:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return attestation_from_dict(raw)


def _canonical_signing_bytes(attestation: ModelAttestation) -> bytes:
    """Produce deterministic canonical JSON bytes for Ed25519 signing/verification."""
    payload = attestation_to_dict(attestation)
    payload.pop("signature_b64", None)
    payload.pop("public_key_pem", None)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return SIGNING_DOMAIN_PREFIX + canonical.encode("utf-8")


class Ed25519AttestationService:
    """Implements AttestationServicePort using Ed25519 signatures and SHA-256 Merkle roots."""

    def __init__(self, hasher: Sha256DigestHasher | None = None) -> None:
        self._hasher = hasher or Sha256DigestHasher()

    def generate_keypair_pem(self) -> tuple[str, str]:
        private_key = ed25519.Ed25519PrivateKey.generate()
        public_key = private_key.public_key()

        priv_pem = private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        ).decode("utf-8")
        pub_pem = public_key.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        ).decode("utf-8")
        return priv_pem, pub_pem

    def sign(
        self,
        lineage: ProvenanceLineage,
        component_digests: dict[str, str],
        gate_verdict: GateVerdict,
        policy_name: str,
        private_key_pem: str,
        issuer_key_id: str = "default-ed25519",
    ) -> ModelAttestation:
        loaded = serialization.load_pem_private_key(
            private_key_pem.encode("utf-8"), password=None
        )
        if not isinstance(loaded, ed25519.Ed25519PrivateKey):
            raise TypeError("Signing key must be an Ed25519 private key.")

        sorted_digests = dict(sorted(component_digests.items()))
        merkle_root = self._hasher.compute_merkle_root(sorted_digests)
        pub_pem = loaded.public_key().public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        ).decode("utf-8")

        unsigned = ModelAttestation(
            schema_version=ATTESTATION_SCHEMA_VERSION,
            attestation_id=f"att-{uuid.uuid4().hex[:16]}",
            issued_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            issuer_key_id=issuer_key_id,
            lineage=lineage,
            component_digests=tuple(sorted_digests.items()),
            merkle_root=merkle_root,
            gate_verdict=gate_verdict,
            policy_name=policy_name,
            signature_b64="",
            public_key_pem=pub_pem,
        )

        signature = loaded.sign(_canonical_signing_bytes(unsigned))
        sig_b64 = base64.b64encode(signature).decode("ascii")

        return ModelAttestation(
            schema_version=unsigned.schema_version,
            attestation_id=unsigned.attestation_id,
            issued_at_utc=unsigned.issued_at_utc,
            issuer_key_id=unsigned.issuer_key_id,
            lineage=unsigned.lineage,
            component_digests=unsigned.component_digests,
            merkle_root=unsigned.merkle_root,
            gate_verdict=unsigned.gate_verdict,
            policy_name=unsigned.policy_name,
            signature_b64=sig_b64,
            public_key_pem=pub_pem,
        )

    def verify(
        self,
        attestation: ModelAttestation,
        public_key_pem: str | None = None,
        live_digests: dict[str, str] | None = None,
    ) -> AttestationVerificationResult:
        errors: list[str] = []

        # 1. Verify Merkle root over component_digests.
        comp_dict = attestation.component_digests_dict()
        expected_merkle = self._hasher.compute_merkle_root(comp_dict)
        merkle_valid = expected_merkle == attestation.merkle_root
        if not merkle_valid:
            errors.append(
                f"Merkle root mismatch: attested={attestation.merkle_root}, recomputed={expected_merkle}"
            )

        # 2. Verify lineage consistency with component_digests ledger.
        if comp_dict.get("base_model") and comp_dict["base_model"] != attestation.lineage.base_model_digest:
            merkle_valid = False
            errors.append("Lineage base_model_digest does not match component_digests['base_model'].")
        if (
            comp_dict.get("dataset_lineage")
            and comp_dict["dataset_lineage"] != attestation.lineage.dataset_lineage_hash
        ):
            merkle_valid = False
            errors.append(
                "Lineage dataset_lineage_hash does not match component_digests['dataset_lineage']."
            )

        # 3. Verify Ed25519 signature.
        sig_valid = False
        pem_to_use = public_key_pem or attestation.public_key_pem
        if not pem_to_use:
            errors.append("No Ed25519 public key supplied or embedded in attestation.")
        elif not attestation.signature_b64:
            errors.append("Attestation is missing signature_b64.")
        else:
            try:
                pub_obj = serialization.load_pem_public_key(pem_to_use.encode("utf-8"))
                if not isinstance(pub_obj, ed25519.Ed25519PublicKey):
                    errors.append("Verification key is not an Ed25519 public key.")
                else:
                    sig_bytes = base64.b64decode(attestation.signature_b64, validate=True)
                    pub_obj.verify(sig_bytes, _canonical_signing_bytes(attestation))
                    sig_valid = True
            except InvalidSignature:
                errors.append("Ed25519 cryptographic signature is invalid (payload or signature tampered).")
            except Exception as exc:
                errors.append(f"Signature verification error: {exc}")

        # 4. Verify live artifact digests against attested ledger when supplied.
        digests_matched = True
        if live_digests:
            for name, actual_digest in sorted(live_digests.items()):
                attested_digest = comp_dict.get(name)
                if attested_digest is None:
                    digests_matched = False
                    errors.append(f"Live component '{name}' is absent from attested component_digests.")
                elif attested_digest.lower() != actual_digest.lower():
                    digests_matched = False
                    errors.append(
                        f"Digest mismatch for '{name}': attested={attested_digest[:16]}..., "
                        f"actual={actual_digest[:16]}..."
                    )

        overall_valid = sig_valid and merkle_valid and digests_matched and len(errors) == 0
        return AttestationVerificationResult(
            valid=overall_valid,
            signature_valid=sig_valid,
            merkle_root_valid=merkle_valid,
            digests_matched=digests_matched,
            errors=tuple(errors),
        )
