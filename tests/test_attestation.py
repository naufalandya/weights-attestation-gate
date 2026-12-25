"""Tests for Ed25519 Cryptographic Attestation & SHA-256 Merkle Provenance Ledger."""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path

from weights_gate.application.use_cases import SignAndVerifyAttestationUseCase
from weights_gate.domain.models import GateVerdict, QuantizationSpec
from weights_gate.infrastructure.attestation import (
    Ed25519AttestationService,
    load_attestation_json,
    save_attestation_json,
)
from weights_gate.infrastructure.hashing import Sha256DigestHasher


def _make_use_case() -> SignAndVerifyAttestationUseCase:
    hasher = Sha256DigestHasher()
    service = Ed25519AttestationService(hasher)
    return SignAndVerifyAttestationUseCase(service, hasher)


def test_ed25519_sign_save_load_and_verify_succeeds(tmp_path: Path) -> None:
    base_model = tmp_path / "base.safetensors"
    base_model.write_bytes(b"base-weights-bytes-v1")
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text('{"vocab_size": 32000}', encoding="utf-8")
    lora = tmp_path / "lora.safetensors"
    lora.write_bytes(b"lora-adapter-bytes-v1")

    uc = _make_use_case()
    priv_pem, pub_pem = uc.generate_keypair()

    att = uc.build_and_sign(
        model_id="org/verified-model",
        model_version="2.0.0",
        base_model_path=str(base_model),
        dataset_lineage_hash=hashlib.sha256(b"dataset-manifest-v2").hexdigest(),
        private_key_pem=priv_pem,
        gate_verdict=GateVerdict.GO,
        tokenizer_path=str(tokenizer),
        lora_adapter_paths={"finance": str(lora)},
        quantization_spec=QuantizationSpec(scheme="FP8", bits=8, group_size=128),
    )

    out_file = tmp_path / "attestation.json"
    save_attestation_json(att, str(out_file))
    reloaded = load_attestation_json(str(out_file))

    result = uc.verify(
        reloaded,
        public_key_pem=pub_pem,
        artifact_paths_to_check={
            "base_model": str(base_model),
            "tokenizer": str(tokenizer),
            "lora:finance": str(lora),
        },
    )
    assert result.valid is True
    assert result.signature_valid is True
    assert result.merkle_root_valid is True
    assert result.digests_matched is True
    assert len(reloaded.merkle_root) == 64


def test_rejects_tampered_payload_signature_and_modified_weights(tmp_path: Path) -> None:
    base_model = tmp_path / "base.safetensors"
    base_model.write_bytes(b"original-weights")

    uc = _make_use_case()
    priv_pem, pub_pem = uc.generate_keypair()
    _, wrong_pub_pem = uc.generate_keypair()

    att = uc.build_and_sign(
        model_id="org/model",
        model_version="1.0.0",
        base_model_path=str(base_model),
        dataset_lineage_hash=hashlib.sha256(b"ds").hexdigest(),
        private_key_pem=priv_pem,
    )

    # 1. Payload tampered (changed gate_verdict / policy_name)
    tampered_payload = dataclasses.replace(att, policy_name="bypassed-policy")
    res_payload = uc.verify(tampered_payload, public_key_pem=pub_pem)
    assert res_payload.valid is False
    assert res_payload.signature_valid is False

    # 2. Signature tampered
    bad_sig = "A" * len(att.signature_b64)
    tampered_sig = dataclasses.replace(att, signature_b64=bad_sig)
    res_sig = uc.verify(tampered_sig, public_key_pem=pub_pem)
    assert res_sig.valid is False
    assert res_sig.signature_valid is False

    # 3. Wrong public key
    res_wrong_key = uc.verify(att, public_key_pem=wrong_pub_pem)
    assert res_wrong_key.valid is False
    assert res_wrong_key.signature_valid is False

    # 4. Live artifact file mutated after signing
    base_model.write_bytes(b"poisoned-weights-after-signing")
    res_live = uc.verify(
        att,
        public_key_pem=pub_pem,
        artifact_paths_to_check={"base_model": str(base_model)},
    )
    assert res_live.valid is False
    assert res_live.signature_valid is True
    assert res_live.digests_matched is False


def test_merkle_root_is_deterministic_and_order_independent() -> None:
    hasher = Sha256DigestHasher()
    d1 = {"b": "2222", "a": "1111", "c": "3333"}
    d2 = {"c": "3333", "a": "1111", "b": "2222"}
    assert hasher.compute_merkle_root(d1) == hasher.compute_merkle_root(d2)
    assert hasher.compute_merkle_root(d1) != hasher.compute_merkle_root({"a": "1111", "b": "2222", "c": "9999"})
