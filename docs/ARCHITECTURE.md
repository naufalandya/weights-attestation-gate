# Architecture

`weights-attestation-gate` follows strict Clean Architecture with compile-time/AST-enforced dependency boundaries (`tests/test_architecture_boundary.py`).

## Layer Topology

```mermaid
flowchart TB
    CLI["interfaces/cli.py\n(CLI entrypoints & demo runner)"]
    UC["application/use_cases.py\n(ScanArtifact, InspectLoraAdapter, VerifyQuantization,\nSignAndVerifyAttestation, AdmissionGate)"]
    DOM["domain/\nmodels.py | policies.py | ports.py\n(ZERO I/O, ZERO third-party imports)"]
    INFRA["infrastructure/\npickle_scanner | safetensors_scanner | onnx_scanner\nlora_inspector | quant_verifier | attestation | hashing | reporting"]

    CLI --> UC
    CLI --> INFRA
    UC --> DOM
    INFRA --> DOM
```

## Dependency Rules (Enforced via AST Tests)

1. **`src/weights_gate/domain/`**
   - Contains only immutable value objects (`Finding`, `ScanReport`, `LoraLayerMetrics`, `QuantizationLayerMetrics`, `ModelAttestation`, `GateDecision`), domain policies (`AdmissionPolicy`, `LoraAnomalyThresholds`, `QuantizationThresholds`, `PolicyEvaluator`), and protocol interfaces (`ports.py`).
   - Strictly forbids `os`, `sys`, `pathlib`, `io`, `json`, `pickle`, `pickletools`, `struct`, `hashlib`, `subprocess`, `socket`, `numpy`, `torch`, `safetensors`, `cryptography`, and any import from `application`, `infrastructure`, or `interfaces`.
2. **`src/weights_gate/application/`**
   - Orchestrates the 5 security workflows (`ScanArtifactUseCase`, `InspectLoraAdapterUseCase`, `VerifyQuantizationUseCase`, `SignAndVerifyAttestationUseCase`, `AdmissionGateUseCase`) strictly through domain protocols (`ports.py`).
   - Never imports concrete infrastructure adapters or third-party frameworks.
3. **`src/weights_gate/infrastructure/`**
   - Implements all binary parsers, linear-algebra detectors, cryptographic primitives, and report renderers:
     - `pickle_scanner.py`: Static `pickletools.genops` bytecode disassembler with symbolic stack + memo simulation and ZIP/PyTorch container validation. Never calls `pickle.loads()`.
     - `safetensors_scanner.py`: Direct SafeTensors binary parser enforcing 8-byte header bounds, duplicate-key JSON rejection, offset overlap/bounds/length validation, `__metadata__` injection checks, and NaN/Inf/extreme-outlier numerical inspection.
     - `onnx_scanner.py`: Pure-Python protobuf wire-format decoder for ONNX `ModelProto`/`GraphProto`/`NodeProto`/`TensorProto`/`FunctionProto` (zero dependency on `onnx` runtime).
     - `lora_inspector.py`: Economy QR-accelerated spectral norm and rank-1 energy concentration analyzer for $\Delta W = B A$, plus Frobenius norm, excess kurtosis, spike ratio, and cross-layer robust z-score detection.
     - `quant_verifier.py`: Per-channel SNR (dB), cosine similarity, max abs delta, localized channel SNR drop, and MAD-based robust tail-outlier z-score detector comparing FP32/FP16 reference weights against INT8/INT4/FP8/AWQ/GPTQ checkpoints.
     - `hashing.py` & `attestation.py`: Streaming SHA-256 file digesting, domain-separated binary Merkle root (`leaf:` / `node:`), canonical JSON signing payload, and Ed25519 signature generation/verification via `cryptography`.
4. **`src/weights_gate/interfaces/`**
   - Thin CLI wiring (`scan`, `inspect-lora`, `verify-quant`, `sign`, `verify`, `gate`, `demo`) returning POSIX exit codes (`0` for `GO`/`WARN`, `2` for `NO_GO`/verification failure).
