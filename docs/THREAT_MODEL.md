# Threat Model

`weights-attestation-gate` acts as a pre-deployment security gate between model training/acquisition (external hubs, fine-tuning pipelines, third-party quantization jobs) and production inference infrastructure.

## Assets Protected

1. **Inference Hosts & Serving Clusters**: Protected against arbitrary code execution (RCE) and arbitrary host file reads during model deserialization.
2. **Model Behavioral Integrity**: Protected against backdoored LoRA adapters and weight-tampered quantized checkpoints that preserve benign benchmark metrics while embedding hidden triggers.
3. **Artifact Provenance & Release Lineage**: Protected against silent checkpoint substitution, unattested adapters, or tampered release manifests between CI/CD and serving nodes.

## Threat Matrix & Controls

| Threat Vector | Attack Mechanism | Detection Control | Rule IDs |
| --- | --- | --- | --- |
| **Pickle RCE** | Malicious `__reduce__` invoking `os.system`, `subprocess.Popen`, `builtins.eval`/`exec`, `operator.attrgetter` gadget chains | Static `pickletools.genops` disassembler with symbolic stack; zero execution | `PKL-001`, `PKL-004`, `PKL-005`, `PKL-006` |
| **Obfuscated Pickle Evasion** | Protocol-4 `STACK_GLOBAL` combined with `MEMOIZE`/`BINGET` memo recall to bypass naive regex/string scanners | Symbolic memo table + stack resolution before `STACK_GLOBAL` | `PKL-002`, `PKL-003` |
| **PyTorch Archive Zip-Slip** | `.pt`/`.bin` ZIP containers carrying `../` escape paths or hidden malicious `data.pkl` | ZIP path-traversal validation + static disassembly of every `*.pkl` entry | `PKL-ZIP-001`, `PKL-ZIP-002` |
| **SafeTensors Header DoS & Aliasing** | Crafted 8-byte uint64 header lengths, duplicate JSON keys, overlapping or out-of-bounds `data_offsets`, trailing smuggled payloads | Direct binary parser checking header caps, interval overlap, exact byte length, and unreferenced byte gaps | `ST-001`..`ST-014`, `ST-META-003` |
| **Numerical Weight Corruption** | Silent bit-flips, `NaN`/`Inf` injection, or extreme numerical outliers destabilizing inference | Float tensor decoding (F32/F16/BF16/F64) + finite/outlier bounds verification | `ST-015`, `ST-016`, `ST-017` |
| **ONNX Custom Op RCE & Traversal** | Custom domains outside `ai.onnx`/`ai.onnx.ml`, executable `PyOp` nodes, `external_data` `location` traversal (`../../etc/passwd`), embedded scripts | Pure-Python protobuf wire decoder scanning opsets, nodes, functions, attributes, metadata, and external tensor paths | `ONNX-010`..`ONNX-030` |
| **Trojaned LoRA Adapters** | Poisoned fine-tuning concentrating trigger energy into rank-1 singular vectors or heavy-tail weight spikes | Economy-QR spectral norm & top-1 energy ratio of $\Delta W = B A$, Frobenius norm, excess kurtosis, spike ratio, and cross-layer MAD z-score | `LORA-010` |
| **Quantization-Hidden Weight Tampering** | Modifying a small subset of weights in an INT8/INT4 checkpoint while hiding behind expected quantization drift (global cosine remains >0.99) | Per-channel SNR (dB), localized channel SNR drop vs median, max abs delta, and robust MAD tail-outlier z-score | `QUANT-001`..`QUANT-010` |
| **Artifact Substitution / Tampered Manifest** | Swapping base weights, LoRA adapters, or tokenizer files after security sign-off | Ed25519 signature over canonical JSON + domain-separated SHA-256 Merkle root + live file digest binding checks | `AttestationVerificationResult` |

## Explicit Non-Goals & Operational Assumptions

- Static inspection does **not** replace OS-level sandboxing or container isolation during inference.
- Statistical LoRA and quantization anomaly detectors dramatically raise attacker cost against rank-concentrated or localized weight poisoning, but should be paired with behavioral safety evaluations for full defense-in-depth.
- Ed25519 private signing keys must be managed inside a hardware security module (HSM), KMS, or ephemeral CI OIDC signer and never committed to source control.
