# Weights Attestation Gate — End-to-End Evaluation Report

This report was generated directly by `weights-gate demo` using real binary SafeTensors, INT8 quantized checkpoints, LoRA A/B adapters, Pickle protocol-4 bytecode, ONNX ModelProto wire binaries, and Ed25519 + SHA-256 Merkle attestations.

| Scenario | Verdict | Critical | High | LoRA Anomalies | Quant Flagged | Attestation |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| A. Verified Clean Release Bundle | **GO** | 0 | 0 | 0 | 0 | `VERIFIED` |
| B. Compromised Supply-Chain Bundle | **NO_GO** | 6 | 2 | 1 | 1 | `FAILED` |

---

## Scenario A — Verified Clean Release Bundle

# Admission Gate Report — `GO`

- **Policy:** `production-strict-v1`
- **Verdict:** **GO**
- **Attestation ID:** `att-effc1b468b8b4b01`
- **Merkle Root (SHA-256):** `5d63d820c974ea15afa0f4b8922edd5f210c857bcdb90d6666daff98d8d4c20a`

## Decision Reasons

- All supply-chain, structural, weight-integrity, and attestation checks passed.

## Summary Metrics

| Metric | Value |
| --- | --- |
| `artifacts_scanned` | `3` |
| `total_findings` | `0` |
| `critical_findings` | `0` |
| `high_findings` | `0` |
| `medium_findings` | `0` |
| `lora_anomalous_layers` | `0` |
| `quant_flagged_tensors` | `0` |
| `attestation_status` | `VERIFIED` |

## Static Artifact Scans

### Artifact Scan: `sandbox/base_model.safetensors`

- **Format:** `safetensors`
- **Size:** `49519` bytes
- **SHA-256:** `bd57656d5ace619b37451f8faaf0161c3b4f34e33ac95ea22b043912fcab77fa`
- **Findings:** `0`

### Artifact Scan: `sandbox/model_int8_clean.safetensors`

- **Format:** `safetensors`
- **Size:** `13710` bytes
- **SHA-256:** `b6851456116ce9889c26ac5ad5b25b9206730ba2215ef62635db37090107a6d4`
- **Findings:** `0`

### Artifact Scan: `sandbox/adapter_clean.safetensors`

- **Format:** `safetensors`
- **Size:** `17377` bytes
- **SHA-256:** `0e78d2fc2690cea32153487f90175ccec644992485b638d400663cf6575edfa2`
- **Findings:** `0`

## LoRA Adapter Backdoor & Weight-Norm Inspection

- **Adapter:** `sandbox/adapter_clean.safetensors`
- **Layers Analyzed:** `4` (`0` anomalous)
- **Status:** `PASS`

| Layer | Rank | Delta Frob | Spectral Norm | Top-1 Energy | Excess Kurtosis | Spike Ratio | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `base_model.model.layers.0.self_attn.q_proj` | 8 | 0.462 | 0.230 | 0.249 | 0.68 | 4.29 | **CLEAN** |
| `base_model.model.layers.1.self_attn.q_proj` | 8 | 0.450 | 0.206 | 0.210 | 0.66 | 4.82 | **CLEAN** |
| `base_model.model.layers.2.self_attn.q_proj` | 8 | 0.436 | 0.209 | 0.231 | 0.69 | 4.54 | **CLEAN** |
| `base_model.model.layers.3.self_attn.q_proj` | 8 | 0.426 | 0.202 | 0.225 | 0.51 | 5.41 | **CLEAN** |

## Quantization Integrity & Tampering Verification

- **Scheme:** `INT8` (`8`-bit, group_size=`128`)
- **Tensors Checked:** `3` (`0` flagged)
- **Worst-Case Channel SNR:** `40.55 dB`
- **Min Cosine Similarity:** `0.999982`
- **Max Abs Delta:** `0.000628`
- **Status:** `PASS`

| Tensor | Shape | Min Ch SNR (dB) | Med Ch SNR (dB) | Cosine Sim | Max Delta | Tail Z-Score | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `model.layers.0.self_attn.q_proj.weight` | `[64, 64]` | 40.55 | 44.58 | 0.999982 | 0.00063 | 1.39 | **CLEAN** |
| `model.layers.0.self_attn.v_proj.weight` | `[64, 64]` | 42.63 | 44.59 | 0.999982 | 0.00052 | 1.34 | **CLEAN** |
| `model.layers.1.mlp.down_proj.weight` | `[64, 64]` | 40.75 | 44.94 | 0.999982 | 0.00050 | 1.36 | **CLEAN** |

## Cryptographic Attestation Verification

- **Overall Valid:** `True`
- **Ed25519 Signature Valid:** `True`
- **Merkle Root Valid:** `True`
- **Live Component Digests Matched:** `True`

---

## Scenario B — Compromised Supply-Chain Bundle

# Admission Gate Report — `NO_GO`

- **Policy:** `production-strict-v1`
- **Verdict:** **NO_GO**
- **Attestation ID:** `att-effc1b468b8b4b01`
- **Merkle Root (SHA-256):** `5d63d820c974ea15afa0f4b8922edd5f210c857bcdb90d6666daff98d8d4c20a`

## Decision Reasons

- Disallowed pickle-based artifact format (pickle): sandbox/compromised_checkpoint.pkl
- LoRA backdoor/weight-norm anomaly detected in 1/4 layer(s)
- Quantization integrity/tampering violation in 1/3 tensor(s)
- [CRITICAL] PKL-002: Obfuscated STACK_GLOBAL import: os.system
- [CRITICAL] PKL-005: Exploit execution chain via REDUCE on os.system
- [HIGH] ONNX-013: Node 'custom_exec_0' uses untrusted custom domain 'com.untrusted.backdoor'
- [CRITICAL] ONNX-014: Executable/script ONNX custom operator 'PyOp' detected
- [CRITICAL] ONNX-020: External tensor data path traversal in 'layers.0.proj.weight'
- [HIGH] ONNX-011: Untrusted ONNX opset domain 'com.untrusted.backdoor' (v1)
- [CRITICAL] LORA-010: LoRA backdoor / weight-norm anomaly in 'base_model.model.layers.2.self_attn.q_proj'
- [CRITICAL] QUANT-010: Quantization integrity / weight-tampering anomaly in 'model.layers.0.self_attn.q_proj.weight'
- Attestation verification failed: Digest mismatch for 'lora:domain_adapter': attested=0e78d2fc2690cea3..., actual=8e36cf88ae30f0d6...

## Summary Metrics

| Metric | Value |
| --- | --- |
| `artifacts_scanned` | `2` |
| `total_findings` | `8` |
| `critical_findings` | `6` |
| `high_findings` | `2` |
| `medium_findings` | `0` |
| `lora_anomalous_layers` | `1` |
| `quant_flagged_tensors` | `1` |
| `attestation_status` | `FAILED` |

## Static Artifact Scans

### Artifact Scan: `sandbox/compromised_checkpoint.pkl`

- **Format:** `pickle`
- **Size:** `30` bytes
- **SHA-256:** `fa57cd8b03621aa445c2f8447a2e0679aa312ce0825ecb0eeb29233d71cd31d6`
- **Findings:** `2`

| Rule | Severity | Category | Title | Location |
| --- | --- | --- | --- | --- |
| `PKL-002` | **CRITICAL** | `pickle_obfuscation` | Obfuscated STACK_GLOBAL import: os.system | `compromised_checkpoint.pkl@14` |
| `PKL-005` | **CRITICAL** | `pickle_exploit_chain` | Exploit execution chain via REDUCE on os.system | `compromised_checkpoint.pkl@28` |

### Artifact Scan: `sandbox/compromised_graph.onnx`

- **Format:** `onnx`
- **Size:** `150` bytes
- **SHA-256:** `6fca3398edc0cd3ee2094ff085e3ceecd554d2d422b7dca529cd111034bbc08a`
- **Findings:** `4`

| Rule | Severity | Category | Title | Location |
| --- | --- | --- | --- | --- |
| `ONNX-013` | **HIGH** | `onnx_custom_op` | Node 'custom_exec_0' uses untrusted custom domain 'com.untrusted.backdoor' | `compromised_graph.onnx:node:custom_exec_0` |
| `ONNX-014` | **CRITICAL** | `onnx_code_execution` | Executable/script ONNX custom operator 'PyOp' detected | `compromised_graph.onnx:node:custom_exec_0` |
| `ONNX-020` | **CRITICAL** | `onnx_path_traversal` | External tensor data path traversal in 'layers.0.proj.weight' | `compromised_graph.onnx:tensor:layers.0.proj.weight` |
| `ONNX-011` | **HIGH** | `onnx_custom_domain` | Untrusted ONNX opset domain 'com.untrusted.backdoor' (v1) | `compromised_graph.onnx:opset_import` |

## LoRA Adapter Backdoor & Weight-Norm Inspection

- **Adapter:** `sandbox/adapter_backdoor.safetensors`
- **Layers Analyzed:** `4` (`1` anomalous)
- **Status:** `FAIL`

| Layer | Rank | Delta Frob | Spectral Norm | Top-1 Energy | Excess Kurtosis | Spike Ratio | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `base_model.model.layers.0.self_attn.q_proj` | 8 | 0.462 | 0.230 | 0.249 | 0.68 | 4.29 | **CLEAN** |
| `base_model.model.layers.1.self_attn.q_proj` | 8 | 0.450 | 0.206 | 0.210 | 0.66 | 4.82 | **CLEAN** |
| `base_model.model.layers.2.self_attn.q_proj` | 8 | 224.672 | 224.672 | 1.000 | 325.90 | 20.26 | **ANOMALOUS** |
| `base_model.model.layers.3.self_attn.q_proj` | 8 | 0.426 | 0.202 | 0.225 | 0.51 | 5.41 | **CLEAN** |

## Quantization Integrity & Tampering Verification

- **Scheme:** `INT8` (`8`-bit, group_size=`128`)
- **Tensors Checked:** `3` (`1` flagged)
- **Worst-Case Channel SNR:** `1.03 dB`
- **Min Cosine Similarity:** `0.992238`
- **Max Abs Delta:** `0.181684`
- **Status:** `FAIL`

| Tensor | Shape | Min Ch SNR (dB) | Med Ch SNR (dB) | Cosine Sim | Max Delta | Tail Z-Score | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `model.layers.0.self_attn.q_proj.weight` | `[64, 64]` | 1.03 | 44.48 | 0.992238 | 0.18168 | 666.36 | **TAMPER_SUSPECTED** |
| `model.layers.0.self_attn.v_proj.weight` | `[64, 64]` | 42.63 | 44.59 | 0.999982 | 0.00052 | 1.34 | **CLEAN** |
| `model.layers.1.mlp.down_proj.weight` | `[64, 64]` | 40.75 | 44.94 | 0.999982 | 0.00050 | 1.36 | **CLEAN** |

## Cryptographic Attestation Verification

- **Overall Valid:** `False`
- **Ed25519 Signature Valid:** `True`
- **Merkle Root Valid:** `True`
- **Live Component Digests Matched:** `False`
- **Errors:**
  - Digest mismatch for 'lora:domain_adapter': attested=0e78d2fc2690cea3..., actual=8e36cf88ae30f0d6...
