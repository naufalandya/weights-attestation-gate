# weights-attestation-gate

**Pre-Deployment Model Weight Supply-Chain Scanner, Quantization Integrity Verifier & Cryptographic Attestation Engine.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Architecture: Clean](https://img.shields.io/badge/architecture-clean%20%28AST--verified%29-purple.svg)](docs/ARCHITECTURE.md)

---

## The Problem

Traditional container and SCA scanners (Trivy, Snyk, Grype) inspect OS packages and language lockfiles, treating `.pt`, `.bin`, `.safetensors`, and `.onnx` model artifacts as opaque binary blobs. In production ML deployment pipelines, that blind spot leaves four high-impact supply-chain attack paths unguarded:

1. **Arbitrary code execution on checkpoint load**: PyTorch `.pt`/`.bin` and `.pkl` artifacts can embed obfuscated `os`/`subprocess`/`eval` payloads via protocol-4 `STACK_GLOBAL` + memo indirection (`MEMOIZE`/`BINGET`) and ZIP archive path traversal—executing host code the instant `torch.load()` runs.
2. **Executable custom ops & path traversal in ONNX**: Untrusted custom operator domains (`PyOp`, `PythonOp`, `ShellOp`) and relative external-data tensor paths (`../../etc/shadow`) bypass pickle bans completely.
3. **Stealthy LoRA rank-1 backdoor weight spikes**: Compromised LoRA adapters inject concentrated rank-1 trigger directions ($\Delta W = B A$) with extreme spectral norms and heavy-tail kurtosis spikes while leaving standard accuracy benchmarks untouched.
4. **Targeted weight tampering hidden inside quantization noise**: Modifying a handful of weights in a single output channel during INT8/INT4/AWQ/GPTQ quantization leaves global cosine similarity above `0.99`, easily escaping coarse checksum or perplexity checks.

## Engineering Solution

`weights-attestation-gate` is a zero-execution Python admission gate that inspects raw model binaries before they ever mount onto inference GPUs, combining six deterministic controls into a single `GO` / `WARN` / `NO_GO` policy decision:

- **Static Pickle & PyTorch ZIP Bytecode Disassembler** (`pickletools.genops`): Never calls `pickle.loads()`. Simulates the pickle stack and memo table (`MEMOIZE`/`BINGET`/`PUT`/`GET`) to catch dangerous globals (`os`, `posix`, `subprocess`, `builtins.eval`/`exec`/`__import__`, `operator.attrgetter`, `torch._utils`, `ctypes`, `socket`, `webbrowser`), obfuscated `STACK_GLOBAL` resolution, `REDUCE`/`BUILD`/`INST`/`OBJ`/`NEWOBJ` exploit chains, and PyTorch ZIP path traversal.
- **SafeTensors Structural & Numerical Validator**: Direct binary parser enforcing 8-byte header size bounds, duplicate-key JSON rejection, `__metadata__` injection checks, tensor byte-offset overlap/out-of-bounds/length verification, unreferenced byte-gap smuggling detection, and `NaN`/`Inf`/extreme-outlier numerical checks across `F32`, `F16`, `BF16`, and `F64`.
- **Pure-Python ONNX Protobuf Wire-Format Inspector**: Decodes ONNX `ModelProto` binaries without requiring `onnx` or `onnxruntime`. Detects untrusted custom domains and executable custom ops (`PyOp`, `PythonOp`, `ShellOp`) outside `ai.onnx`/`ai.onnx.ml`, external tensor data path traversal (`../`, absolute paths, URI schemes), and embedded script hooks in metadata or node attributes.
- **LoRA Adapter Backdoor / Weight-Norm Anomaly Detector**: Pairs `lora_A`/`lora_B` (or `lora_down`/`lora_up`) matrices and computes Frobenius norms, exact spectral norm & top-1 rank energy concentration of $\Delta W = B A$ via economy QR decomposition, excess kurtosis, max/std spike ratio, and cross-layer MAD z-scores against clean baseline envelopes.
- **Quantization Integrity & Tampering Verifier**: Compares FP32/FP16 reference checkpoints against INT8/INT4/FP8/AWQ/GPTQ checkpoints via per-channel SNR (dB), localized channel SNR drop, cosine similarity, max absolute delta, and robust MAD tail-outlier z-score to catch targeted weight tampering hidden behind quantization noise.
- **Ed25519 Cryptographic Attestation & SHA-256 Merkle Ledger**: Signs canonical provenance manifests tracking base model digest, dataset lineage hash, tokenizer digest, LoRA adapter digests, and quantization parameters (`FP8`/`INT8`/`INT4`/`AWQ`/`GPTQ`), with domain-separated SHA-256 Merkle roots and live artifact digest binding checks.

---

## Architecture

```mermaid
flowchart LR
    A["Artifacts\n(.safetensors / .onnx / .pkl / .pt)"] --> B["Static Scanners\n(Pickle / SafeTensors / ONNX)"]
    C["LoRA Adapter"] --> D["LoRA Spectral & Kurtosis\nAnomaly Inspector"]
    E["FP32 Ref + Quantized\nCheckpoint"] --> F["Quantization Integrity\n& Tamper Verifier"]
    G["Ed25519 Attestation\n+ Merkle Ledger"] --> H["Cryptographic Verifier"]

    B --> I["Domain PolicyEvaluator\n(Pure Python, Zero I/O)"]
    D --> I
    F --> I
    H --> I
    I --> J["Admission Verdict\nGO / WARN / NO_GO\n(JSON + Markdown)"]
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md) for Clean Architecture layer boundaries (AST-verified in CI) and threat coverage.

---

## Verified Benchmarks & Evaluation Results

All results below are directly produced by `python -m pytest -v` and `python -m weights_gate demo --report-dir reports` (full artifacts in [reports/admission_gate_report.md](reports/admission_gate_report.md) and [reports/sample_attestation.json](reports/sample_attestation.json)):

| Check / Scenario | Outcome | Key Measured Telemetry |
| :--- | :---: | :--- |
| **Automated Test Suite (`pytest`)** | **27 / 27 PASS** | Includes AST enforcement of zero I/O & zero third-party imports in `src/weights_gate/domain/` |
| **Scenario A — Verified Clean Release Bundle** | **`GO`** (`exit 0`) | 3 SafeTensors scanned (`0` findings); LoRA `delta_spectral_norm` `0.202–0.230`, `top1_energy_ratio` `0.210–0.249`, `excess_kurtosis` `0.51–0.69`, `spike_ratio` `4.29–5.41`; INT8 worst-case channel SNR `40.55 dB`, cosine `0.999982`, tail z-score `1.34–1.39`; Ed25519 + Merkle + 4/4 bindings `VERIFIED` |
| **Scenario B — Pickle `STACK_GLOBAL` RCE** | **`NO_GO`** (`CRITICAL`) | Protocol-4 `STACK_GLOBAL` + `REDUCE` (`os.system`) caught statically (`PKL-002`, `PKL-005`) without execution |
| **Scenario B — Hostile ONNX Graph** | **`NO_GO`** (`CRITICAL`) | Untrusted domain `com.untrusted.backdoor`, executable `PyOp`, and `../../etc/shadow` external-data path traversal caught (`ONNX-011`, `ONNX-013`, `ONNX-014`, `ONNX-020`) |
| **Scenario B — Backdoored LoRA Adapter** | **`NO_GO`** (`CRITICAL`) | `layers.2` caught with `delta_spectral_norm = 224.672`, `top1_energy_ratio = 1.000`, `excess_kurtosis = 325.90`, `spike_ratio = 20.26` (`LORA-010`) |
| **Scenario B — Localized INT8 Tampering** | **`NO_GO`** (`CRITICAL`) | 6 flipped weights in channel 7 (global cosine still `0.992238`) caught via channel SNR collapse (`44.48 dB` median → `1.03 dB` min) and MAD tail z-score `666.36` (`QUANT-010`) |
| **Scenario B — Live Digest Binding Mismatch** | **`NO_GO`** (`FAILED`) | Swapped `lora:domain_adapter` caught via SHA-256 attestation binding mismatch |

---

## Real-World CI/CD & Kubernetes Integration

### 1. Drop-In GitHub Actions Model-Admission Job

Block model registry promotion whenever static inspection, LoRA/quantization verification, or Ed25519 attestation binding returns `NO_GO` (exit code `2`):

```yaml
# .github/workflows/model-admission-gate.yml
name: Model Weight Admission Gate

on:
  workflow_dispatch:
  push:
    paths: ["releases/**"]

jobs:
  admit-model-bundle:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      - name: Install weights-attestation-gate
        run: pip install .

      - name: Run pre-deployment admission gate (fails CI on NO_GO / exit 2)
        run: |
          weights-gate gate \
            --artifact releases/base_model.safetensors \
            --artifact releases/model_int8.safetensors \
            --lora releases/domain_adapter.safetensors \
            --quant-ref releases/base_model.safetensors \
            --quant-target releases/model_int8.safetensors \
            --quant-scheme INT8 --quant-bits 8 \
            --attestation releases/attestation.json \
            --public-key config/release_signer_public.pem \
            --bind base_model=releases/base_model.safetensors \
            --bind tokenizer=releases/tokenizer.json \
            --bind lora:domain_adapter=releases/domain_adapter.safetensors \
            --bind artifact:quantized_int8=releases/model_int8.safetensors \
            --require-attestation \
            --out-md reports/gate_verdict.md \
            --out-json reports/gate_verdict.json

      - name: Upload admission gate audit report
        if: always()
        uses: actions/upload-artifact@v4
        with:
          name: model-admission-report
          path: reports/gate_verdict.*
```

### 2. Drop-In Kubernetes `initContainer` Ahead of vLLM / Triton

Enforce cryptographic and structural verification inside the pod startup sequence before the GPU serving container mounts the model volume. If `weights-gate gate` exits with code `2`, Kubernetes halts the pod before `vLLM` or `Triton` ever loads the weights:

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: vllm-inference-deployment
spec:
  replicas: 2
  selector:
    matchLabels:
      app: vllm-inference
  template:
    metadata:
      labels:
        app: vllm-inference
    spec:
      initContainers:
        - name: weights-attestation-gate
          image: ghcr.io/your-org/weights-attestation-gate:latest
          imagePullPolicy: IfNotPresent
          command: ["weights-gate", "gate"]
          args:
            - "--artifact"
            - "/models/model_int8.safetensors"
            - "--lora"
            - "/models/adapter.safetensors"
            - "--attestation"
            - "/models/attestation.json"
            - "--public-key"
            - "/etc/model-keys/signer_public.pem"
            - "--bind"
            - "artifact:quantized_int8=/models/model_int8.safetensors"
            - "--bind"
            - "lora:domain_adapter=/models/adapter.safetensors"
            - "--require-attestation"
            - "--out-json"
            - "/var/run/gate/admission_verdict.json"
          securityContext:
            runAsNonRoot: true
            readOnlyRootFilesystem: true
            allowPrivilegeEscalation: false
          volumeMounts:
            - name: model-weights
              mountPath: /models
              readOnly: true
            - name: pinned-public-key
              mountPath: /etc/model-keys
              readOnly: true
            - name: gate-report
              mountPath: /var/run/gate
      containers:
        - name: vllm-server
          image: vllm/vllm-openai:latest
          args:
            - "--model"
            - "/models/model_int8.safetensors"
            - "--enable-lora"
            - "--lora-modules"
            - "domain=/models/adapter.safetensors"
          ports:
            - containerPort: 8000
          resources:
            limits:
              nvidia.com/gpu: 1
          volumeMounts:
            - name: model-weights
              mountPath: /models
              readOnly: true
      volumes:
        - name: model-weights
          persistentVolumeClaim:
            claimName: validated-models-pvc
        - name: pinned-public-key
          configMap:
            name: model-attestation-pubkey
        - name: gate-report
          emptyDir: {}
```

---

## Quickstart & CLI Usage

```bash
pip install -e ".[dev]"

# Run the full test suite (includes AST architecture boundary tests)
python -m pytest -v

# Run the reproducible end-to-end demo (uses a temp sandbox; leaves no binary weights behind)
python -m weights_gate demo --report-dir reports
```

```bash
# 1. Static security & structural scan (SafeTensors, ONNX, Pickle/PyTorch)
weights-gate scan path/to/model.safetensors --format markdown

# 2. Inspect a LoRA adapter for backdoor / rank-1 spectral trigger anomalies
weights-gate inspect-lora path/to/adapter_model.safetensors

# 3. Verify quantization integrity (FP32 reference vs INT8/INT4/FP8 checkpoint)
weights-gate verify-quant ref_fp32.safetensors model_int8.safetensors --scheme INT8 --bits 8

# 4. Sign a cryptographic Ed25519 + SHA-256 Merkle provenance attestation
weights-gate sign \
  --model-id org/llm-edge-7b \
  --model-version 1.4.0 \
  --base-model base.safetensors \
  --tokenizer tokenizer.json \
  --lora domain_adapter=adapter.safetensors \
  --dataset-hash <sha256-of-dataset-manifest> \
  --quant-scheme INT8 --quant-bits 8 \
  --key-out signer_private.pem \
  --pub-out signer_public.pem \
  --out attestation.json

# 5. Verify an attestation signature, Merkle root, and live artifact digests
weights-gate verify attestation.json \
  --public-key signer_public.pem \
  --bind base_model=base.safetensors \
  --bind lora:domain_adapter=adapter.safetensors

# 6. Run the full pre-deployment admission gate (returns exit code 0 on GO/WARN, 2 on NO_GO)
weights-gate gate \
  --artifact base.safetensors \
  --artifact model_int8.safetensors \
  --lora adapter.safetensors \
  --quant-ref base.safetensors \
  --quant-target model_int8.safetensors \
  --quant-scheme INT8 --quant-bits 8 \
  --attestation attestation.json \
  --public-key signer_public.pem \
  --bind base_model=base.safetensors \
  --require-attestation \
  --out-md reports/gate.md \
  --out-json reports/gate.json
```

---

## Part of the Modular AI Security Suite

| Repository | Lifecycle Stage | Security Control |
| :--- | :--- | :--- |
| [`dataset-poison-sentinel`](https://github.com/naufalandya/dataset-poison-sentinel) | Pre-Training / Fine-Tuning | SFT/DPO corpus poisoning forensics (Unicode stego, sleeper PMI, refusal/DPO flips, SVD spectral outliers) + Ed25519 Dataset-BOM |
| **[`weights-attestation-gate`](https://github.com/naufalandya/weights-attestation-gate)** *(this repo)* | Build / Pre-Deployment | Zero-execution Pickle/ONNX/SafeTensors scanner, LoRA spectral backdoor & INT8/INT4 tamper verifier, Ed25519 + Merkle admission gate |
| [`llm-redteam-bench`](https://github.com/naufalandya/llm-redteam-bench) | Pre-Release Evaluation | Automated multilingual adversarial red-teaming, jailbreak/exfiltration benchmarking, and regression gating |
| [`llm-security-proxy`](https://github.com/naufalandya/llm-security-proxy) | Runtime Gateway | Two-tier async guardrail proxy (deterministic + semantic), checkpoint auditor, hash-chained SOC/SIEM (`CEF`/`ECS`), and cost BOM |
| [`inference-cache-shield`](https://github.com/naufalandya/inference-cache-shield) | Runtime Serving & Caching | Multi-tenant HMAC-isolated semantic cache, poisoning/collision guards, KV-cache timing side-channel auditor, and tiered latency profiles |
| [`id-privacy-vault`](https://github.com/naufalandya/id-privacy-vault) | Runtime Privacy Boundary | High-precision Indonesian PII validators (NIK, NPWP, MSISDN, bank/card), AES-256-GCM reversible tokenization, and WORM audit ledger |

## License

MIT — see [LICENSE](LICENSE).
