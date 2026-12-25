# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in `weights-attestation-gate` (for example, a parser bypass in the static Pickle disassembler, SafeTensors header validator, ONNX wire-format decoder, or Ed25519 attestation verifier), please report it responsibly rather than opening a public issue with an active exploit.

Include:
1. Affected component and rule ID(s).
2. Minimal reproducible binary or byte sequence (e.g., hex-encoded pickle opcodes or protobuf wire bytes).
3. Expected vs. actual scan output or gate verdict.

## Safe Handling Guarantees

- `weights-attestation-gate` **never** calls `pickle.loads()`, `torch.load()`, or `eval()` on inspected model artifacts.
- All Pickle inspection is strictly static bytecode disassembly via `pickletools.genops`.
- All SafeTensors and ONNX parsing operates directly on raw binary streams with explicit bounds checks.
- Do not commit real signing private keys (`*.pem`, `*.key`) or untrusted model weight binaries to version control; `.gitignore` blocks these extensions by default.
