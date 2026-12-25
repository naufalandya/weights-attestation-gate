"""Composite model artifact scanner routing files by extension and magic bytes."""

from __future__ import annotations

import struct
from pathlib import Path

from weights_gate.domain.models import ArtifactFormat, Finding, ScanReport, Severity
from weights_gate.infrastructure.hashing import Sha256DigestHasher
from weights_gate.infrastructure.onnx_scanner import OnnxBinaryScanner
from weights_gate.infrastructure.pickle_scanner import PickleBytecodeScanner
from weights_gate.infrastructure.safetensors_scanner import SafeTensorsScanner

PICKLE_EXTENSIONS = {".pkl", ".pickle", ".pt", ".pth", ".bin", ".ckpt"}


class CompositeArtifactScanner:
    """Implements ArtifactScannerPort across Pickle/PyTorch, SafeTensors, and ONNX."""

    def __init__(
        self,
        hasher: Sha256DigestHasher | None = None,
        pickle_scanner: PickleBytecodeScanner | None = None,
        safetensors_scanner: SafeTensorsScanner | None = None,
        onnx_scanner: OnnxBinaryScanner | None = None,
    ) -> None:
        self._hasher = hasher or Sha256DigestHasher()
        self._pickle = pickle_scanner or PickleBytecodeScanner(self._hasher)
        self._safetensors = safetensors_scanner or SafeTensorsScanner(self._hasher)
        self._onnx = onnx_scanner or OnnxBinaryScanner(self._hasher)

    def detect_format(self, artifact_path: str) -> ArtifactFormat:
        path = Path(artifact_path)
        suffix = path.suffix.lower()

        if suffix == ".safetensors":
            return ArtifactFormat.SAFETENSORS
        if suffix == ".onnx":
            return ArtifactFormat.ONNX

        with path.open("rb") as fh:
            head = fh.read(16)

        if head.startswith(b"PK\x03\x04"):
            return ArtifactFormat.PYTORCH_ZIP
        if suffix in PICKLE_EXTENSIONS:
            return ArtifactFormat.PICKLE
        # SafeTensors heuristic: 8-byte header len followed by '{'
        if len(head) >= 9:
            (hlen,) = struct.unpack("<Q", head[:8])
            if 2 <= hlen <= 100 * 1024 * 1024 and head[8:9] == b"{":
                return ArtifactFormat.SAFETENSORS
        # Pickle protocol 2..5 starts with \x80\x02..\x80\x05
        if len(head) >= 2 and head[0] == 0x80 and 2 <= head[1] <= 5:
            return ArtifactFormat.PICKLE

        return ArtifactFormat.UNKNOWN

    def scan(self, artifact_path: str) -> ScanReport:
        fmt = self.detect_format(artifact_path)
        if fmt == ArtifactFormat.SAFETENSORS:
            return self._safetensors.scan(artifact_path)
        if fmt in (ArtifactFormat.PICKLE, ArtifactFormat.PYTORCH_ZIP):
            return self._pickle.scan(artifact_path)
        if fmt == ArtifactFormat.ONNX:
            return self._onnx.scan(artifact_path)

        path = Path(artifact_path)
        return ScanReport(
            artifact_path=str(path),
            artifact_format=ArtifactFormat.UNKNOWN,
            sha256=self._hasher.sha256_file(artifact_path),
            size_bytes=path.stat().st_size,
            findings=(
                Finding(
                    rule_id="FMT-001",
                    category="artifact_format",
                    severity=Severity.HIGH,
                    title=f"Unrecognized model artifact format: '{path.name}'",
                    detail="File extension and magic header did not match SafeTensors, ONNX, or Pickle/PyTorch.",
                    location=str(path),
                    remediation="Supply a supported model format (SafeTensors or ONNX recommended).",
                ),
            ),
            metadata=(),
        )
