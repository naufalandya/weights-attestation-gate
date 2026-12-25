"""SafeTensors structural, header-bounds, metadata, and numerical integrity validator.

Parses the SafeTensors binary container directly without executing arbitrary code:
  [0..8)          uint64 little-endian header length N
  [8..8+N)        UTF-8 JSON header mapping tensor names -> {dtype, shape, data_offsets}
                  plus optional "__metadata__" string->string map
  [8+N..EOF)      Contiguous raw tensor byte buffer
"""

from __future__ import annotations

import json
import math
import re
import struct
from pathlib import Path
from typing import Any

import numpy as np

from weights_gate.domain.models import ArtifactFormat, Finding, ScanReport, Severity
from weights_gate.infrastructure.hashing import Sha256DigestHasher

# Official SafeTensors dtype -> byte size mapping.
SAFETENSORS_DTYPE_SIZES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "F64": 8,
    "I64": 8,
    "U64": 8,
}

# Suspicious executable / template injection patterns in __metadata__.
SUSPICIOUS_METADATA_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"__import__\s*\(", re.IGNORECASE),
    re.compile(r"\b(eval|exec)\s*\(", re.IGNORECASE),
    re.compile(r"\bos\.system\s*\(", re.IGNORECASE),
    re.compile(r"\bsubprocess\b", re.IGNORECASE),
    re.compile(r"<script\b", re.IGNORECASE),
    re.compile(r"\$\{\s*[^}]+\s*\}"),
)


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    seen: dict[str, Any] = {}
    for key, value in pairs:
        if key in seen:
            raise ValueError(f"Duplicate JSON key in SafeTensors header: {key!r}")
        seen[key] = value
    return seen


def _decode_float_tensor(raw_bytes: bytes, dtype: str) -> np.ndarray | None:
    """Decode floating-point SafeTensors buffer into float64/float32 numpy array."""
    if dtype == "F32":
        return np.frombuffer(raw_bytes, dtype="<f4")
    if dtype == "F16":
        return np.frombuffer(raw_bytes, dtype="<f2").astype(np.float32)
    if dtype == "F64":
        return np.frombuffer(raw_bytes, dtype="<f8")
    if dtype == "BF16":
        u16 = np.frombuffer(raw_bytes, dtype="<u2")
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32)
    return None


def load_safetensors_numpy(path: str) -> dict[str, np.ndarray]:
    """Safely load tensor buffers from a SafeTensors file as numpy arrays."""
    file_path = Path(path)
    with file_path.open("rb") as fh:
        prefix = fh.read(8)
        if len(prefix) < 8:
            raise ValueError("Truncated SafeTensors header prefix.")
        (header_len,) = struct.unpack("<Q", prefix)
        header_bytes = fh.read(header_len)
        header = json.loads(header_bytes.decode("utf-8"), object_pairs_hook=_reject_duplicate_json_keys)
        data_start = 8 + header_len
        result: dict[str, np.ndarray] = {}
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            dtype = entry["dtype"]
            shape = tuple(entry["shape"])
            start, end = entry["data_offsets"]
            fh.seek(data_start + start)
            raw = fh.read(end - start)
            arr = _decode_float_tensor(raw, dtype)
            if arr is None:
                np_map = {
                    "I8": "<i1",
                    "U8": "<u1",
                    "I16": "<i2",
                    "U16": "<u2",
                    "I32": "<i4",
                    "U32": "<u4",
                    "I64": "<i8",
                    "U64": "<u8",
                    "BOOL": "?",
                }
                if dtype not in np_map:
                    continue
                arr = np.frombuffer(raw, dtype=np_map[dtype])
            result[name] = arr.reshape(shape).copy()
        return result


class SafeTensorsScanner:
    """Validates SafeTensors headers, offsets, metadata safety, and tensor numerical integrity."""

    def __init__(
        self,
        hasher: Sha256DigestHasher | None = None,
        max_header_bytes: int = 100 * 1024 * 1024,
        extreme_outlier_threshold: float = 1e4,
        max_numerical_inspect_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        self._hasher = hasher or Sha256DigestHasher()
        self._max_header_bytes = max_header_bytes
        self._extreme_outlier_threshold = extreme_outlier_threshold
        self._max_numerical_inspect_bytes = max_numerical_inspect_bytes

    def scan(self, artifact_path: str) -> ScanReport:
        path = Path(artifact_path)
        size_bytes = path.stat().st_size
        sha256 = self._hasher.sha256_file(artifact_path)
        findings: list[Finding] = []
        metadata: dict[str, str] = {}

        if size_bytes < 8:
            findings.append(
                Finding(
                    rule_id="ST-001",
                    category="structural_integrity",
                    severity=Severity.CRITICAL,
                    title="Truncated SafeTensors file (< 8 bytes)",
                    detail=f"File size is {size_bytes} bytes; cannot contain 8-byte uint64 header length.",
                    location=str(path),
                    remediation="Re-export model weights and verify transfer integrity.",
                )
            )
            return ScanReport(
                artifact_path=str(path),
                artifact_format=ArtifactFormat.SAFETENSORS,
                sha256=sha256,
                size_bytes=size_bytes,
                findings=tuple(findings),
                metadata=(),
            )

        with path.open("rb") as fh:
            (header_len,) = struct.unpack("<Q", fh.read(8))
            metadata["header_bytes"] = str(header_len)

            if header_len == 0:
                findings.append(
                    Finding(
                        rule_id="ST-002",
                        category="structural_integrity",
                        severity=Severity.CRITICAL,
                        title="Zero-length SafeTensors header",
                        detail="Header length prefix is 0 bytes.",
                        location=f"{path.name}@0",
                        remediation="Reject invalid SafeTensors artifact.",
                    )
                )
                return self._finish(path, sha256, size_bytes, findings, metadata)

            if header_len > self._max_header_bytes:
                findings.append(
                    Finding(
                        rule_id="ST-003",
                        category="header_bounds",
                        severity=Severity.CRITICAL,
                        title="SafeTensors header exceeds maximum safe bound (DoS / corruption)",
                        detail=(
                            f"Declared header length {header_len} bytes exceeds policy cap "
                            f"{self._max_header_bytes} bytes."
                        ),
                        location=f"{path.name}@0",
                        remediation="Reject malformed SafeTensors header before deserialization.",
                    )
                )
                return self._finish(path, sha256, size_bytes, findings, metadata)

            if 8 + header_len > size_bytes:
                findings.append(
                    Finding(
                        rule_id="ST-004",
                        category="header_bounds",
                        severity=Severity.CRITICAL,
                        title="SafeTensors header length exceeds file size",
                        detail=(
                            f"Header ends at byte {8 + header_len}, which exceeds actual file size "
                            f"{size_bytes} bytes."
                        ),
                        location=f"{path.name}@0",
                        remediation="Reject truncated or crafted SafeTensors file.",
                    )
                )
                return self._finish(path, sha256, size_bytes, findings, metadata)

            header_raw = fh.read(header_len)
            try:
                header_text = header_raw.decode("utf-8")
                header = json.loads(
                    header_text,
                    object_pairs_hook=_reject_duplicate_json_keys,
                    parse_constant=self._reject_json_nan_inf,
                )
            except Exception as exc:
                findings.append(
                    Finding(
                        rule_id="ST-005",
                        category="header_integrity",
                        severity=Severity.CRITICAL,
                        title="Invalid or unsafe JSON in SafeTensors header",
                        detail=f"Header JSON parsing failed: {exc}",
                        location=f"{path.name}@8",
                        remediation="Reject malformed or duplicate-key SafeTensors header.",
                    )
                )
                return self._finish(path, sha256, size_bytes, findings, metadata)

            if not isinstance(header, dict):
                findings.append(
                    Finding(
                        rule_id="ST-006",
                        category="header_integrity",
                        severity=Severity.CRITICAL,
                        title="SafeTensors header root is not a JSON object",
                        detail=f"Expected dict, got {type(header).__name__}.",
                        location=f"{path.name}@8",
                        remediation="Reject corrupted SafeTensors artifact.",
                    )
                )
                return self._finish(path, sha256, size_bytes, findings, metadata)

            # Inspect optional __metadata__ block.
            if "__metadata__" in header:
                self._validate_metadata(header["__metadata__"], path.name, findings)

            payload_size = size_bytes - (8 + header_len)
            data_base = 8 + header_len
            intervals: list[tuple[int, int, str]] = []
            tensor_count = 0
            nan_tensors = 0
            inf_tensors = 0
            outlier_tensors = 0

            for name, entry in header.items():
                if name == "__metadata__":
                    continue
                tensor_count += 1
                if not isinstance(entry, dict):
                    findings.append(
                        Finding(
                            rule_id="ST-007",
                            category="structural_integrity",
                            severity=Severity.CRITICAL,
                            title=f"Malformed tensor header entry '{name}'",
                            detail="Tensor descriptor must be a JSON object.",
                            location=f"{path.name}:{name}",
                            remediation="Reject corrupted SafeTensors file.",
                        )
                    )
                    continue

                dtype = entry.get("dtype")
                shape = entry.get("shape")
                offsets = entry.get("data_offsets")

                if dtype not in SAFETENSORS_DTYPE_SIZES:
                    findings.append(
                        Finding(
                            rule_id="ST-008",
                            category="structural_integrity",
                            severity=Severity.CRITICAL,
                            title=f"Unsupported or invalid dtype '{dtype}' for tensor '{name}'",
                            detail=f"dtype must be one of {sorted(SAFETENSORS_DTYPE_SIZES)}.",
                            location=f"{path.name}:{name}",
                            remediation="Reject invalid SafeTensors descriptor.",
                        )
                    )
                    continue

                if (
                    not isinstance(shape, list)
                    or not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape)
                ):
                    findings.append(
                        Finding(
                            rule_id="ST-009",
                            category="structural_integrity",
                            severity=Severity.CRITICAL,
                            title=f"Invalid tensor shape for '{name}'",
                            detail=f"Shape must be list of non-negative ints; got {shape!r}.",
                            location=f"{path.name}:{name}",
                            remediation="Reject malformed SafeTensors file.",
                        )
                    )
                    continue

                if (
                    not isinstance(offsets, list)
                    or len(offsets) != 2
                    or not all(isinstance(v, int) and not isinstance(v, bool) for v in offsets)
                ):
                    findings.append(
                        Finding(
                            rule_id="ST-010",
                            category="offset_bounds",
                            severity=Severity.CRITICAL,
                            title=f"Malformed data_offsets for tensor '{name}'",
                            detail=f"Expected [start, end] integer pair; got {offsets!r}.",
                            location=f"{path.name}:{name}",
                            remediation="Reject malformed SafeTensors file.",
                        )
                    )
                    continue

                start, end = offsets
                if start < 0 or end < start or end > payload_size:
                    findings.append(
                        Finding(
                            rule_id="ST-011",
                            category="offset_bounds",
                            severity=Severity.CRITICAL,
                            title=f"Out-of-bounds tensor byte offsets for '{name}'",
                            detail=(
                                f"Offsets [{start}, {end}] are invalid for payload buffer of "
                                f"{payload_size} bytes."
                            ),
                            location=f"{path.name}:{name}",
                            remediation="Reject corrupted or truncated SafeTensors file.",
                        )
                    )
                    continue

                expected_elems = math.prod(shape) if shape else 1
                expected_bytes = expected_elems * SAFETENSORS_DTYPE_SIZES[dtype]
                actual_bytes = end - start
                if actual_bytes != expected_bytes:
                    findings.append(
                        Finding(
                            rule_id="ST-012",
                            category="offset_bounds",
                            severity=Severity.CRITICAL,
                            title=f"Tensor byte-length mismatch for '{name}'",
                            detail=(
                                f"Shape {shape} with dtype {dtype} requires {expected_bytes} bytes, "
                                f"but offsets span {actual_bytes} bytes."
                            ),
                            location=f"{path.name}:{name}",
                            remediation="Re-export checkpoint; tensor storage is corrupted.",
                        )
                    )
                    continue

                intervals.append((start, end, name))

                # Numerical payload integrity check (NaN / Inf / extreme outlier corruption).
                if actual_bytes > 0 and actual_bytes <= self._max_numerical_inspect_bytes:
                    fh.seek(data_base + start)
                    raw_tensor = fh.read(actual_bytes)
                    arr = _decode_float_tensor(raw_tensor, dtype)
                    if arr is not None and arr.size > 0:
                        nan_count = int(np.isnan(arr).sum())
                        inf_count = int(np.isinf(arr).sum())
                        if nan_count > 0:
                            nan_tensors += 1
                            findings.append(
                                Finding(
                                    rule_id="ST-015",
                                    category="tensor_corruption",
                                    severity=Severity.HIGH,
                                    title=f"NaN values detected in tensor '{name}'",
                                    detail=f"Found {nan_count}/{arr.size} NaN element(s) in {dtype} tensor.",
                                    location=f"{path.name}:{name}",
                                    remediation="Block corrupted checkpoint before serving.",
                                )
                            )
                        if inf_count > 0:
                            inf_tensors += 1
                            findings.append(
                                Finding(
                                    rule_id="ST-016",
                                    category="tensor_corruption",
                                    severity=Severity.HIGH,
                                    title=f"Inf values detected in tensor '{name}'",
                                    detail=f"Found {inf_count}/{arr.size} +/-Inf element(s) in {dtype} tensor.",
                                    location=f"{path.name}:{name}",
                                    remediation="Block corrupted checkpoint before serving.",
                                )
                            )
                        finite_mask = np.isfinite(arr)
                        if finite_mask.any():
                            max_abs = float(np.max(np.abs(arr[finite_mask])))
                            if max_abs > self._extreme_outlier_threshold:
                                outlier_tensors += 1
                                findings.append(
                                    Finding(
                                        rule_id="ST-017",
                                        category="tensor_corruption",
                                        severity=Severity.HIGH,
                                        title=f"Extreme numerical outlier in tensor '{name}'",
                                        detail=(
                                            f"Max |weight| = {max_abs:.4g} exceeds integrity bound "
                                            f"{self._extreme_outlier_threshold:.4g}."
                                        ),
                                        location=f"{path.name}:{name}",
                                        remediation="Audit training/quantization step for bit-flips or weight poisoning.",
                                    )
                                )

            # Check overlapping byte ranges and unreferenced smuggled gaps.
            intervals.sort(key=lambda item: (item[0], item[1]))
            prev_end = 0
            prev_name = ""
            unreferenced_bytes = 0
            for start, end, name in intervals:
                if prev_name and start < prev_end:
                    findings.append(
                        Finding(
                            rule_id="ST-013",
                            category="offset_overlap",
                            severity=Severity.CRITICAL,
                            title=f"Overlapping tensor byte offsets: '{prev_name}' and '{name}'",
                            detail=(
                                f"Tensor '{name}' starts at {start} before '{prev_name}' ends at {prev_end}."
                            ),
                            location=f"{path.name}:{name}",
                            remediation="Reject aliased/corrupted SafeTensors artifact.",
                        )
                    )
                elif start > prev_end:
                    unreferenced_bytes += start - prev_end
                prev_end = max(prev_end, end)
                prev_name = name

            if payload_size > prev_end:
                unreferenced_bytes += payload_size - prev_end

            if unreferenced_bytes > 0:
                findings.append(
                    Finding(
                        rule_id="ST-014",
                        category="data_smuggling",
                        severity=Severity.MEDIUM,
                        title="Unreferenced byte gap or trailing data in SafeTensors buffer",
                        detail=(
                            f"Detected {unreferenced_bytes} unreferenced byte(s) outside declared "
                            "tensor offsets."
                        ),
                        location=str(path),
                        remediation="Re-serialize SafeTensors cleanly to eliminate hidden payload gaps.",
                    )
                )

            metadata["tensor_count"] = str(tensor_count)
            metadata["nan_tensors"] = str(nan_tensors)
            metadata["inf_tensors"] = str(inf_tensors)
            metadata["outlier_tensors"] = str(outlier_tensors)
            metadata["unreferenced_bytes"] = str(unreferenced_bytes)

        return self._finish(path, sha256, size_bytes, findings, metadata)

    @staticmethod
    def _reject_json_nan_inf(constant: str) -> None:
        raise ValueError(f"Non-standard JSON constant {constant!r} is forbidden in SafeTensors header.")

    @staticmethod
    def _validate_metadata(meta: Any, filename: str, findings: list[Finding]) -> None:
        if not isinstance(meta, dict):
            findings.append(
                Finding(
                    rule_id="ST-META-001",
                    category="metadata_safety",
                    severity=Severity.HIGH,
                    title="Invalid SafeTensors __metadata__ type",
                    detail=f"Expected JSON object of string->string, got {type(meta).__name__}.",
                    location=f"{filename}:__metadata__",
                    remediation="Reject non-conformant SafeTensors metadata.",
                )
            )
            return

        for key, value in meta.items():
            if not isinstance(key, str) or not isinstance(value, str):
                findings.append(
                    Finding(
                        rule_id="ST-META-002",
                        category="metadata_safety",
                        severity=Severity.HIGH,
                        title=f"Non-string __metadata__ value for key '{key}'",
                        detail="SafeTensors specification requires string keys and string values.",
                        location=f"{filename}:__metadata__.{key}",
                        remediation="Sanitize metadata before deployment.",
                    )
                )
                continue

            for pattern in SUSPICIOUS_METADATA_PATTERNS:
                if pattern.search(value) or pattern.search(key):
                    findings.append(
                        Finding(
                            rule_id="ST-META-003",
                            category="metadata_injection",
                            severity=Severity.HIGH,
                            title=f"Suspicious executable/script pattern in __metadata__['{key}']",
                            detail=f"Matched pattern '{pattern.pattern}' in metadata entry.",
                            location=f"{filename}:__metadata__.{key}",
                            remediation="Strip untrusted metadata or reject model artifact.",
                        )
                    )
                    break

    @staticmethod
    def _finish(
        path: Path,
        sha256: str,
        size_bytes: int,
        findings: list[Finding],
        metadata: dict[str, str],
    ) -> ScanReport:
        return ScanReport(
            artifact_path=str(path),
            artifact_format=ArtifactFormat.SAFETENSORS,
            sha256=sha256,
            size_bytes=size_bytes,
            findings=tuple(findings),
            metadata=tuple(sorted(metadata.items())),
        )
