"""Pure-Python ONNX Protobuf wire-format security inspector.

Decodes ONNX ModelProto / GraphProto / NodeProto / TensorProto / AttributeProto /
OperatorSetIdProto / FunctionProto directly from binary protobuf wire format with
zero dependency on external onnx runtime packages.

Detects:
  1. Untrusted custom domains and custom ops outside ai.onnx / ai.onnx.ml
  2. External data path traversal (../, absolute paths, UNC paths, URI schemes)
  3. Embedded script / code-execution hooks in metadata, docstrings, or node attributes
"""

from __future__ import annotations

import re
from pathlib import Path

from weights_gate.domain.models import ArtifactFormat, Finding, ScanReport, Severity
from weights_gate.infrastructure.hashing import Sha256DigestHasher

TRUSTED_ONNX_DOMAINS: frozenset[str] = frozenset(
    {
        "",
        "ai.onnx",
        "ai.onnx.ml",
        "ai.onnx.preview.training",
    }
)

SUSPICIOUS_OP_TYPES: frozenset[str] = frozenset(
    {
        "PyOp",
        "PythonOp",
        "ShellOp",
        "Script",
        "Eval",
        "Exec",
        "CustomPyFunc",
        "ExternalCall",
    }
)

SCRIPT_HOOK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bimport\s+(os|subprocess|sys|socket|ctypes|urllib|requests)\b", re.IGNORECASE),
    re.compile(r"__import__\s*\(", re.IGNORECASE),
    re.compile(r"\b(eval|exec)\s*\(", re.IGNORECASE),
    re.compile(r"\bos\.system\s*\(", re.IGNORECASE),
    re.compile(r"\bsubprocess\.(Popen|run|call|check_output)\b", re.IGNORECASE),
    re.compile(r"^\s*#!/(bin|usr/bin)/", re.MULTILINE),
    re.compile(r"\b(powershell|cmd\.exe|/bin/sh|/bin/bash)\b", re.IGNORECASE),
)

URI_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
WINDOWS_DRIVE_RE = re.compile(r"^[a-zA-Z]:[\\/]")


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    length = len(buf)
    while pos < length:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, pos
        shift += 7
        if shift > 64:
            raise ValueError("Varint overflow in protobuf wire stream.")
    raise ValueError("Truncated varint in protobuf wire stream.")


def _iter_protobuf_fields(buf: bytes) -> list[tuple[int, int, int | bytes]]:
    """Decode raw (field_number, wire_type, value) tuples from a protobuf message buffer."""
    fields: list[tuple[int, int, int | bytes]] = []
    pos = 0
    length = len(buf)
    while pos < length:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 0:
            raise ValueError("Invalid protobuf field number 0.")
        if wire_type == 0:  # varint
            val, pos = _read_varint(buf, pos)
            fields.append((field_num, wire_type, val))
        elif wire_type == 1:  # 64-bit fixed
            if pos + 8 > length:
                raise ValueError("Truncated 64-bit fixed field.")
            fields.append((field_num, wire_type, buf[pos : pos + 8]))
            pos += 8
        elif wire_type == 2:  # length-delimited
            size, pos = _read_varint(buf, pos)
            if pos + size > length:
                raise ValueError("Truncated length-delimited field.")
            fields.append((field_num, wire_type, buf[pos : pos + size]))
            pos += size
        elif wire_type == 5:  # 32-bit fixed
            if pos + 4 > length:
                raise ValueError("Truncated 32-bit fixed field.")
            fields.append((field_num, wire_type, buf[pos : pos + 4]))
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire_type}.")
    return fields


def _safe_utf8(raw: bytes) -> str:
    return raw.decode("utf-8", errors="replace")


def _parse_kv_entry(buf: bytes) -> tuple[str, str]:
    key = ""
    value = ""
    for fnum, wtype, val in _iter_protobuf_fields(buf):
        if wtype == 2 and isinstance(val, bytes):
            if fnum == 1:
                key = _safe_utf8(val)
            elif fnum == 2:
                value = _safe_utf8(val)
    return key, value


def _is_unsafe_external_path(location: str) -> str | None:
    if "\x00" in location:
        return "contains null byte"
    if URI_SCHEME_RE.match(location):
        return "uses external URI scheme"
    if location.startswith("/") or location.startswith("\\") or WINDOWS_DRIVE_RE.match(location):
        return "uses absolute or UNC filesystem path"
    normalized = location.replace("\\", "/")
    parts = [p for p in normalized.split("/") if p]
    if ".." in parts:
        return "contains parent-directory path traversal ('..')"
    return None


class OnnxBinaryScanner:
    """Inspects ONNX ModelProto binaries for custom ops, external-data traversal, and script hooks."""

    def __init__(
        self,
        hasher: Sha256DigestHasher | None = None,
        trusted_domains: frozenset[str] = TRUSTED_ONNX_DOMAINS,
    ) -> None:
        self._hasher = hasher or Sha256DigestHasher()
        self._trusted_domains = trusted_domains

    def scan(self, artifact_path: str) -> ScanReport:
        path = Path(artifact_path)
        size_bytes = path.stat().st_size
        sha256 = self._hasher.sha256_file(artifact_path)
        findings: list[Finding] = []
        metadata: dict[str, str] = {}

        raw = path.read_bytes()
        if not raw:
            findings.append(
                Finding(
                    rule_id="ONNX-001",
                    category="structural_integrity",
                    severity=Severity.CRITICAL,
                    title="Empty ONNX binary",
                    detail="ONNX file is 0 bytes.",
                    location=str(path),
                    remediation="Re-export ONNX model cleanly.",
                )
            )
            return self._finish(path, sha256, size_bytes, findings, metadata)

        try:
            top_fields = _iter_protobuf_fields(raw)
        except Exception as exc:
            findings.append(
                Finding(
                    rule_id="ONNX-002",
                    category="structural_integrity",
                    severity=Severity.CRITICAL,
                    title="Malformed ONNX protobuf wire structure",
                    detail=f"Failed to decode ModelProto: {exc}",
                    location=str(path),
                    remediation="Reject corrupted ONNX artifact.",
                )
            )
            return self._finish(path, sha256, size_bytes, findings, metadata)

        ir_version = 0
        opset_domains: list[str] = []
        node_count = 0
        initializer_count = 0

        for fnum, wtype, val in top_fields:
            if fnum == 1 and wtype == 0 and isinstance(val, int):
                ir_version = val
                metadata["ir_version"] = str(ir_version)
            elif fnum == 2 and wtype == 2 and isinstance(val, bytes):
                producer = _safe_utf8(val)
                metadata["producer_name"] = producer
                self._check_script_hooks(producer, f"{path.name}:producer_name", findings)
            elif fnum == 4 and wtype == 2 and isinstance(val, bytes):
                model_domain = _safe_utf8(val)
                if model_domain and model_domain not in self._trusted_domains:
                    findings.append(
                        Finding(
                            rule_id="ONNX-010",
                            category="onnx_custom_domain",
                            severity=Severity.MEDIUM,
                            title=f"Non-standard model domain '{model_domain}'",
                            detail=f"ModelProto declares domain '{model_domain}'.",
                            location=f"{path.name}:domain",
                            remediation="Verify domain provenance or restrict to ai.onnx.",
                        )
                    )
            elif fnum == 6 and wtype == 2 and isinstance(val, bytes):
                self._check_script_hooks(_safe_utf8(val), f"{path.name}:doc_string", findings)
            elif fnum == 8 and wtype == 2 and isinstance(val, bytes):
                # OperatorSetIdProto: 1=domain, 2=version
                domain = ""
                version = 0
                for ofnum, owtype, oval in _iter_protobuf_fields(val):
                    if ofnum == 1 and owtype == 2 and isinstance(oval, bytes):
                        domain = _safe_utf8(oval)
                    elif ofnum == 2 and owtype == 0 and isinstance(oval, int):
                        version = oval
                opset_domains.append(f"{domain or 'ai.onnx'}:{version}")
                if domain not in self._trusted_domains:
                    findings.append(
                        Finding(
                            rule_id="ONNX-011",
                            category="onnx_custom_domain",
                            severity=Severity.HIGH,
                            title=f"Untrusted ONNX opset domain '{domain}' (v{version})",
                            detail=(
                                f"opset_import references custom domain '{domain}' outside trusted "
                                f"domains {sorted(d or 'ai.onnx' for d in self._trusted_domains)}."
                            ),
                            location=f"{path.name}:opset_import",
                            remediation="Reject custom operator libraries unless explicitly audited and allowlisted.",
                        )
                    )
            elif fnum == 14 and wtype == 2 and isinstance(val, bytes):
                # metadata_props: StringStringEntryProto
                k, v = _parse_kv_entry(val)
                self._check_script_hooks(v, f"{path.name}:metadata_props[{k}]", findings)
                self._check_script_hooks(k, f"{path.name}:metadata_props_key[{k}]", findings)
            elif fnum == 7 and wtype == 2 and isinstance(val, bytes):
                # GraphProto
                n_cnt, i_cnt = self._inspect_graph(val, path.name, findings)
                node_count += n_cnt
                initializer_count += i_cnt
            elif fnum == 20 and wtype == 2 and isinstance(val, bytes):
                # FunctionProto: 1=name, 6=node, 10=domain
                fn_name = ""
                fn_domain = ""
                fn_nodes: list[bytes] = []
                for ffnum, fwtype, fval in _iter_protobuf_fields(val):
                    if ffnum == 1 and fwtype == 2 and isinstance(fval, bytes):
                        fn_name = _safe_utf8(fval)
                    elif ffnum == 10 and fwtype == 2 and isinstance(fval, bytes):
                        fn_domain = _safe_utf8(fval)
                    elif ffnum == 6 and fwtype == 2 and isinstance(fval, bytes):
                        fn_nodes.append(fval)
                if fn_domain not in self._trusted_domains:
                    findings.append(
                        Finding(
                            rule_id="ONNX-012",
                            category="onnx_custom_domain",
                            severity=Severity.HIGH,
                            title=f"Custom ONNX function '{fn_name}' in untrusted domain '{fn_domain}'",
                            detail=f"FunctionProto '{fn_name}' uses untrusted domain '{fn_domain}'.",
                            location=f"{path.name}:function:{fn_name}",
                            remediation="Audit or strip custom ONNX functions before deployment.",
                        )
                    )
                for fn_node in fn_nodes:
                    self._inspect_node(fn_node, f"{path.name}:function:{fn_name}", findings)

        if ir_version == 0 and node_count == 0 and initializer_count == 0:
            findings.append(
                Finding(
                    rule_id="ONNX-003",
                    category="structural_integrity",
                    severity=Severity.HIGH,
                    title="Unrecognized ONNX ModelProto (missing IR version and graph)",
                    detail="Protobuf decoded without ONNX ir_version or graph fields.",
                    location=str(path),
                    remediation="Ensure file is a valid ONNX ModelProto.",
                )
            )

        metadata["opsets"] = ",".join(opset_domains)
        metadata["graph_nodes"] = str(node_count)
        metadata["graph_initializers"] = str(initializer_count)
        return self._finish(path, sha256, size_bytes, findings, metadata)

    def _inspect_graph(
        self, graph_bytes: bytes, location: str, findings: list[Finding]
    ) -> tuple[int, int]:
        nodes = 0
        initializers = 0
        for fnum, wtype, val in _iter_protobuf_fields(graph_bytes):
            if fnum == 1 and wtype == 2 and isinstance(val, bytes):
                nodes += 1
                self._inspect_node(val, location, findings)
            elif fnum == 5 and wtype == 2 and isinstance(val, bytes):
                initializers += 1
                self._inspect_tensor(val, location, findings)
            elif fnum == 10 and wtype == 2 and isinstance(val, bytes):
                self._check_script_hooks(_safe_utf8(val), f"{location}:graph.doc_string", findings)
        return nodes, initializers

    def _inspect_node(self, node_bytes: bytes, location: str, findings: list[Finding]) -> None:
        node_name = ""
        op_type = ""
        domain = ""
        attributes: list[bytes] = []

        for fnum, wtype, val in _iter_protobuf_fields(node_bytes):
            if fnum == 3 and wtype == 2 and isinstance(val, bytes):
                node_name = _safe_utf8(val)
            elif fnum == 4 and wtype == 2 and isinstance(val, bytes):
                op_type = _safe_utf8(val)
            elif fnum == 5 and wtype == 2 and isinstance(val, bytes):
                attributes.append(val)
            elif fnum == 7 and wtype == 2 and isinstance(val, bytes):
                domain = _safe_utf8(val)
            elif fnum == 6 and wtype == 2 and isinstance(val, bytes):
                self._check_script_hooks(_safe_utf8(val), f"{location}:node:{node_name}.doc", findings)

        node_loc = f"{location}:node:{node_name or op_type}"

        if domain not in self._trusted_domains:
            findings.append(
                Finding(
                    rule_id="ONNX-013",
                    category="onnx_custom_op",
                    severity=Severity.HIGH,
                    title=f"Node '{node_name or op_type}' uses untrusted custom domain '{domain}'",
                    detail=f"Operator '{op_type}' executes in untrusted custom domain '{domain}'.",
                    location=node_loc,
                    remediation="Replace custom operator with standard ai.onnx ops or allowlist explicitly.",
                )
            )

        if op_type in SUSPICIOUS_OP_TYPES:
            findings.append(
                Finding(
                    rule_id="ONNX-014",
                    category="onnx_code_execution",
                    severity=Severity.CRITICAL,
                    title=f"Executable/script ONNX custom operator '{op_type}' detected",
                    detail=f"Operator '{op_type}' in domain '{domain or 'ai.onnx'}' enables arbitrary code execution.",
                    location=node_loc,
                    remediation="Block deployment immediately; script operators are forbidden in production graphs.",
                )
            )

        for attr_bytes in attributes:
            self._inspect_attribute(attr_bytes, node_loc, findings)

    def _inspect_attribute(self, attr_bytes: bytes, node_loc: str, findings: list[Finding]) -> None:
        attr_name = ""
        for fnum, wtype, val in _iter_protobuf_fields(attr_bytes):
            if fnum == 1 and wtype == 2 and isinstance(val, bytes):
                attr_name = _safe_utf8(val)
            elif fnum in (4, 8) and wtype == 2 and isinstance(val, bytes):
                # AttributeProto.s (field 4) or AttributeProto.strings (field 8)
                self._check_script_hooks(
                    _safe_utf8(val), f"{node_loc}:attr[{attr_name}]", findings
                )
            elif fnum == 6 and wtype == 2 and isinstance(val, bytes):
                # Nested subgraph AttributeProto.g
                self._inspect_graph(val, f"{node_loc}:subgraph[{attr_name}]", findings)
            elif fnum == 5 and wtype == 2 and isinstance(val, bytes):
                # Embedded TensorProto AttributeProto.t
                self._inspect_tensor(val, f"{node_loc}:attr_tensor[{attr_name}]", findings)

    def _inspect_tensor(self, tensor_bytes: bytes, location: str, findings: list[Finding]) -> None:
        tensor_name = ""
        data_location = 0
        external_entries: list[tuple[str, str]] = []

        for fnum, wtype, val in _iter_protobuf_fields(tensor_bytes):
            if fnum == 8 and wtype == 2 and isinstance(val, bytes):
                tensor_name = _safe_utf8(val)
            elif fnum == 14 and wtype == 0 and isinstance(val, int):
                data_location = val
            elif fnum == 13 and wtype == 2 and isinstance(val, bytes):
                external_entries.append(_parse_kv_entry(val))

        tensor_loc = f"{location}:tensor:{tensor_name or '<unnamed>'}"
        for key, value in external_entries:
            if key == "location":
                reason = _is_unsafe_external_path(value)
                if reason is not None:
                    findings.append(
                        Finding(
                            rule_id="ONNX-020",
                            category="onnx_path_traversal",
                            severity=Severity.CRITICAL,
                            title=f"External tensor data path traversal in '{tensor_name}'",
                            detail=(
                                f"TensorProto external_data location '{value}' is unsafe ({reason}); "
                                "can read arbitrary host files during ONNX Runtime load."
                            ),
                            location=tensor_loc,
                            remediation="Reject ONNX model; external data paths must be strictly relative inside model directory.",
                        )
                    )
            self._check_script_hooks(value, f"{tensor_loc}:external_data[{key}]", findings)

        if data_location == 1 and not any(k == "location" for k, _ in external_entries):
            findings.append(
                Finding(
                    rule_id="ONNX-021",
                    category="structural_integrity",
                    severity=Severity.MEDIUM,
                    title=f"External data tensor '{tensor_name}' missing location entry",
                    detail="TensorProto sets data_location=EXTERNAL (1) without an external_data 'location' key.",
                    location=tensor_loc,
                    remediation="Re-export ONNX model with valid external data bindings.",
                )
            )

    @staticmethod
    def _check_script_hooks(text: str, location: str, findings: list[Finding]) -> None:
        if not text:
            return
        for pattern in SCRIPT_HOOK_PATTERNS:
            if pattern.search(text):
                findings.append(
                    Finding(
                        rule_id="ONNX-030",
                        category="onnx_embedded_script",
                        severity=Severity.CRITICAL,
                        title="Embedded executable script/hook detected in ONNX metadata or attribute",
                        detail=f"Matched pattern '{pattern.pattern}' in '{text[:120]}'.",
                        location=location,
                        remediation="Remove embedded script hooks and reject untrusted ONNX artifact.",
                    )
                )
                return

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
            artifact_format=ArtifactFormat.ONNX,
            sha256=sha256,
            size_bytes=size_bytes,
            findings=tuple(findings),
            metadata=tuple(sorted(metadata.items())),
        )
