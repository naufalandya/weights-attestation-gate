"""Shared binary fixture builders for tests (all artifacts created inside tmp_path)."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np


def write_safetensors_file(
    path: Path,
    tensors: dict[str, np.ndarray],
    metadata: dict[str, Any] | None = None,
    trailing_bytes: bytes = b"",
) -> Path:
    dtype_map = {
        np.dtype("float32"): "F32",
        np.dtype("float16"): "F16",
        np.dtype("float64"): "F64",
        np.dtype("int8"): "I8",
        np.dtype("uint8"): "U8",
        np.dtype("int32"): "I32",
    }
    header: dict[str, Any] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name])
        raw = arr.tobytes()
        header[name] = {
            "dtype": dtype_map[arr.dtype],
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for chunk in chunks:
            fh.write(chunk)
        if trailing_bytes:
            fh.write(trailing_bytes)
    return path


def pb_varint(val: int) -> bytes:
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def pb_varint_field(field_num: int, val: int) -> bytes:
    return pb_varint((field_num << 3) | 0) + pb_varint(val)


def pb_len_field(field_num: int, payload: bytes) -> bytes:
    return pb_varint((field_num << 3) | 2) + pb_varint(len(payload)) + payload


def pb_kv(key: str, val: str) -> bytes:
    return pb_len_field(1, key.encode("utf-8")) + pb_len_field(2, val.encode("utf-8"))


def build_onnx_model(
    *,
    opset_domain: str = "",
    opset_version: int = 17,
    nodes: list[tuple[str, str, str, list[tuple[str, str]]]] | None = None,
    external_tensors: list[tuple[str, str]] | None = None,
    metadata_props: list[tuple[str, str]] | None = None,
    producer_name: str = "pytorch",
) -> bytes:
    """Build a valid binary ONNX ModelProto using protobuf wire format.

    Each node tuple is (name, op_type, domain, [(attr_name, attr_string_val), ...]).
    Each external_tensor tuple is (tensor_name, location_string).
    """
    graph_parts: list[bytes] = []
    for name, op_type, domain, attrs in nodes or []:
        node_parts = [
            pb_len_field(3, name.encode("utf-8")),
            pb_len_field(4, op_type.encode("utf-8")),
        ]
        if domain:
            node_parts.append(pb_len_field(7, domain.encode("utf-8")))
        for attr_name, attr_val in attrs:
            attr_proto = pb_len_field(1, attr_name.encode("utf-8")) + pb_len_field(
                4, attr_val.encode("utf-8")
            )
            node_parts.append(pb_len_field(5, attr_proto))
        graph_parts.append(pb_len_field(1, b"".join(node_parts)))

    for tname, loc in external_tensors or []:
        t_proto = (
            pb_len_field(8, tname.encode("utf-8"))
            + pb_varint_field(14, 1)  # EXTERNAL
            + pb_len_field(13, pb_kv("location", loc))
        )
        graph_parts.append(pb_len_field(5, t_proto))

    opset_proto = pb_len_field(1, opset_domain.encode("utf-8")) + pb_varint_field(2, opset_version)
    model_parts = [
        pb_varint_field(1, 9),  # ir_version
        pb_len_field(2, producer_name.encode("utf-8")),
        pb_len_field(7, b"".join(graph_parts)),
        pb_len_field(8, opset_proto),
    ]
    for k, v in metadata_props or []:
        model_parts.append(pb_len_field(14, pb_kv(k, v)))
    return b"".join(model_parts)
