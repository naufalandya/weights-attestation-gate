"""AST-based Clean Architecture boundary tests.

Guarantees:
  1. `weights_gate.domain` has ZERO external I/O, OS, serialization, network, or third-party imports.
  2. `weights_gate.domain` does NOT import from application, infrastructure, or interfaces.
  3. `weights_gate.application` does NOT import from infrastructure or interfaces (dependency inversion).
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "weights_gate"

ALLOWED_DOMAIN_STDLIB_ROOTS: frozenset[str] = frozenset(
    {
        "__future__",
        "abc",
        "collections",
        "dataclasses",
        "enum",
        "math",
        "re",
        "typing",
    }
)

FORBIDDEN_IO_AND_FRAMEWORK_MODULES: frozenset[str] = frozenset(
    {
        "os",
        "sys",
        "pathlib",
        "io",
        "json",
        "pickle",
        "pickletools",
        "struct",
        "hashlib",
        "subprocess",
        "socket",
        "http",
        "urllib",
        "zipfile",
        "tempfile",
        "argparse",
        "numpy",
        "torch",
        "safetensors",
        "cryptography",
        "onnx",
    }
)


def _extract_imports(py_file: Path) -> list[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)
    return imports


def test_domain_has_zero_io_and_zero_external_imports() -> None:
    domain_dir = SRC_ROOT / "domain"
    py_files = sorted(domain_dir.glob("*.py"))
    assert py_files, "Expected Python modules in domain/"

    violations: list[str] = []
    for py_file in py_files:
        for mod in _extract_imports(py_file):
            root = mod.split(".", 1)[0]
            if root in FORBIDDEN_IO_AND_FRAMEWORK_MODULES:
                violations.append(f"{py_file.name}: forbidden import '{mod}'")
            elif root == "weights_gate":
                if not mod.startswith("weights_gate.domain"):
                    violations.append(f"{py_file.name}: domain imports outer layer '{mod}'")
            elif root not in ALLOWED_DOMAIN_STDLIB_ROOTS:
                violations.append(f"{py_file.name}: non-pure import '{mod}'")

    assert not violations, "Domain purity violations:\n" + "\n".join(violations)


def test_application_does_not_depend_on_infrastructure_or_interfaces() -> None:
    app_dir = SRC_ROOT / "application"
    py_files = sorted(app_dir.glob("*.py"))
    assert py_files, "Expected Python modules in application/"

    violations: list[str] = []
    for py_file in py_files:
        for mod in _extract_imports(py_file):
            if mod.startswith(("weights_gate.infrastructure", "weights_gate.interfaces")):
                violations.append(f"{py_file.name}: illegal outer-layer import '{mod}'")
            root = mod.split(".", 1)[0]
            if root in {"numpy", "torch", "safetensors", "cryptography", "pickle", "pickletools"}:
                violations.append(f"{py_file.name}: framework leakage '{mod}'")

    assert not violations, "Application boundary violations:\n" + "\n".join(violations)
