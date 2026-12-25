"""Static Pickle & PyTorch ZIP bytecode disassembler.

SECURITY GUARANTEE: Never invokes pickle.loads() or unpickles untrusted bytes.
Uses pickletools.genops() with a lightweight symbolic stack and memo table to
resolve GLOBAL, INST, and obfuscated STACK_GLOBAL references statically.
"""

from __future__ import annotations

import io
import pickletools
import zipfile
from pathlib import Path

from weights_gate.domain.models import ArtifactFormat, Finding, ScanReport, Severity
from weights_gate.infrastructure.hashing import Sha256DigestHasher

# Entire modules considered high-risk / code-execution capable in pickle streams.
DANGEROUS_MODULES: frozenset[str] = frozenset(
    {
        "os",
        "posix",
        "nt",
        "subprocess",
        "commands",
        "pty",
        "shutil",
        "sys",
        "ctypes",
        "socket",
        "webbrowser",
        "http",
        "urllib",
        "ftplib",
        "smtplib",
        "telnetlib",
        "marshal",
        "code",
        "codeop",
        "importlib",
        "runpy",
        "pip",
        "ensurepip",
        "pdb",
        "bdb",
        "gc",
        "inspect",
        "signal",
        "multiprocessing",
        "threading",
        "asyncio",
        "ssl",
        "xmlrpc",
        "tempfile",
        "glob",
        "pathlib",
    }
)

# Specific module.attribute pairs known for deserialization gadget chains or RCE.
DANGEROUS_CALLABLES: dict[str, frozenset[str]] = {
    "builtins": frozenset(
        {
            "eval",
            "exec",
            "compile",
            "__import__",
            "getattr",
            "setattr",
            "delattr",
            "open",
            "breakpoint",
            "globals",
            "locals",
            "vars",
            "input",
        }
    ),
    "__builtin__": frozenset(
        {
            "eval",
            "exec",
            "compile",
            "__import__",
            "getattr",
            "setattr",
            "delattr",
            "open",
            "globals",
            "locals",
        }
    ),
    "operator": frozenset({"attrgetter", "methodcaller", "itemgetter"}),
    "functools": frozenset({"partial", "reduce"}),
    "types": frozenset({"FunctionType", "CodeType", "ModuleType"}),
    "torch._utils": frozenset({"_rebuild_tensor", "_rebuild_tensor_v2", "_rebuild_parameter"}),
    "torch.serialization": frozenset({"load", "_load", "_legacy_load"}),
    "torch.hub": frozenset({"load", "load_state_dict_from_url", "download_url_to_file"}),
    "torch.jit": frozenset({"load", "script"}),
    "numpy.testing": frozenset({"_private", "run_module_suite"}),
    "numpy.f2py": frozenset({"compile"}),
    "scipy.io": frozenset({"loadmat"}),
    "pickle": frozenset({"loads", "load"}),
    "_pickle": frozenset({"loads", "load"}),
    "cPickle": frozenset({"loads", "load"}),
    "dill": frozenset({"loads", "load"}),
    "cloudpickle": frozenset({"loads", "load"}),
}

# Safe allowlist for standard PyTorch tensor reconstruction (still flagged as INFO/LOW if present,
# while torch._utils is explicitly monitored when chained with suspicious callables or strict mode).
BENIGN_STANDARD_GLOBALS: frozenset[tuple[str, str]] = frozenset(
    {
        ("collections", "OrderedDict"),
        ("builtins", "dict"),
        ("builtins", "list"),
        ("builtins", "tuple"),
        ("builtins", "set"),
        ("builtins", "frozenset"),
        ("builtins", "str"),
        ("builtins", "bytes"),
        ("builtins", "bytearray"),
        ("builtins", "int"),
        ("builtins", "float"),
        ("builtins", "bool"),
        ("builtins", "slice"),
        ("builtins", "complex"),
        ("codecs", "encode"),
    }
)

EXPLOIT_EXEC_OPCODES: frozenset[str] = frozenset(
    {"REDUCE", "BUILD", "INST", "OBJ", "NEWOBJ", "NEWOBJ_EX"}
)

STRING_PUSH_OPCODES: frozenset[str] = frozenset(
    {
        "STRING",
        "BINSTRING",
        "SHORT_BINSTRING",
        "UNICODE",
        "BINUNICODE",
        "SHORT_BINUNICODE",
        "BINUNICODE8",
    }
)

MAX_PICKLE_SCAN_BYTES = 64 * 1024 * 1024  # 64 MiB per pickle stream cap


class _GlobalRef:
    """Symbolic stack marker representing a resolved or unresolved global reference."""

    def __init__(self, module: str, name: str, via_stack_global: bool = False) -> None:
        self.module = module
        self.name = name
        self.via_stack_global = via_stack_global

    @property
    def fqname(self) -> str:
        return f"{self.module}.{self.name}" if self.name else self.module


def _classify_global(module: str, name: str) -> tuple[Severity | None, str]:
    """Classify a referenced (module, attribute) pair by supply-chain RCE risk."""
    top_module = module.split(".", 1)[0]

    if module in DANGEROUS_MODULES or top_module in DANGEROUS_MODULES:
        return (
            Severity.CRITICAL,
            f"Code-execution / OS-capable module '{module}.{name}' imported in pickle stream.",
        )

    if module == "torch._utils":
        return (
            Severity.HIGH,
            f"Internal PyTorch reconstruction hook '{module}.{name}' invoked in pickle stream; "
            "convert checkpoint to SafeTensors to eliminate pickle attack surface.",
        )

    if module in DANGEROUS_CALLABLES:
        if name in DANGEROUS_CALLABLES[module] or not name:
            return (
                Severity.CRITICAL,
                f"Dangerous callable '{module}.{name}' referenced in pickle stream.",
            )

    if (module, name) in BENIGN_STANDARD_GLOBALS:
        return None, ""

    # Unknown third-party or dynamic global import in model weights is risky.
    return (
        Severity.MEDIUM,
        f"Non-standard global '{module}.{name}' imported during pickle deserialization.",
    )


class PickleBytecodeScanner:
    """Statically disassembles Pickle streams and PyTorch ZIP archives via pickletools.genops."""

    def __init__(self, hasher: Sha256DigestHasher | None = None) -> None:
        self._hasher = hasher or Sha256DigestHasher()

    def scan(self, artifact_path: str) -> ScanReport:
        path = Path(artifact_path)
        size_bytes = path.stat().st_size
        sha256 = self._hasher.sha256_file(artifact_path)
        findings: list[Finding] = []
        metadata: dict[str, str] = {}

        with path.open("rb") as fh:
            magic = fh.read(4)

        if magic == b"PK\x03\x04":
            fmt = ArtifactFormat.PYTORCH_ZIP
            self._scan_pytorch_zip(path, findings, metadata)
        else:
            fmt = ArtifactFormat.PICKLE
            raw = path.read_bytes()
            if len(raw) > MAX_PICKLE_SCAN_BYTES:
                findings.append(
                    Finding(
                        rule_id="PKL-000",
                        category="pickle_safety",
                        severity=Severity.HIGH,
                        title="Oversized pickle stream exceeds static inspection limit",
                        detail=f"File size {len(raw)} bytes exceeds cap of {MAX_PICKLE_SCAN_BYTES} bytes.",
                        location=str(path),
                        remediation="Migrate weights to SafeTensors format.",
                    )
                )
            else:
                self._scan_pickle_bytes(raw, location=path.name, findings=findings, metadata=metadata)

        return ScanReport(
            artifact_path=str(path),
            artifact_format=fmt,
            sha256=sha256,
            size_bytes=size_bytes,
            findings=tuple(findings),
            metadata=tuple(sorted(metadata.items())),
        )

    def _scan_pytorch_zip(
        self, path: Path, findings: list[Finding], metadata: dict[str, str]
    ) -> None:
        pickle_members = 0
        try:
            with zipfile.ZipFile(path, "r") as zf:
                infos = zf.infolist()
                metadata["zip_entries"] = str(len(infos))
                for info in infos:
                    member_name = info.filename
                    if ".." in Path(member_name).parts or member_name.startswith(("/", "\\")):
                        findings.append(
                            Finding(
                                rule_id="PKL-ZIP-001",
                                category="archive_security",
                                severity=Severity.CRITICAL,
                                title="Path traversal entry inside PyTorch ZIP archive",
                                detail=f"Archive member '{member_name}' escapes extraction root.",
                                location=f"{path.name}:{member_name}",
                                remediation="Reject untrusted archive and rebuild checkpoint cleanly.",
                            )
                        )
                    if member_name.endswith(".pkl") or member_name.endswith("data.pkl"):
                        pickle_members += 1
                        if info.file_size > MAX_PICKLE_SCAN_BYTES:
                            findings.append(
                                Finding(
                                    rule_id="PKL-ZIP-002",
                                    category="pickle_safety",
                                    severity=Severity.HIGH,
                                    title="Oversized embedded pickle member",
                                    detail=(
                                        f"Member '{member_name}' uncompressed size "
                                        f"{info.file_size} bytes exceeds scan cap."
                                    ),
                                    location=f"{path.name}:{member_name}",
                                    remediation="Convert PyTorch archive to SafeTensors.",
                                )
                            )
                            continue
                        raw = zf.read(info)
                        self._scan_pickle_bytes(
                            raw,
                            location=f"{path.name}:{member_name}",
                            findings=findings,
                            metadata=metadata,
                        )
        except zipfile.BadZipFile as exc:
            findings.append(
                Finding(
                    rule_id="PKL-ZIP-003",
                    category="structural_integrity",
                    severity=Severity.HIGH,
                    title="Corrupted ZIP archive header",
                    detail=f"Failed to parse PyTorch ZIP container: {exc}",
                    location=str(path),
                    remediation="Re-export checkpoint and verify SHA-256 checksum.",
                )
            )
        metadata["pickle_members_scanned"] = str(pickle_members)

    def _scan_pickle_bytes(
        self,
        data: bytes,
        location: str,
        findings: list[Finding],
        metadata: dict[str, str],
    ) -> None:
        stack: list[object] = []
        memo: dict[int, object] = {}
        op_count = 0
        proto_version = 0
        dangerous_refs_seen: list[str] = []
        stack_global_count = 0
        exec_op_count = 0

        try:
            for opcode, arg, pos in pickletools.genops(io.BytesIO(data)):
                op_count += 1
                name = opcode.name

                if name == "PROTO" and isinstance(arg, int):
                    proto_version = arg
                    continue

                if name in STRING_PUSH_OPCODES:
                    stack.append(str(arg))
                    continue

                if name in {"INT", "BININT", "BININT1", "BININT2", "LONG", "LONG1", "LONG4", "FLOAT", "BINFLOAT"}:
                    stack.append(arg)
                    continue

                if name in {"NONE", "NEWTRUE", "NEWFALSE"}:
                    stack.append(arg)
                    continue

                if name in {"EMPTY_TUPLE", "EMPTY_LIST", "EMPTY_DICT", "EMPTY_SET"}:
                    stack.append(())
                    continue

                if name == "MARK":
                    stack.append("<MARK>")
                    continue

                if name == "POP":
                    if stack:
                        stack.pop()
                    continue

                if name == "POP_MARK":
                    while stack and stack.pop() != "<MARK>":
                        pass
                    continue

                if name == "DUP":
                    if stack:
                        stack.append(stack[-1])
                    continue

                if name == "MEMOIZE":
                    if stack:
                        memo[len(memo)] = stack[-1]
                    continue

                if name in {"PUT", "BINPUT", "LONG_BINPUT"}:
                    if stack and isinstance(arg, int):
                        memo[arg] = stack[-1]
                    continue

                if name in {"GET", "BINGET", "LONG_BINGET"}:
                    if isinstance(arg, int):
                        stack.append(memo.get(arg, f"<memo:{arg}>"))
                    continue

                if name in {"TUPLE", "LIST", "FROZENSET"}:
                    items: list[object] = []
                    while stack:
                        top = stack.pop()
                        if top == "<MARK>":
                            break
                        items.append(top)
                    items.reverse()
                    stack.append(tuple(items))
                    continue

                if name == "TUPLE1":
                    a = stack.pop() if stack else None
                    stack.append((a,))
                    continue
                if name == "TUPLE2":
                    b = stack.pop() if stack else None
                    a = stack.pop() if stack else None
                    stack.append((a, b))
                    continue
                if name == "TUPLE3":
                    c = stack.pop() if stack else None
                    b = stack.pop() if stack else None
                    a = stack.pop() if stack else None
                    stack.append((a, b, c))
                    continue

                if name == "GLOBAL":
                    raw_global = str(arg or "")
                    parts = raw_global.split(" ", 1)
                    mod = parts[0]
                    attr = parts[1] if len(parts) > 1 else ""
                    ref = _GlobalRef(mod, attr, via_stack_global=False)
                    stack.append(ref)
                    sev, detail = _classify_global(mod, attr)
                    if sev is not None:
                        dangerous_refs_seen.append(ref.fqname)
                        findings.append(
                            Finding(
                                rule_id="PKL-001",
                                category="pickle_code_execution",
                                severity=sev,
                                title=f"Dangerous pickle GLOBAL import: {ref.fqname}",
                                detail=f"{detail} (byte offset {pos})",
                                location=f"{location}@{pos}",
                                remediation="Do not load untrusted pickle checkpoints; export weights to SafeTensors.",
                            )
                        )
                    continue

                if name == "STACK_GLOBAL":
                    stack_global_count += 1
                    attr_val = stack.pop() if stack else "<unknown>"
                    mod_val = stack.pop() if stack else "<unknown>"
                    mod = str(mod_val)
                    attr = str(attr_val)
                    ref = _GlobalRef(mod, attr, via_stack_global=True)
                    stack.append(ref)
                    sev, detail = _classify_global(mod, attr)
                    # Even if obfuscated/unresolved via dynamic stack construction, STACK_GLOBAL
                    # with non-string or dangerous targets is a prime exploit technique.
                    if sev is not None:
                        dangerous_refs_seen.append(ref.fqname)
                        findings.append(
                            Finding(
                                rule_id="PKL-002",
                                category="pickle_obfuscation",
                                severity=Severity.CRITICAL if sev == Severity.CRITICAL else sev,
                                title=f"Obfuscated STACK_GLOBAL import: {ref.fqname}",
                                detail=(
                                    f"STACK_GLOBAL dynamically resolved '{ref.fqname}' at byte offset {pos}. "
                                    f"{detail}"
                                ),
                                location=f"{location}@{pos}",
                                remediation="Block artifact immediately; STACK_GLOBAL is commonly used to evade naive string scanners.",
                            )
                        )
                    elif not isinstance(mod_val, str) or not isinstance(attr_val, str):
                        findings.append(
                            Finding(
                                rule_id="PKL-003",
                                category="pickle_obfuscation",
                                severity=Severity.HIGH,
                                title="Dynamically constructed STACK_GLOBAL target",
                                detail=(
                                    f"STACK_GLOBAL at offset {pos} consumed non-literal stack values "
                                    f"({mod_val!r}, {attr_val!r}), indicating obfuscation."
                                ),
                                location=f"{location}@{pos}",
                                remediation="Reject obfuscated pickle payload.",
                            )
                        )
                    continue

                if name == "INST":
                    exec_op_count += 1
                    raw_inst = str(arg or "")
                    parts = raw_inst.split(" ", 1)
                    mod = parts[0]
                    attr = parts[1] if len(parts) > 1 else ""
                    sev, detail = _classify_global(mod, attr)
                    findings.append(
                        Finding(
                            rule_id="PKL-004",
                            category="pickle_code_execution",
                            severity=sev or Severity.HIGH,
                            title=f"INST opcode instantiates callable: {mod}.{attr}",
                            detail=f"INST at offset {pos} constructs '{mod}.{attr}'. {detail}",
                            location=f"{location}@{pos}",
                            remediation="Reject pickle payloads invoking INST.",
                        )
                    )
                    # Clear up to mark
                    while stack and stack.pop() != "<MARK>":
                        pass
                    stack.append(_GlobalRef(mod, attr))
                    continue

                if name in {"REDUCE", "NEWOBJ", "NEWOBJ_EX", "OBJ", "BUILD"}:
                    exec_op_count += 1
                    target_desc = "<unknown>"
                    target_ref: _GlobalRef | None = None

                    if name == "REDUCE":
                        _args = stack.pop() if stack else None
                        callee = stack.pop() if stack else None
                        if isinstance(callee, _GlobalRef):
                            target_ref = callee
                            target_desc = callee.fqname
                        else:
                            target_desc = repr(callee)
                        stack.append(f"<result:{target_desc}>")
                    elif name in {"NEWOBJ", "NEWOBJ_EX"}:
                        if name == "NEWOBJ_EX" and stack:
                            stack.pop()  # kwargs
                        if stack:
                            stack.pop()  # args
                        cls_obj = stack.pop() if stack else None
                        if isinstance(cls_obj, _GlobalRef):
                            target_ref = cls_obj
                            target_desc = cls_obj.fqname
                        stack.append(f"<instance:{target_desc}>")
                    elif name == "OBJ":
                        obj_items: list[object] = []
                        while stack:
                            top = stack.pop()
                            if top == "<MARK>":
                                break
                            obj_items.append(top)
                        obj_items.reverse()
                        if obj_items and isinstance(obj_items[0], _GlobalRef):
                            target_ref = obj_items[0]
                            target_desc = target_ref.fqname
                        stack.append(f"<obj:{target_desc}>")
                    elif name == "BUILD":
                        _state = stack.pop() if stack else None
                        inst = stack[-1] if stack else None
                        if isinstance(inst, _GlobalRef):
                            target_ref = inst
                            target_desc = inst.fqname
                        else:
                            target_desc = repr(inst)

                    if target_ref is not None:
                        sev, _ = _classify_global(target_ref.module, target_ref.name)
                        if sev is not None or target_ref.via_stack_global:
                            chain_sev = (
                                Severity.CRITICAL
                                if sev in (Severity.CRITICAL, Severity.HIGH)
                                else Severity.HIGH
                            )
                            findings.append(
                                Finding(
                                    rule_id="PKL-005",
                                    category="pickle_exploit_chain",
                                    severity=chain_sev,
                                    title=f"Exploit execution chain via {name} on {target_desc}",
                                    detail=(
                                        f"Opcode {name} at byte offset {pos} executes callable "
                                        f"'{target_desc}' (via_stack_global={target_ref.via_stack_global})."
                                    ),
                                    location=f"{location}@{pos}",
                                    remediation="Block deployment; convert model to SafeTensors.",
                                )
                            )
                    elif name == "BUILD":
                        # BUILD mutates arbitrary object __dict__ / calls __setstate__
                        findings.append(
                            Finding(
                                rule_id="PKL-006",
                                category="pickle_exploit_chain",
                                severity=Severity.HIGH,
                                title="Arbitrary state mutation via BUILD opcode",
                                detail=(
                                    f"BUILD opcode at offset {pos} invokes __setstate__ or mutates "
                                    f"object state on {target_desc}, a common gadget-chain vector."
                                ),
                                location=f"{location}@{pos}",
                                remediation="Inspect or reject pickle artifact; prefer SafeTensors.",
                            )
                        )
                    continue

                if name in {"EXT1", "EXT2", "EXT4"}:
                    findings.append(
                        Finding(
                            rule_id="PKL-007",
                            category="pickle_extension_abuse",
                            severity=Severity.HIGH,
                            title=f"Copyreg extension opcode {name} detected",
                            detail=f"Opcode {name} (code={arg}) at offset {pos} resolves copyreg extension registry.",
                            location=f"{location}@{pos}",
                            remediation="Reject extension-registry pickle streams.",
                        )
                    )
                    stack.append(f"<ext:{arg}>")
                    continue

                if name in {"PERSID", "BINPERSID"}:
                    findings.append(
                        Finding(
                            rule_id="PKL-008",
                            category="pickle_persistent_id",
                            severity=Severity.MEDIUM,
                            title=f"Persistent ID opcode {name} detected",
                            detail=f"Opcode {name} at offset {pos} invokes external persistent_load hook.",
                            location=f"{location}@{pos}",
                            remediation="Verify checkpoint origin or migrate to SafeTensors.",
                        )
                    )
                    if name == "BINPERSID" and stack:
                        stack.pop()
                    stack.append("<persid>")
                    continue

        except Exception as exc:
            findings.append(
                Finding(
                    rule_id="PKL-099",
                    category="structural_integrity",
                    severity=Severity.HIGH,
                    title="Malformed or truncated pickle bytecode stream",
                    detail=f"Static disassembler halted at op #{op_count}: {exc}",
                    location=location,
                    remediation="Reject corrupted or intentionally malformed pickle stream.",
                )
            )

        metadata["pickle_protocol"] = str(proto_version)
        metadata["pickle_opcodes_scanned"] = str(op_count)
        metadata["pickle_stack_globals"] = str(stack_global_count)
        metadata["pickle_exec_opcodes"] = str(exec_op_count)
        metadata["pickle_dangerous_refs"] = str(len(dangerous_refs_seen))
