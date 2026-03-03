from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List

from vkbench.core.arch_v2 import ArchSpecV2
from vkbench.ir.types import KernelIR, OpIR, ProgramIR
from vkbench.sim.dsl import ForLoop, Instruction, Node, parse_program


_VREG_PATTERN = re.compile(r"^v(\d+)$")
_DTYPE_SIZE = 4


def _base_signature(*, fmt: str, simd_width: int) -> Dict[str, Any]:
    return {
        "parse_success": True,
        "parse_error": None,
        "format": fmt,
        "op_counts": {
            "add": 0,
            "mul": 0,
            "fma": 0,
            "load": 0,
            "store": 0,
            "reduce": 0,
            "other": 0,
        },
        "global_bytes_load": 0,
        "global_bytes_store": 0,
        "spad_bytes_load": 0,
        "spad_bytes_store": 0,
        "barrier_count": 0,
        "atomic_count": 0,
        "spad_peak_bytes": 0,
        "reg_vregs_used": None,
        "vector_width_used": int(simd_width),
    }


def _int_token(token: str | None, default: int) -> int:
    if token is None:
        return default
    token = token.strip()
    if token.startswith("-"):
        return int(token) if token[1:].isdigit() else default
    return int(token) if token.isdigit() else default


def _estimate_vector_elems(args: List[str], simd_width: int) -> int:
    if not args:
        return simd_width
    return max(1, _int_token(args[-1], simd_width))


def _offset_token(args: List[str], idx: int) -> int:
    if idx >= len(args):
        return 0
    return max(0, _int_token(args[idx], 0))


def _trip_count(loop: ForLoop) -> int:
    start = _int_token(loop.start, 0)
    end = _int_token(loop.end, start)
    step = _int_token(loop.step, 1)
    if step == 0:
        return 1
    if (step > 0 and end <= start) or (step < 0 and end >= start):
        return 1
    span = abs(end - start)
    return max(1, (span + abs(step) - 1) // abs(step))


def _update_vreg_usage(signature: Dict[str, Any], tokens: Iterable[str]) -> None:
    max_idx: int | None = signature["reg_vregs_used"]
    for t in tokens:
        m = _VREG_PATTERN.match(t.strip())
        if m is None:
            continue
        idx = int(m.group(1))
        max_idx = max(idx + 1, max_idx or 0)
    signature["reg_vregs_used"] = max_idx


def _category(op: str) -> str:
    op = op.lower()
    if op in {"vadd", "sadd", "ssub", "vadd_scalar"}:
        return "add"
    if op in {"vmul", "smul", "vscale"}:
        return "mul"
    if op in {"vfma"}:
        return "fma"
    if op in {"vload", "sload", "vload_spad"}:
        return "load"
    if op in {"vstore", "sstore", "vstore_spad"}:
        return "store"
    if op in {"vreduce_sum"}:
        return "reduce"
    return "other"


def _walk_dsl_nodes(nodes: List[Node], signature: Dict[str, Any], simd_width: int, multiplier: int) -> None:
    for node in nodes:
        if isinstance(node, ForLoop):
            _walk_dsl_nodes(
                node.body,
                signature=signature,
                simd_width=simd_width,
                multiplier=multiplier * _trip_count(node),
            )
            continue

        ins: Instruction = node
        op = ins.op.lower()
        c = _category(op)
        signature["op_counts"][c] += multiplier
        _update_vreg_usage(signature, ins.args)

        if op in {"barrier", "sync", "barrier_wait"}:
            signature["barrier_count"] += multiplier
        if op.startswith("atomic"):
            signature["atomic_count"] += multiplier

        if op == "vload":
            n = _estimate_vector_elems(ins.args, simd_width)
            signature["global_bytes_load"] += multiplier * n * _DTYPE_SIZE
        elif op == "sload":
            signature["global_bytes_load"] += multiplier * _DTYPE_SIZE
        elif op == "vstore":
            n = _estimate_vector_elems(ins.args, simd_width)
            signature["global_bytes_store"] += multiplier * n * _DTYPE_SIZE
        elif op == "sstore":
            signature["global_bytes_store"] += multiplier * _DTYPE_SIZE
        elif op == "vload_spad":
            n = _estimate_vector_elems(ins.args, simd_width)
            off = _offset_token(ins.args, 2)
            bytes_ = n * _DTYPE_SIZE
            signature["spad_bytes_load"] += multiplier * bytes_
            signature["spad_peak_bytes"] = max(signature["spad_peak_bytes"], (off + n) * _DTYPE_SIZE)
        elif op == "vstore_spad":
            n = _estimate_vector_elems(ins.args, simd_width)
            off = _offset_token(ins.args, 1)
            bytes_ = n * _DTYPE_SIZE
            signature["spad_bytes_store"] += multiplier * bytes_
            signature["spad_peak_bytes"] = max(signature["spad_peak_bytes"], (off + n) * _DTYPE_SIZE)


def _walk_ir_ops(ops: Iterable[OpIR], signature: Dict[str, Any]) -> None:
    for op in ops:
        opcode = op.opcode.lower()
        c = _category(opcode)
        signature["op_counts"][c] += 1

        attrs = op.attrs or {}
        if opcode.startswith("atomic"):
            signature["atomic_count"] += 1
        if opcode in {"barrier", "sync"}:
            signature["barrier_count"] += 1

        if "global_bytes_load" in attrs:
            signature["global_bytes_load"] += int(attrs["global_bytes_load"])
        if "global_bytes_store" in attrs:
            signature["global_bytes_store"] += int(attrs["global_bytes_store"])
        if "spad_bytes_load" in attrs:
            signature["spad_bytes_load"] += int(attrs["spad_bytes_load"])
        if "spad_bytes_store" in attrs:
            signature["spad_bytes_store"] += int(attrs["spad_bytes_store"])
        if "spad_peak_bytes" in attrs:
            signature["spad_peak_bytes"] = max(signature["spad_peak_bytes"], int(attrs["spad_peak_bytes"]))

        numel = int(attrs.get("numel", 0))
        if numel > 0 and c == "load":
            signature["global_bytes_load"] += numel * _DTYPE_SIZE
        if numel > 0 and c == "store":
            signature["global_bytes_store"] += numel * _DTYPE_SIZE


def _extract_from_dsl(program_text: str, simd_width: int) -> Dict[str, Any]:
    signature = _base_signature(fmt="dsl", simd_width=simd_width)
    try:
        nodes = parse_program(program_text)
    except Exception as e:
        failed = _base_signature(fmt="dsl", simd_width=simd_width)
        failed["parse_success"] = False
        failed["parse_error"] = str(e)
        failed["spad_peak_bytes"] = None
        return failed
    _walk_dsl_nodes(nodes, signature=signature, simd_width=simd_width, multiplier=1)
    return signature


def _extract_from_ir(program: ProgramIR | KernelIR, simd_width: int) -> Dict[str, Any]:
    signature = _base_signature(fmt="ir", simd_width=simd_width)
    if isinstance(program, KernelIR):
        _walk_ir_ops(program.ops, signature)
        return signature
    for kernel in program.kernels:
        _walk_ir_ops(kernel.ops, signature)
    return signature


def extract_signature(program: Any, *, arch_v2: ArchSpecV2, backend_name: str) -> Dict[str, Any]:
    """Extract deterministic static strategy signature from DSL or IR program."""
    del backend_name
    simd_width = max(1, int(arch_v2.compute.simd_width))
    if isinstance(program, str):
        return _extract_from_dsl(program, simd_width=simd_width)
    if isinstance(program, KernelIR):
        return _extract_from_ir(program, simd_width=simd_width)
    if isinstance(program, ProgramIR):
        return _extract_from_ir(program, simd_width=simd_width)

    out = _base_signature(fmt="ir", simd_width=simd_width)
    out["parse_success"] = False
    out["parse_error"] = f"Unsupported program type: {type(program).__name__}"
    out["spad_peak_bytes"] = None
    return out
