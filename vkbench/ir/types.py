from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass(frozen=True)
class OpIR:
    opcode: str
    inputs: List[str] = field(default_factory=list)
    outputs: List[str] = field(default_factory=list)
    attrs: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class KernelIR:
    name: str
    ops: List[OpIR] = field(default_factory=list)
    attrs: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ProgramIR:
    kernels: List[KernelIR] = field(default_factory=list)
    attrs: Dict[str, Any] = field(default_factory=dict)


def validate_program_ir(program: ProgramIR) -> None:
    """Validate basic IR invariants."""
    if not isinstance(program, ProgramIR):
        raise TypeError("program must be ProgramIR")
    if not program.kernels:
        raise ValueError("ProgramIR must contain at least one kernel")
    for k in program.kernels:
        if not k.name:
            raise ValueError("KernelIR.name cannot be empty")
        for op in k.ops:
            if not op.opcode:
                raise ValueError("OpIR.opcode cannot be empty")
