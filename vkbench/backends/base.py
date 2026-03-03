from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict

import numpy as np

from vkbench.core.arch import ArchSpec
from vkbench.core.arch_v2 import ArchSpecV2
from vkbench.ir.types import ProgramIR


ProgramType = str | ProgramIR


@dataclass
class CompiledProgram:
    backend: str
    program: ProgramType
    program_format: str
    arch: ArchSpec
    arch_v2: ArchSpecV2
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BackendRunResult:
    outputs: Dict[str, np.ndarray]
    cycles: float
    profile: Dict[str, float] | None = None
    trace: list[str] | None = None


class Backend(ABC):
    """Base backend interface for execution + cycle simulation."""

    name: str

    @abstractmethod
    def compile(self, program: ProgramType, arch: ArchSpec, arch_v2: ArchSpecV2) -> CompiledProgram:
        raise NotImplementedError

    @abstractmethod
    def run(
        self,
        compiled: CompiledProgram,
        inputs: Dict[str, np.ndarray],
        outputs: Dict[str, np.ndarray],
        params: Dict[str, Any],
    ) -> BackendRunResult:
        raise NotImplementedError
