from __future__ import annotations

from typing import Any, Dict

import numpy as np

from vkbench.backends.base import Backend, BackendRunResult, CompiledProgram, ProgramType
from vkbench.core.arch import ArchSpec
from vkbench.core.arch_v2 import ArchSpecV2
from vkbench.ir.types import ProgramIR
from vkbench.sim.interpreter import Interpreter


class InterpBackend(Backend):
    """Default backend: run DSL with existing interpreter."""

    name = "interp"

    def compile(self, program: ProgramType, arch: ArchSpec, arch_v2: ArchSpecV2) -> CompiledProgram:
        if isinstance(program, ProgramIR):
            raise NotImplementedError("interp backend currently accepts DSL text only")
        return CompiledProgram(
            backend=self.name,
            program=program,
            program_format="dsl",
            arch=arch,
            arch_v2=arch_v2,
        )

    def run(
        self,
        compiled: CompiledProgram,
        inputs: Dict[str, np.ndarray],
        outputs: Dict[str, np.ndarray],
        params: Dict[str, Any],
    ) -> BackendRunResult:
        interp = Interpreter(compiled.arch)
        res = interp.run(str(compiled.program), inputs=inputs, outputs=outputs, params=params)
        return BackendRunResult(
            outputs=res.outputs,
            cycles=res.cycles,
            profile={"total_cycles": float(res.cycles), "backend": 0.0},
        )
