from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np

from vkbench.backends.base import Backend, BackendRunResult, CompiledProgram, ProgramType
from vkbench.core.arch import ArchSpec
from vkbench.core.arch_v2 import ArchSpecV2
from vkbench.ir.types import KernelIR, OpIR, ProgramIR, validate_program_ir
from vkbench.sim.dsl import ForLoop, Instruction, Node, parse_program


def _bytes_of(arr: np.ndarray) -> int:
    return int(arr.size * arr.dtype.itemsize)


def _dsl_to_ir(program_text: str) -> ProgramIR:
    """Translate a very small DSL subset to IR.

    Supported now: elementwise_add loop pattern:
    for i in 0:n:*
      vload ..., x, ...
      vload ..., y_in, ...
      vadd ...
      vstore y, ...
    endfor
    """
    nodes = parse_program(program_text)
    if len(nodes) != 1 or not isinstance(nodes[0], ForLoop):
        raise NotImplementedError("pipeline backend DSL translator supports only single-loop elementwise_add pattern")
    body: List[Node] = nodes[0].body
    if len(body) != 4 or not all(isinstance(n, Instruction) for n in body):
        raise NotImplementedError("pipeline backend DSL translator supports only 4-instruction elementwise_add body")
    i0, i1, i2, i3 = body  # type: ignore[assignment]
    if i0.op != "vload" or i1.op != "vload" or i2.op != "vadd" or i3.op != "vstore":
        raise NotImplementedError("unsupported DSL op sequence for pipeline translation")
    x_name = i0.args[1]
    y_in_name = i1.args[1]
    out_name = i3.args[0]
    ir = ProgramIR(
        kernels=[
            KernelIR(
                name="dsl_translated_elementwise",
                ops=[
                    OpIR(
                        opcode="elementwise_add",
                        inputs=[x_name, y_in_name],
                        outputs=[out_name],
                        attrs={},
                    )
                ],
                attrs={},
            )
        ],
        attrs={"source": "dsl"},
    )
    validate_program_ir(ir)
    return ir


@dataclass
class _CycleBreakdown:
    compute: float = 0.0
    memory: float = 0.0
    control: float = 0.0

    def as_profile(self) -> Dict[str, float]:
        total = self.compute + self.memory + self.control
        return {
            "compute_cycles": float(self.compute),
            "memory_cycles": float(self.memory),
            "control_cycles": float(self.control),
            "total_cycles": float(total),
        }


class PipelineBackend(Backend):
    """Structured event/cycle model backend with small IR support."""

    name = "pipeline"

    def compile(self, program: ProgramType, arch: ArchSpec, arch_v2: ArchSpecV2) -> CompiledProgram:
        if isinstance(program, ProgramIR):
            validate_program_ir(program)
            return CompiledProgram(
                backend=self.name,
                program=program,
                program_format="ir",
                arch=arch,
                arch_v2=arch_v2,
            )
        ir = _dsl_to_ir(program)
        return CompiledProgram(
            backend=self.name,
            program=ir,
            program_format="dsl_translated_ir",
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
        del params
        if not isinstance(compiled.program, ProgramIR):
            raise RuntimeError("pipeline backend expects ProgramIR after compile")
        tensors: Dict[str, np.ndarray] = {k: v.copy() for k, v in inputs.items()}
        tensors.update({k: v.copy() for k, v in outputs.items()})

        bd = _CycleBreakdown(control=10.0)
        arch = compiled.arch_v2
        simd_issue = max(1, arch.compute.simd_width * arch.compute.issue_width)

        for kernel in compiled.program.kernels:
            for op in kernel.ops:
                if op.opcode == "elementwise_add":
                    lhs, rhs = op.inputs
                    dst = op.outputs[0]
                    out = (tensors[lhs] + tensors[rhs]).astype(np.float32)
                    tensors[dst] = out
                    numel = out.size
                    bd.compute += math.ceil(numel / simd_issue)
                    bd.memory += self._memory_cycles(arch, _bytes_of(tensors[lhs]) + _bytes_of(tensors[rhs]) + _bytes_of(out))
                    continue
                if op.opcode == "relu":
                    src = op.inputs[0]
                    dst = op.outputs[0]
                    out = np.maximum(tensors[src], 0.0).astype(np.float32)
                    tensors[dst] = out
                    numel = out.size
                    bd.compute += math.ceil(numel / simd_issue)
                    bd.memory += self._memory_cycles(arch, _bytes_of(tensors[src]) + _bytes_of(out))
                    continue
                if op.opcode == "reduce_sum":
                    src = op.inputs[0]
                    dst = op.outputs[0]
                    src_arr = tensors[src].reshape(-1)
                    out = np.array([np.sum(src_arr, dtype=np.float32)], dtype=np.float32)
                    tensors[dst] = out
                    numel = src_arr.size
                    bd.compute += math.ceil(numel / max(1, arch.compute.simd_width)) + math.ceil(math.log2(max(2, numel)))
                    bd.memory += self._memory_cycles(arch, _bytes_of(src_arr) + _bytes_of(out))
                    continue
                if op.opcode == "matmul_tile":
                    a = tensors[op.inputs[0]]
                    b = tensors[op.inputs[1]]
                    dst = op.outputs[0]
                    out = (a @ b).astype(np.float32)
                    tensors[dst] = out
                    m, k = a.shape
                    _, n = b.shape
                    flops = 2 * m * n * k
                    throughput = simd_issue
                    if arch.compute.tensor_core_enabled:
                        throughput = max(throughput, int(arch.compute.tensor_core_ops_per_cycle))
                    bd.compute += math.ceil(flops / max(1, throughput))
                    bd.memory += self._memory_cycles(arch, _bytes_of(a) + _bytes_of(b) + _bytes_of(out))
                    continue
                raise NotImplementedError(f"pipeline backend unsupported opcode: {op.opcode}")

        for out_name in outputs:
            if out_name not in tensors:
                raise RuntimeError(f"Missing output tensor '{out_name}' after pipeline execution")
            if outputs[out_name].shape != tensors[out_name].shape:
                raise RuntimeError(f"Output shape mismatch for '{out_name}' in pipeline backend")
            outputs[out_name][...] = tensors[out_name]

        profile = bd.as_profile()
        return BackendRunResult(outputs=outputs, cycles=profile["total_cycles"], profile=profile, trace=None)

    def _memory_cycles(self, arch: ArchSpecV2, bytes_count: int) -> float:
        transfer = math.ceil(bytes_count / max(1.0, arch.memory.dram_bw_bytes_per_cycle))
        return float(arch.memory.dram_lat_cycles + transfer)
