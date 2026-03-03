from __future__ import annotations

from vkbench.core.arch import ArchSpec
from vkbench.core.task import TaskSpec
from vkbench.ir.types import KernelIR, OpIR, ProgramIR
from vkbench.models.base import BaseModelAdapter, ModelGeneration


class DummyIRAdapter(BaseModelAdapter):
    """Example adapter that emits tiny IR kernels for selected tasks."""

    name = "dummy_ir"

    def generate(
        self,
        task_spec: TaskSpec,
        arch_spec: ArchSpec,
        seed: int,
        attempt_id: int,
    ) -> ModelGeneration:
        del arch_spec, seed, attempt_id
        if task_spec.name == "elementwise_add":
            program = ProgramIR(
                kernels=[
                    KernelIR(
                        name="elementwise_add_kernel",
                        ops=[
                            OpIR(
                                opcode="elementwise_add",
                                inputs=["x", "y_in"],
                                outputs=["y"],
                                attrs={},
                            )
                        ],
                        attrs={},
                    )
                ],
                attrs={"task": task_spec.name},
            )
            return ModelGeneration(program=program, program_format="ir")
        if task_spec.name == "relu":
            program = ProgramIR(
                kernels=[
                    KernelIR(
                        name="relu_kernel",
                        ops=[OpIR(opcode="relu", inputs=["x"], outputs=["y"], attrs={})],
                    )
                ]
            )
            return ModelGeneration(program=program, program_format="ir")
        raise NotImplementedError(f"dummy_ir adapter does not support task '{task_spec.name}' yet")
