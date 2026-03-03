from __future__ import annotations

from pathlib import Path

from vkbench.core.arch import ArchSpec
from vkbench.core.task import TaskSpec
from vkbench.models.base import BaseModelAdapter


class DummyAdapter(BaseModelAdapter):
    name = "dummy"

    def __init__(self, kernel_root: Path | None = None) -> None:
        if kernel_root is None:
            kernel_root = Path(__file__).resolve().parent.parent / "kernels"
        self.kernel_root = kernel_root

    def generate(self, task_spec: TaskSpec, arch_spec: ArchSpec, seed: int, attempt_id: int) -> str:
        del seed, attempt_id
        path = self.kernel_root / task_spec.name / f"{arch_spec.name}.dsl"
        if path.exists():
            return path.read_text(encoding="utf-8")
        return task_spec.baseline_kernel
