from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from vkbench.core.arch import ArchSpec
from vkbench.core.task import TaskSpec
from vkbench.ir.types import ProgramIR


@dataclass(frozen=True)
class ModelGeneration:
    """Model output payload supporting DSL or structured IR."""

    program: str | ProgramIR
    program_format: str = "dsl"


class BaseModelAdapter(ABC):
    name: str

    @abstractmethod
    def generate(self, task_spec: TaskSpec, arch_spec: ArchSpec, seed: int, attempt_id: int) -> str | ProgramIR | ModelGeneration:
        raise NotImplementedError
