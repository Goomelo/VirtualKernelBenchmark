from __future__ import annotations

from abc import ABC, abstractmethod

from vkbench.core.arch import ArchSpec
from vkbench.core.task import TaskSpec


class BaseModelAdapter(ABC):
    name: str

    @abstractmethod
    def generate(self, task_spec: TaskSpec, arch_spec: ArchSpec, seed: int, attempt_id: int) -> str:
        raise NotImplementedError
