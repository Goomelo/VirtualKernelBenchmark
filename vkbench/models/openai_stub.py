from __future__ import annotations

from vkbench.core.arch import ArchSpec
from vkbench.core.task import TaskSpec
from vkbench.models.base import BaseModelAdapter


class OpenAIStubAdapter(BaseModelAdapter):
    name = "openai_stub"

    def generate(self, task_spec: TaskSpec, arch_spec: ArchSpec, seed: int, attempt_id: int) -> str:
        del task_spec, arch_spec, seed, attempt_id
        raise NotImplementedError(
            "OpenAIStubAdapter is a placeholder. Implement API calls in vkbench/models/openai_stub.py."
        )
