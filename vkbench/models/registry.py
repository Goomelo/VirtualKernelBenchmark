from __future__ import annotations

from typing import Dict, List

from vkbench.models.base import BaseModelAdapter
from vkbench.models.dummy import DummyAdapter
from vkbench.models.dummy_ir import DummyIRAdapter
from vkbench.models.openai_stub import OpenAIStubAdapter


def _registry() -> Dict[str, BaseModelAdapter]:
    return {
        "dummy": DummyAdapter(),
        "dummy_ir": DummyIRAdapter(),
        "openai_stub": OpenAIStubAdapter(),
    }


def get_model_adapter(name: str) -> BaseModelAdapter:
    reg = _registry()
    if name not in reg:
        known = ", ".join(sorted(reg))
        raise KeyError(f"Unknown model '{name}'. Known: {known}")
    return reg[name]


def available_model_adapters() -> List[str]:
    return sorted(_registry().keys())
