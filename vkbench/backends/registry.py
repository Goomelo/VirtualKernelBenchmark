from __future__ import annotations

from typing import Dict, List

from vkbench.backends.base import Backend
from vkbench.backends.interp_backend import InterpBackend
from vkbench.backends.pipeline_backend import PipelineBackend


def _backend_registry() -> Dict[str, Backend]:
    return {
        "interp": InterpBackend(),
        "pipeline": PipelineBackend(),
    }


def get_backend(name: str) -> Backend:
    reg = _backend_registry()
    if name not in reg:
        known = ", ".join(sorted(reg))
        raise KeyError(f"Unknown backend '{name}'. Known: {known}")
    return reg[name]


def available_backends() -> List[str]:
    return sorted(_backend_registry().keys())
