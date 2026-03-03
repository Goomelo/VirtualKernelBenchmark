from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np

from vkbench.core.arch import ArchSpec


class MachineError(RuntimeError):
    pass


@dataclass
class MachineState:
    arch: ArchSpec
    memories: Dict[str, np.ndarray]
    outputs: Dict[str, np.ndarray]
    scalar_regs: Dict[str, float] = field(default_factory=dict)
    vector_regs: Dict[str, np.ndarray] = field(default_factory=dict)
    scratchpads: Dict[str, np.ndarray] = field(default_factory=dict)

    def alloc_spad(self, name: str, size_elems: int) -> None:
        total_bytes = size_elems * 4
        if total_bytes > self.arch.scratchpad_bytes:
            raise MachineError(
                f"Scratchpad '{name}' request {total_bytes} bytes exceeds {self.arch.scratchpad_bytes}"
            )
        self.scratchpads[name] = np.zeros((size_elems,), dtype=np.float32)

    def get_mem(self, name: str) -> np.ndarray:
        if name in self.outputs:
            return self.outputs[name]
        if name in self.memories:
            return self.memories[name]
        raise MachineError(f"Unknown memory buffer '{name}'")

    def read_global(self, name: str, offset: int, n: int) -> np.ndarray:
        arr = self.get_mem(name).reshape(-1)
        if offset < 0 or offset + n > arr.size:
            raise MachineError(f"Out-of-bounds read from '{name}' at [{offset}:{offset+n}] size={arr.size}")
        return arr[offset : offset + n].copy()

    def write_global(self, name: str, offset: int, values: np.ndarray) -> None:
        arr = self.get_mem(name).reshape(-1)
        n = values.size
        if offset < 0 or offset + n > arr.size:
            raise MachineError(f"Out-of-bounds write to '{name}' at [{offset}:{offset+n}] size={arr.size}")
        arr[offset : offset + n] = values.astype(np.float32)

    def read_spad(self, name: str, offset: int, n: int) -> np.ndarray:
        if name not in self.scratchpads:
            raise MachineError(f"Unknown scratchpad '{name}'")
        arr = self.scratchpads[name]
        if offset < 0 or offset + n > arr.size:
            raise MachineError(f"Out-of-bounds spad read '{name}' at [{offset}:{offset+n}] size={arr.size}")
        return arr[offset : offset + n].copy()

    def write_spad(self, name: str, offset: int, values: np.ndarray) -> None:
        if name not in self.scratchpads:
            raise MachineError(f"Unknown scratchpad '{name}'")
        arr = self.scratchpads[name]
        n = values.size
        if offset < 0 or offset + n > arr.size:
            raise MachineError(f"Out-of-bounds spad write '{name}' at [{offset}:{offset+n}] size={arr.size}")
        arr[offset : offset + n] = values.astype(np.float32)
