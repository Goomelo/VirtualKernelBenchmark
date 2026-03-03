from __future__ import annotations

import math

from vkbench.core.arch import ArchSpec


class CycleCounter:
    def __init__(self, arch: ArchSpec):
        self.arch = arch
        self.total_cycles: float = 0.0

    def _mem_cost(self, bytes_count: int, latency: int, bandwidth_bytes_per_cycle: int) -> float:
        transfer = math.ceil(bytes_count / max(1, bandwidth_bytes_per_cycle))
        return float(latency + transfer)

    def global_mem(self, elements: int) -> None:
        self.total_cycles += self._mem_cost(
            bytes_count=elements * 4,
            latency=self.arch.global_mem_latency,
            bandwidth_bytes_per_cycle=self.arch.global_mem_bandwidth_bytes_per_cycle,
        )

    def scratch_mem(self, elements: int) -> None:
        self.total_cycles += self._mem_cost(
            bytes_count=elements * 4,
            latency=self.arch.scratch_latency,
            bandwidth_bytes_per_cycle=self.arch.scratch_bandwidth_bytes_per_cycle,
        )

    def alu(self, op: str, elements: int = 1) -> None:
        base = self.arch.alu_cycles.get(op, 1)
        vector_factor = max(1, math.ceil(elements / self.arch.simd_width))
        self.total_cycles += float(base * vector_factor)
