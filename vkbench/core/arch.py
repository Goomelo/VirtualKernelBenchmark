from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


@dataclass(frozen=True)
class ArchSpec:
    name: str
    simd_width: int
    scratchpad_bytes: int
    global_mem_latency: int
    global_mem_bandwidth_bytes_per_cycle: int
    scratch_latency: int
    scratch_bandwidth_bytes_per_cycle: int
    alu_cycles: Dict[str, int] = field(default_factory=dict)


def _default_alu_cycles() -> Dict[str, int]:
    return {
        "vadd": 1,
        "vmul": 2,
        "vfma": 2,
        "vrelu": 1,
        "vscale": 2,
        "vadd_scalar": 1,
        "vreduce_sum": 2,
        "sadd": 1,
        "ssub": 1,
        "smul": 2,
        "sdiv": 8,
        "ssqrt": 12,
        "smov": 1,
        "sload": 2,
        "sstore": 2,
    }


def builtin_arch_registry() -> Dict[str, ArchSpec]:
    base_alu = _default_alu_cycles()
    return {
        "simd8_spad4k": ArchSpec(
            name="simd8_spad4k",
            simd_width=8,
            scratchpad_bytes=4 * 1024,
            global_mem_latency=30,
            global_mem_bandwidth_bytes_per_cycle=32,
            scratch_latency=6,
            scratch_bandwidth_bytes_per_cycle=128,
            alu_cycles=base_alu,
        ),
        "simd16_spad4k": ArchSpec(
            name="simd16_spad4k",
            simd_width=16,
            scratchpad_bytes=4 * 1024,
            global_mem_latency=30,
            global_mem_bandwidth_bytes_per_cycle=48,
            scratch_latency=6,
            scratch_bandwidth_bytes_per_cycle=192,
            alu_cycles=base_alu,
        ),
        "simd16_spad16k": ArchSpec(
            name="simd16_spad16k",
            simd_width=16,
            scratchpad_bytes=16 * 1024,
            global_mem_latency=25,
            global_mem_bandwidth_bytes_per_cycle=64,
            scratch_latency=4,
            scratch_bandwidth_bytes_per_cycle=256,
            alu_cycles=base_alu,
        ),
    }


def get_arch(name: str) -> ArchSpec:
    registry = builtin_arch_registry()
    if name not in registry:
        known = ", ".join(sorted(registry))
        raise KeyError(f"Unknown arch '{name}'. Known: {known}")
    return registry[name]
