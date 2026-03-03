from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from vkbench.core.arch import ArchSpec, builtin_arch_registry


@dataclass(frozen=True)
class ComputeSpec:
    simd_width: int
    issue_width: int
    tensor_core_enabled: bool
    tensor_core_tile_mnk: tuple[int, int, int]
    tensor_core_ops_per_cycle: float


@dataclass(frozen=True)
class MemorySpec:
    dram_bw_bytes_per_cycle: float
    dram_lat_cycles: int
    l2_kb: int
    smem_kb: int
    reg_kb: int
    bank_count: int


@dataclass(frozen=True)
class ExecutionSpec:
    warp_size: int
    max_warps_per_sm: int
    sm_count: int


@dataclass(frozen=True)
class SchedulingSpec:
    scoreboard: bool
    out_of_order_issue: bool


@dataclass(frozen=True)
class ArchSpecV2:
    """Industrial-like virtual architecture definition."""

    name: str
    family: str
    compute: ComputeSpec
    memory: MemorySpec
    execution: ExecutionSpec
    scheduling: SchedulingSpec

    @staticmethod
    def from_dict(raw: Dict[str, Any]) -> "ArchSpecV2":
        return ArchSpecV2(
            name=str(raw["name"]),
            family=str(raw.get("family", "custom")),
            compute=ComputeSpec(**raw["compute"]),
            memory=MemorySpec(**raw["memory"]),
            execution=ExecutionSpec(**raw["execution"]),
            scheduling=SchedulingSpec(**raw["scheduling"]),
        )


def _legacy_to_v2(name: str, arch: ArchSpec) -> ArchSpecV2:
    return ArchSpecV2(
        name=name,
        family="legacy-simd",
        compute=ComputeSpec(
            simd_width=arch.simd_width,
            issue_width=1,
            tensor_core_enabled=False,
            tensor_core_tile_mnk=(8, 8, 8),
            tensor_core_ops_per_cycle=float(arch.simd_width * 2),
        ),
        memory=MemorySpec(
            dram_bw_bytes_per_cycle=float(arch.global_mem_bandwidth_bytes_per_cycle),
            dram_lat_cycles=int(arch.global_mem_latency),
            l2_kb=256,
            smem_kb=max(1, arch.scratchpad_bytes // 1024),
            reg_kb=128,
            bank_count=16,
        ),
        execution=ExecutionSpec(
            warp_size=arch.simd_width,
            max_warps_per_sm=8,
            sm_count=1,
        ),
        scheduling=SchedulingSpec(
            scoreboard=True,
            out_of_order_issue=False,
        ),
    )


def builtin_arch_v2_registry() -> Dict[str, ArchSpecV2]:
    registry: Dict[str, ArchSpecV2] = {}
    for name, legacy in builtin_arch_registry().items():
        registry[name] = _legacy_to_v2(name, legacy)

    registry["gpu_like_sm80"] = ArchSpecV2.from_dict(
        {
            "name": "gpu_like_sm80",
            "family": "gpu",
            "compute": {
                "simd_width": 32,
                "issue_width": 4,
                "tensor_core_enabled": True,
                "tensor_core_tile_mnk": (16, 8, 16),
                "tensor_core_ops_per_cycle": 4096.0,
            },
            "memory": {
                "dram_bw_bytes_per_cycle": 1024.0,
                "dram_lat_cycles": 320,
                "l2_kb": 40960,
                "smem_kb": 164,
                "reg_kb": 256,
                "bank_count": 32,
            },
            "execution": {
                "warp_size": 32,
                "max_warps_per_sm": 64,
                "sm_count": 108,
            },
            "scheduling": {
                "scoreboard": True,
                "out_of_order_issue": True,
            },
        }
    )

    registry["tpu_like_v4"] = ArchSpecV2.from_dict(
        {
            "name": "tpu_like_v4",
            "family": "tpu",
            "compute": {
                "simd_width": 128,
                "issue_width": 2,
                "tensor_core_enabled": True,
                "tensor_core_tile_mnk": (128, 128, 32),
                "tensor_core_ops_per_cycle": 16384.0,
            },
            "memory": {
                "dram_bw_bytes_per_cycle": 2048.0,
                "dram_lat_cycles": 240,
                "l2_kb": 65536,
                "smem_kb": 256,
                "reg_kb": 512,
                "bank_count": 64,
            },
            "execution": {
                "warp_size": 128,
                "max_warps_per_sm": 16,
                "sm_count": 8,
            },
            "scheduling": {
                "scoreboard": True,
                "out_of_order_issue": False,
            },
        }
    )

    registry["npu_like_edge"] = ArchSpecV2.from_dict(
        {
            "name": "npu_like_edge",
            "family": "npu",
            "compute": {
                "simd_width": 64,
                "issue_width": 2,
                "tensor_core_enabled": True,
                "tensor_core_tile_mnk": (16, 16, 16),
                "tensor_core_ops_per_cycle": 2048.0,
            },
            "memory": {
                "dram_bw_bytes_per_cycle": 384.0,
                "dram_lat_cycles": 180,
                "l2_kb": 2048,
                "smem_kb": 128,
                "reg_kb": 192,
                "bank_count": 32,
            },
            "execution": {
                "warp_size": 16,
                "max_warps_per_sm": 24,
                "sm_count": 4,
            },
            "scheduling": {
                "scoreboard": True,
                "out_of_order_issue": False,
            },
        }
    )
    return registry


def get_arch_v2(name: str) -> ArchSpecV2:
    registry = builtin_arch_v2_registry()
    if name not in registry:
        known = ", ".join(sorted(registry))
        raise KeyError(f"Unknown arch_v2 '{name}'. Known: {known}")
    return registry[name]
