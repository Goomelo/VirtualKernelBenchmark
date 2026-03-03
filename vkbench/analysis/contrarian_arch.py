from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from typing import Dict, List

from vkbench.core.arch_v2 import ArchSpecV2, builtin_arch_v2_registry


def arch_hash_v2(spec: ArchSpecV2) -> str:
    """Compute deterministic hash from canonical JSON of an ArchSpecV2 object."""
    canonical = json.dumps(asdict(spec), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _preset(
    *,
    arch_id: str,
    simd_width: int,
    issue_width: int,
    tensor_core_enabled: bool,
    tensor_core_ops_per_cycle: float,
    dram_bw: float,
    dram_lat: int,
    smem_kb: int,
    reg_kb: int,
    bank_count: int,
    warp_size: int,
    max_warps_per_sm: int,
    sm_count: int,
    out_of_order_issue: bool,
) -> ArchSpecV2:
    return ArchSpecV2.from_dict(
        {
            "name": arch_id,
            "family": "contrarian",
            "compute": {
                "simd_width": simd_width,
                "issue_width": issue_width,
                "tensor_core_enabled": tensor_core_enabled,
                "tensor_core_tile_mnk": (16, 16, 16),
                "tensor_core_ops_per_cycle": tensor_core_ops_per_cycle,
            },
            "memory": {
                "dram_bw_bytes_per_cycle": dram_bw,
                "dram_lat_cycles": dram_lat,
                "l2_kb": 1024,
                "smem_kb": smem_kb,
                "reg_kb": reg_kb,
                "bank_count": bank_count,
            },
            "execution": {
                "warp_size": warp_size,
                "max_warps_per_sm": max_warps_per_sm,
                "sm_count": sm_count,
            },
            "scheduling": {
                "scoreboard": True,
                "out_of_order_issue": out_of_order_issue,
            },
        }
    )


def _build_registry() -> Dict[str, ArchSpecV2]:
    reg: Dict[str, ArchSpecV2] = {
        "tiny_spad_1k": _preset(
            arch_id="tiny_spad_1k",
            simd_width=16,
            issue_width=1,
            tensor_core_enabled=False,
            tensor_core_ops_per_cycle=32.0,
            dram_bw=256.0,
            dram_lat=120,
            smem_kb=1,
            reg_kb=128,
            bank_count=16,
            warp_size=16,
            max_warps_per_sm=8,
            sm_count=1,
            out_of_order_issue=False,
        ),
        "tiny_spad_2k": _preset(
            arch_id="tiny_spad_2k",
            simd_width=16,
            issue_width=1,
            tensor_core_enabled=False,
            tensor_core_ops_per_cycle=32.0,
            dram_bw=256.0,
            dram_lat=120,
            smem_kb=2,
            reg_kb=128,
            bank_count=16,
            warp_size=16,
            max_warps_per_sm=8,
            sm_count=1,
            out_of_order_issue=False,
        ),
        "reg_rich_extreme": _preset(
            arch_id="reg_rich_extreme",
            simd_width=16,
            issue_width=2,
            tensor_core_enabled=True,
            tensor_core_ops_per_cycle=512.0,
            dram_bw=192.0,
            dram_lat=150,
            smem_kb=8,
            reg_kb=2048,
            bank_count=16,
            warp_size=16,
            max_warps_per_sm=4,
            sm_count=2,
            out_of_order_issue=False,
        ),
        "bw_flip": _preset(
            arch_id="bw_flip",
            simd_width=16,
            issue_width=1,
            tensor_core_enabled=False,
            tensor_core_ops_per_cycle=32.0,
            dram_bw=2048.0,
            dram_lat=80,
            smem_kb=64,
            reg_kb=128,
            bank_count=32,
            warp_size=16,
            max_warps_per_sm=8,
            sm_count=2,
            out_of_order_issue=True,
        ),
        "low_global_lat_high_barrier": _preset(
            arch_id="low_global_lat_high_barrier",
            simd_width=16,
            issue_width=1,
            tensor_core_enabled=False,
            tensor_core_ops_per_cycle=32.0,
            dram_bw=512.0,
            dram_lat=20,
            smem_kb=16,
            reg_kb=192,
            bank_count=16,
            warp_size=16,
            max_warps_per_sm=8,
            sm_count=1,
            out_of_order_issue=False,
        ),
        "bank_hell": _preset(
            arch_id="bank_hell",
            simd_width=16,
            issue_width=1,
            tensor_core_enabled=False,
            tensor_core_ops_per_cycle=32.0,
            dram_bw=256.0,
            dram_lat=120,
            smem_kb=32,
            reg_kb=128,
            bank_count=2,
            warp_size=16,
            max_warps_per_sm=8,
            sm_count=1,
            out_of_order_issue=False,
        ),
        "simd32_scalar_weak": _preset(
            arch_id="simd32_scalar_weak",
            simd_width=32,
            issue_width=1,
            tensor_core_enabled=False,
            tensor_core_ops_per_cycle=64.0,
            dram_bw=384.0,
            dram_lat=120,
            smem_kb=16,
            reg_kb=128,
            bank_count=32,
            warp_size=32,
            max_warps_per_sm=4,
            sm_count=1,
            out_of_order_issue=False,
        ),
        "divergence_hell": _preset(
            arch_id="divergence_hell",
            simd_width=32,
            issue_width=1,
            tensor_core_enabled=False,
            tensor_core_ops_per_cycle=64.0,
            dram_bw=256.0,
            dram_lat=140,
            smem_kb=16,
            reg_kb=96,
            bank_count=16,
            warp_size=64,
            max_warps_per_sm=2,
            sm_count=1,
            out_of_order_issue=False,
        ),
        "atomic_free": _preset(
            arch_id="atomic_free",
            simd_width=16,
            issue_width=2,
            tensor_core_enabled=False,
            tensor_core_ops_per_cycle=64.0,
            dram_bw=512.0,
            dram_lat=100,
            smem_kb=16,
            reg_kb=128,
            bank_count=16,
            warp_size=16,
            max_warps_per_sm=8,
            sm_count=1,
            out_of_order_issue=True,
        ),
        "atomic_forbidden": _preset(
            arch_id="atomic_forbidden",
            simd_width=16,
            issue_width=1,
            tensor_core_enabled=False,
            tensor_core_ops_per_cycle=32.0,
            dram_bw=512.0,
            dram_lat=100,
            smem_kb=16,
            reg_kb=128,
            bank_count=16,
            warp_size=16,
            max_warps_per_sm=8,
            sm_count=1,
            out_of_order_issue=False,
        ),
        "low_occupancy_high_ilp": _preset(
            arch_id="low_occupancy_high_ilp",
            simd_width=16,
            issue_width=4,
            tensor_core_enabled=True,
            tensor_core_ops_per_cycle=1024.0,
            dram_bw=384.0,
            dram_lat=120,
            smem_kb=16,
            reg_kb=512,
            bank_count=16,
            warp_size=16,
            max_warps_per_sm=1,
            sm_count=1,
            out_of_order_issue=True,
        ),
        "no_spad": _preset(
            arch_id="no_spad",
            simd_width=16,
            issue_width=1,
            tensor_core_enabled=False,
            tensor_core_ops_per_cycle=32.0,
            dram_bw=512.0,
            dram_lat=100,
            smem_kb=0,
            reg_kb=128,
            bank_count=16,
            warp_size=16,
            max_warps_per_sm=8,
            sm_count=1,
            out_of_order_issue=False,
        ),
    }
    return reg


def list_contrarian_arch_ids() -> List[str]:
    """List all built-in contrarian architecture ids."""
    return sorted(_build_registry().keys())


def get_contrarian_arch(arch_id: str) -> ArchSpecV2:
    """Get a contrarian architecture preset by id."""
    reg = _build_registry()
    if arch_id in reg:
        return reg[arch_id]

    # Allow existing arch_v2 ids as analysis targets for convenience.
    base = builtin_arch_v2_registry()
    if arch_id in base:
        return base[arch_id]

    known = ", ".join(sorted(set(reg) | set(base)))
    raise KeyError(f"Unknown contrarian arch '{arch_id}'. Known: {known}")
