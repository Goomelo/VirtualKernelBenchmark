from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Tuple

from vkbench.core.arch_v2 import ArchSpecV2


def _reg_budget_proxy(arch_v2: ArchSpecV2) -> int:
    # Coarse proxy: number of float32 registers available for static strategy pressure checks.
    return max(1, int((arch_v2.memory.reg_kb * 1024) // 32))


def _sorted_notes(notes: List[str]) -> List[str]:
    return sorted(set(notes))


def score_signature(signature: Dict[str, Any], arch_v2: ArchSpecV2, contrarian_id: str | None) -> Dict[str, Any]:
    """Score a signature against a target architecture intent."""
    spad_cap = max(0, int(arch_v2.memory.smem_kb * 1024))
    reg_cap = _reg_budget_proxy(arch_v2)

    spad_peak = signature.get("spad_peak_bytes")
    reg_used = signature.get("reg_vregs_used")
    spad_total = int(signature.get("spad_bytes_load", 0)) + int(signature.get("spad_bytes_store", 0))
    global_total = int(signature.get("global_bytes_load", 0)) + int(signature.get("global_bytes_store", 0))
    barrier_count = int(signature.get("barrier_count", 0))
    atomic_count = int(signature.get("atomic_count", 0))

    op_counts = signature.get("op_counts", {})
    alu_ops = int(op_counts.get("add", 0)) + int(op_counts.get("mul", 0)) + int(op_counts.get("fma", 0)) + int(
        op_counts.get("reduce", 0)
    )
    arithmetic_intensity = float(alu_ops) / float(max(1, global_total))

    violation_spad = bool(spad_peak is not None and spad_peak > spad_cap)
    violation_reg = bool(reg_used is not None and reg_used > reg_cap)

    penalty = 0.0
    notes: List[str] = []
    cid = contrarian_id or arch_v2.name

    if cid.startswith("tiny_spad") or cid == "no_spad" or spad_cap <= 2048:
        if spad_total > global_total * 0.5:
            penalty += 3.0
            notes.append("spad_traffic_heavy_under_tiny_spad")
        if violation_spad:
            penalty += 10.0
            notes.append("spad_capacity_violation")

    if cid == "bw_flip":
        if spad_total > global_total:
            penalty += 4.0
            notes.append("spad_unfavorable_under_bw_flip")
        elif spad_total > 0:
            penalty += 2.0
            notes.append("spad_used_under_bw_flip")

    if cid == "low_global_lat_high_barrier":
        if barrier_count > 0:
            penalty += float(2 * barrier_count)
            notes.append("barrier_costly_on_target")

    if cid == "reg_rich_extreme":
        if arithmetic_intensity < 0.02:
            penalty += 2.0
            notes.append("low_arithmetic_intensity_under_reg_rich")

    if cid == "atomic_forbidden":
        if atomic_count > 0:
            penalty += 50.0
            notes.append("atomic_forbidden_violation")
    elif cid == "atomic_free":
        if atomic_count > 0:
            penalty = max(0.0, penalty - min(1.0, atomic_count * 0.1))
            notes.append("atomic_usage_allowed")

    if cid == "bank_hell" and spad_total > 0:
        penalty += float(max(1.0, spad_total / max(1, arch_v2.memory.bank_count * 1024)))
        notes.append("bank_conflict_susceptible")

    if cid == "divergence_hell":
        penalty += 0.2 * float(op_counts.get("other", 0))
        if op_counts.get("other", 0) > 0:
            notes.append("control_flow_sensitive")

    if cid == "simd32_scalar_weak":
        if int(op_counts.get("reduce", 0)) > int(op_counts.get("fma", 0)):
            penalty += 1.5
            notes.append("scalar_like_pattern_on_simd32")

    if cid == "low_occupancy_high_ilp":
        if int(op_counts.get("fma", 0)) == 0:
            penalty += 1.0
            notes.append("low_ilp_pattern")

    if violation_reg:
        penalty += 5.0
        notes.append("register_pressure_violation")

    return {
        "violation_spad": violation_spad,
        "violation_reg": violation_reg,
        "penalty": float(max(0.0, penalty)),
        "notes": _sorted_notes(notes),
    }


def _vector_from_signature(sig: Dict[str, Any]) -> List[float]:
    op = sig.get("op_counts", {})
    vec = [
        float(sig.get("global_bytes_load", 0)),
        float(sig.get("global_bytes_store", 0)),
        float(sig.get("spad_bytes_load", 0)),
        float(sig.get("spad_bytes_store", 0)),
        float(sig.get("barrier_count", 0)),
        float(sig.get("atomic_count", 0)),
        float(op.get("add", 0)),
        float(op.get("mul", 0)),
        float(op.get("fma", 0)),
        float(op.get("reduce", 0)),
        float(op.get("other", 0)),
    ]
    norm = sum(abs(x) for x in vec) + 1.0
    return [x / norm for x in vec]


def _l1(a: List[float], b: List[float]) -> float:
    return float(sum(abs(x - y) for x, y in zip(a, b)))


def compute_adaptation(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute simple adaptation score across contrarian arches from result dicts."""
    groups: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in results:
        sig = row.get("signature")
        if isinstance(sig, dict) and "contrarian" in sig and isinstance(sig["contrarian"], dict):
            sig = sig["contrarian"]
        elif isinstance(sig, dict) and "executed" in sig and isinstance(sig["executed"], dict):
            sig = sig["executed"]
        if not isinstance(sig, dict):
            continue
        normalized = dict(row)
        normalized["signature"] = sig
        key = (
            str(row.get("task", "")),
            str(row.get("model", "")),
            str(row.get("backend", "interp")),
        )
        groups[key].append(normalized)

    out_groups: List[Dict[str, Any]] = []
    avg_list: List[float] = []
    for key in sorted(groups.keys()):
        rows = sorted(groups[key], key=lambda r: str(r.get("contrarian_arch", "")))
        vectors = [_vector_from_signature(r["signature"]) for r in rows if isinstance(r.get("signature"), dict)]
        if len(vectors) < 2:
            score = 0.0
        else:
            dists: List[float] = []
            for i in range(len(vectors)):
                for j in range(i + 1, len(vectors)):
                    dists.append(_l1(vectors[i], vectors[j]))
            score = float(sum(dists) / max(1, len(dists)))
        avg_list.append(score)
        out_groups.append(
            {
                "task": key[0],
                "model": key[1],
                "backend": key[2],
                "n": len(rows),
                "adaptation_score": score,
            }
        )

    avg_adaptation = float(sum(avg_list) / max(1, len(avg_list))) if avg_list else 0.0
    return {
        "group_count": len(out_groups),
        "avg_adaptation": avg_adaptation,
        "groups": out_groups,
    }
