from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from vkbench import __version__
from vkbench.analysis.contrarian_arch import arch_hash_v2
from vkbench.analysis.robustness import generate_dsl_variants, generate_prompt_variants
from vkbench.backends.registry import get_backend
from vkbench.core.arch import ArchSpec, get_arch
from vkbench.core.arch_v2 import get_arch_v2
from vkbench.core.runner import eval_tasks
from vkbench.core.task import check_correctness, generate_case, load_task, run_reference


@dataclass(frozen=True)
class RobustnessConfig:
    enable: bool = False
    dsl_variants: int = 0
    prompt_variants: int = 0
    seed: int = 0


@dataclass(frozen=True)
class ExperimentPlan:
    name: str
    tasks: List[str]
    arch: List[str]
    backend: str = "interp"
    models: List[str] = field(default_factory=lambda: ["dummy"])
    k: int = 1
    seeds: List[int] = field(default_factory=lambda: [0])
    attempts: int = 1
    contrarian_arch: List[str] = field(default_factory=list)
    robustness: RobustnessConfig = field(default_factory=RobustnessConfig)
    output_dir: str = "artifacts/plan_run"


def default_plan_template() -> Dict[str, Any]:
    return {
        "name": "quick_plan",
        "tasks": ["elementwise_add", "reduce_sum"],
        "arch": ["simd8_spad4k"],
        "backend": "interp",
        "models": ["dummy"],
        "k": 1,
        "seeds": [0],
        "attempts": 1,
        "contrarian_arch": [],
        "robustness": {"enable": False, "dsl_variants": 2, "prompt_variants": 2, "seed": 7},
        "output_dir": "artifacts/quick_plan",
    }


def load_plan(path: str | Path) -> ExperimentPlan:
    """Load and validate JSON experiment plan with deterministic defaults."""
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    robustness_raw = raw.get("robustness", {})
    robustness = RobustnessConfig(
        enable=bool(robustness_raw.get("enable", False)),
        dsl_variants=int(robustness_raw.get("dsl_variants", 0)),
        prompt_variants=int(robustness_raw.get("prompt_variants", 0)),
        seed=int(robustness_raw.get("seed", 0)),
    )
    plan = ExperimentPlan(
        name=str(raw["name"]),
        tasks=[str(x) for x in raw["tasks"]],
        arch=[str(x) for x in raw["arch"]],
        backend=str(raw.get("backend", "interp")),
        models=[str(x) for x in raw.get("models", ["dummy"])],
        k=max(1, int(raw.get("k", 1))),
        seeds=[int(x) for x in raw.get("seeds", [0])],
        attempts=max(1, int(raw.get("attempts", 1))),
        contrarian_arch=[str(x) for x in raw.get("contrarian_arch", [])],
        robustness=robustness,
        output_dir=str(raw.get("output_dir", "artifacts/plan_run")),
    )
    if not plan.tasks:
        raise ValueError("plan.tasks must not be empty")
    if not plan.arch:
        raise ValueError("plan.arch must not be empty")
    if not plan.models:
        raise ValueError("plan.models must not be empty")
    return plan


def _resolve_legacy_arch(arch_name: str) -> ArchSpec:
    try:
        return get_arch(arch_name)
    except KeyError:
        arch_v2 = get_arch_v2(arch_name)
        return ArchSpec(
            name=arch_v2.name,
            simd_width=max(1, arch_v2.compute.simd_width),
            scratchpad_bytes=max(1024, arch_v2.memory.smem_kb * 1024),
            global_mem_latency=max(1, int(arch_v2.memory.dram_lat_cycles)),
            global_mem_bandwidth_bytes_per_cycle=max(1, int(arch_v2.memory.dram_bw_bytes_per_cycle)),
            scratch_latency=max(1, int(arch_v2.memory.dram_lat_cycles // 8)),
            scratch_bandwidth_bytes_per_cycle=max(1, int(arch_v2.memory.dram_bw_bytes_per_cycle * 2)),
            alu_cycles={},
        )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _evaluate_variant_records(
    *,
    task_name: str,
    arch_name: str,
    model_name: str,
    backend_name: str,
    seed: int,
    variant_limit: int,
    robustness_seed: int,
    contrarian_arch_id: str | None,
    plan_name: str,
) -> List[Dict[str, Any]]:
    task = load_task(task_name)
    arch = _resolve_legacy_arch(arch_name)
    arch_v2 = get_arch_v2(arch_name)
    backend = get_backend(backend_name)
    interp = get_backend("interp")
    inputs, _, params = generate_case(task, seed=seed)
    expected = run_reference(task, inputs, params)
    baseline_outputs = {k: np.zeros_like(v) for k, v in expected.items()}
    baseline_compiled = interp.compile(task.baseline_kernel, arch=arch, arch_v2=arch_v2)
    baseline_run = interp.run(
        baseline_compiled,
        inputs={k: v.copy() for k, v in inputs.items()},
        outputs=baseline_outputs,
        params=params,
    )
    baseline_cycles = baseline_run.cycles

    variants = [{"variant_id": "base", "type": "base", "dsl_text": task.baseline_kernel, "meta": {}}]
    variants.extend(
        generate_dsl_variants(
            task.baseline_kernel,
            seed=robustness_seed + seed,
            max_variants=max(0, variant_limit),
        )
    )

    rows: List[Dict[str, Any]] = []
    for i, var in enumerate(variants):
        outputs = {k: np.zeros_like(v) for k, v in expected.items()}
        rec: Dict[str, Any] = {
            "task": task_name,
            "arch": arch_name,
            "model": model_name,
            "trial_id": i,
            "correct": False,
            "cycles": None,
            "speedup": None,
            "error": None,
            "timestamp": _utc_now_iso(),
            "backend": backend_name,
            "variant": {
                "enabled": True,
                "variant_id": str(var["variant_id"]),
                "variant_type": str(var["type"]),
            },
            "plan": {"name": plan_name, "seed": seed},
        }
        try:
            compiled = backend.compile(str(var["dsl_text"]), arch=arch, arch_v2=arch_v2)
            run = backend.run(
                compiled,
                inputs={k: v.copy() for k, v in inputs.items()},
                outputs=outputs,
                params=params,
            )
            ok, err = check_correctness(task, run.outputs, expected)
            rec["correct"] = bool(ok)
            rec["error"] = err
            if ok:
                rec["cycles"] = float(run.cycles)
                rec["speedup"] = float(baseline_cycles / run.cycles) if run.cycles > 0 else None
        except Exception as e:
            rec["error"] = str(e)
        if contrarian_arch_id is not None:
            rec["contrarian_arch"] = contrarian_arch_id
        rows.append(rec)
    return rows


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def run_plan(plan: ExperimentPlan) -> Dict[str, Any]:
    """Run a cartesian experiment plan and emit deterministic artifacts."""
    out_dir = Path(plan.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = sorted(plan.tasks)
    archs = sorted(plan.arch)
    models = sorted(plan.models)
    seeds = sorted(plan.seeds)
    contrarians = sorted(plan.contrarian_arch) if plan.contrarian_arch else [None]

    all_rows: List[Dict[str, Any]] = []
    prompt_variants_rows: List[Dict[str, Any]] = []
    tmp_dir = out_dir / "_tmp_runs"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for task_name, arch_name, model_name, seed, contrarian in product(tasks, archs, models, seeds, contrarians):
        tmp_out = tmp_dir / f"{task_name}__{arch_name}__{model_name}__s{seed}__c{contrarian or 'none'}"
        ret = eval_tasks(
            task_names=[task_name],
            arch_name=arch_name,
            model_name=model_name,
            k=plan.k,
            out_dir=tmp_out,
            fast_p=1.1,
            seed=seed,
            backend_name=plan.backend,
            contrarian_arch_id=contrarian,
        )
        for rec in ret["records"]:
            row = rec.to_json()
            row["plan"] = {"name": plan.name, "seed": seed}
            all_rows.append(row)

        if plan.robustness.enable and plan.robustness.dsl_variants > 0:
            all_rows.extend(
                _evaluate_variant_records(
                    task_name=task_name,
                    arch_name=arch_name,
                    model_name=model_name,
                    backend_name=plan.backend,
                    seed=seed,
                    variant_limit=plan.robustness.dsl_variants,
                    robustness_seed=plan.robustness.seed,
                    contrarian_arch_id=contrarian,
                    plan_name=plan.name,
                )
            )

        if plan.robustness.enable and plan.robustness.prompt_variants > 0:
            base_prompt = f"Task: {task_name}\nArch: {arch_name}\n- correctness\n- cycles\n- stable output"
            pvars = generate_prompt_variants(
                task_name=task_name,
                arch_id=arch_name,
                base_prompt=base_prompt,
                seed=plan.robustness.seed + seed,
                max_variants=plan.robustness.prompt_variants,
            )
            for pv in pvars:
                prompt_variants_rows.append(
                    {
                        "task": task_name,
                        "arch": arch_name,
                        "model": model_name,
                        "seed": seed,
                        "plan": plan.name,
                        **pv,
                    }
                )

    all_rows = sorted(
        all_rows,
        key=lambda r: (
            str(r.get("task", "")),
            str(r.get("model", "")),
            str(r.get("arch", "")),
            str(r.get("backend", "")),
            int(r.get("trial_id", 0)),
            str((r.get("variant") or {}).get("variant_id", "")),
        ),
    )
    _write_jsonl(out_dir / "results.jsonl", all_rows)
    _write_json(out_dir / "plan.json", asdict(plan))

    arch_hashes = {arch_id: arch_hash_v2(get_arch_v2(arch_id)) for arch_id in archs}
    manifest = {
        "name": plan.name,
        "generated_at": _utc_now_iso(),
        "vkbench_version": __version__,
        "record_count": len(all_rows),
        "arch_hashes": dict(sorted(arch_hashes.items())),
    }
    _write_json(out_dir / "manifest.json", manifest)
    if prompt_variants_rows:
        prompt_variants_rows = sorted(
            prompt_variants_rows,
            key=lambda x: (x["task"], x["arch"], x["model"], int(x["seed"]), x["variant_id"]),
        )
        _write_json(out_dir / "prompt_variants.json", prompt_variants_rows)

    return {
        "name": plan.name,
        "output_dir": str(out_dir),
        "record_count": len(all_rows),
        "task_count": len(tasks),
        "model_count": len(models),
        "arch_count": len(archs),
    }
