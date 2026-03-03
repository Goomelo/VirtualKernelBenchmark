from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

from vkbench.analysis.contrarian_arch import arch_hash_v2, get_contrarian_arch
from vkbench.analysis.scoring import score_signature
from vkbench.analysis.signature import extract_signature
from vkbench.backends.base import ProgramType
from vkbench.backends.registry import get_backend
from vkbench.core.arch import ArchSpec, get_arch
from vkbench.core.arch_v2 import get_arch_v2
from vkbench.core.results import EvalRecord, summarize, utc_now_iso, write_jsonl, write_summary_json, write_summary_md
from vkbench.core.task import check_correctness, generate_case, list_tasks, load_task, run_reference
from vkbench.models.base import ModelGeneration
from vkbench.models.registry import get_model_adapter


def _normalize_generation(payload: Any) -> Tuple[ProgramType, str]:
    if isinstance(payload, ModelGeneration):
        return payload.program, payload.program_format
    if isinstance(payload, str):
        return payload, "dsl"
    return payload, "ir"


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


def eval_tasks(
    task_names: List[str],
    arch_name: str,
    model_name: str,
    k: int,
    out_dir: Path,
    fast_p: float,
    seed: int = 0,
    backend_name: str = "interp",
    contrarian_arch_id: str | None = None,
) -> Dict[str, object]:
    arch = _resolve_legacy_arch(arch_name)
    arch_v2 = get_arch_v2(arch_name)
    executed_arch_hash = arch_hash_v2(arch_v2)
    contrarian_arch = get_contrarian_arch(contrarian_arch_id) if contrarian_arch_id else None
    contrarian_arch_hash = arch_hash_v2(contrarian_arch) if contrarian_arch is not None else None
    adapter = get_model_adapter(model_name)
    backend = get_backend(backend_name)
    baseline_backend = get_backend("interp")
    records: List[EvalRecord] = []
    summary_records: List[EvalRecord] = []

    for task_name in task_names:
        task = load_task(task_name)
        inputs, _, params = generate_case(task, seed=seed)
        expected = run_reference(task, inputs, params)

        baseline_outputs = {name: arr.copy() for name, arr in expected.items()}
        baseline_compiled = baseline_backend.compile(task.baseline_kernel, arch=arch, arch_v2=arch_v2)
        baseline_result = baseline_backend.run(
            baseline_compiled,
            inputs={kname: arr.copy() for kname, arr in inputs.items()},
            outputs=baseline_outputs,
            params=params,
        )
        baseline_cycles = baseline_result.cycles

        best_correct: EvalRecord | None = None
        first_failure: EvalRecord | None = None
        for attempt_id in range(k):
            outputs = {name: arr.copy() * 0 for name, arr in expected.items()}
            timestamp = utc_now_iso()
            signature_payload: Dict[str, Any] | None = None
            score_payload: Dict[str, Any] | None = None
            try:
                generated = adapter.generate(task, arch, seed=seed, attempt_id=attempt_id)
                program, _ = _normalize_generation(generated)
                signature_exec = extract_signature(program, arch_v2=arch_v2, backend_name=backend_name)
                signature_payload = signature_exec
                if contrarian_arch is not None and contrarian_arch_id is not None:
                    signature_contrarian = extract_signature(program, arch_v2=contrarian_arch, backend_name=backend_name)
                    signature_payload = {
                        "executed": signature_exec,
                        "contrarian": signature_contrarian,
                    }
                    score_payload = score_signature(
                        signature=signature_contrarian,
                        arch_v2=contrarian_arch,
                        contrarian_id=contrarian_arch_id,
                    )
                compiled = backend.compile(program=program, arch=arch, arch_v2=arch_v2)
                result = backend.run(
                    compiled,
                    inputs={kname: arr.copy() for kname, arr in inputs.items()},
                    outputs=outputs,
                    params=params,
                )
                correct, err = check_correctness(task, result.outputs, expected)
                speedup = (baseline_cycles / result.cycles) if correct and result.cycles > 0 else None
                rec = EvalRecord(
                    task=task.name,
                    arch=arch.name,
                    model=model_name,
                    trial_id=attempt_id,
                    correct=bool(correct),
                    cycles=float(result.cycles) if correct else None,
                    speedup=float(speedup) if speedup is not None else None,
                    error=err,
                    timestamp=timestamp,
                    backend=backend_name,
                    profile=result.profile,
                    arch_hash=executed_arch_hash,
                    contrarian_arch=contrarian_arch_id,
                    contrarian_arch_hash=contrarian_arch_hash,
                    signature=signature_payload,
                    scores=score_payload,
                )
            except Exception as e:
                rec = EvalRecord(
                    task=task.name,
                    arch=arch.name,
                    model=model_name,
                    trial_id=attempt_id,
                    correct=False,
                    cycles=None,
                    speedup=None,
                    error=str(e),
                    timestamp=timestamp,
                    backend=backend_name,
                    profile=None,
                    arch_hash=executed_arch_hash,
                    contrarian_arch=contrarian_arch_id,
                    contrarian_arch_hash=contrarian_arch_hash,
                    signature=signature_payload,
                    scores=score_payload,
                )
            records.append(rec)
            if first_failure is None and not rec.correct:
                first_failure = rec
            if rec.correct and (best_correct is None or (rec.cycles or 1e18) < (best_correct.cycles or 1e18)):
                best_correct = rec
        if best_correct is not None:
            summary_records.append(best_correct)
        elif first_failure is not None:
            summary_records.append(first_failure)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "results.jsonl", records)
    summary = summarize(summary_records, fast_p=fast_p)
    write_summary_json(out_dir / "summary.json", summary)
    write_summary_md(out_dir / "summary.md", summary)
    return {
        "records": records,
        "summary": summary,
    }


def eval_all_tasks(
    arch_name: str,
    model_name: str,
    k: int,
    out_dir: Path,
    fast_p: float,
    seed: int = 0,
    backend_name: str = "interp",
    contrarian_arch_id: str | None = None,
) -> Dict[str, object]:
    return eval_tasks(
        task_names=list_tasks(),
        arch_name=arch_name,
        model_name=model_name,
        k=k,
        out_dir=out_dir,
        fast_p=fast_p,
        seed=seed,
        backend_name=backend_name,
        contrarian_arch_id=contrarian_arch_id,
    )
