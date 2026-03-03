from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from vkbench.core.arch import get_arch
from vkbench.core.results import EvalRecord, summarize, utc_now_iso, write_jsonl, write_summary_json, write_summary_md
from vkbench.core.task import check_correctness, generate_case, list_tasks, load_task, run_reference
from vkbench.models.base import BaseModelAdapter
from vkbench.models.dummy import DummyAdapter
from vkbench.models.openai_stub import OpenAIStubAdapter
from vkbench.sim.dsl import DSLParseError
from vkbench.sim.interpreter import ExecutionError, Interpreter


def get_model_adapter(name: str) -> BaseModelAdapter:
    if name == "dummy":
        return DummyAdapter()
    if name == "openai_stub":
        return OpenAIStubAdapter()
    raise KeyError(f"Unknown model '{name}'. Known: dummy, openai_stub")


def eval_tasks(
    task_names: List[str],
    arch_name: str,
    model_name: str,
    k: int,
    out_dir: Path,
    fast_p: float,
    seed: int = 0,
) -> Dict[str, object]:
    arch = get_arch(arch_name)
    adapter = get_model_adapter(model_name)
    interpreter = Interpreter(arch)
    records: List[EvalRecord] = []
    summary_records: List[EvalRecord] = []

    for task_name in task_names:
        task = load_task(task_name)
        inputs, _, params = generate_case(task, seed=seed)
        expected = run_reference(task, inputs, params)
        baseline_outputs = {name: arr.copy() for name, arr in expected.items()}
        baseline_result = interpreter.run(task.baseline_kernel, inputs, baseline_outputs, params)
        baseline_cycles = baseline_result.cycles

        best_correct: EvalRecord | None = None
        first_failure: EvalRecord | None = None
        for attempt_id in range(k):
            outputs = {name: arr.copy() * 0 for name, arr in expected.items()}
            timestamp = utc_now_iso()
            try:
                kernel = adapter.generate(task, arch, seed=seed, attempt_id=attempt_id)
                result = interpreter.run(kernel, inputs, outputs, params)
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
                )
            except (DSLParseError, ExecutionError, Exception) as e:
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
) -> Dict[str, object]:
    return eval_tasks(
        task_names=list_tasks(),
        arch_name=arch_name,
        model_name=model_name,
        k=k,
        out_dir=out_dir,
        fast_p=fast_p,
        seed=seed,
    )
