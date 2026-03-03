from __future__ import annotations

from pathlib import Path

import typer

from vkbench.analysis.contrarian_arch import list_contrarian_arch_ids
from vkbench.analysis.harness import default_plan_template, load_plan, run_plan
from vkbench.analysis.report import generate_report, load_jsonl
from vkbench.analysis.robustness import compute_invariance
from vkbench.backends import available_backends
from vkbench.core.arch import builtin_arch_registry
from vkbench.core.arch_v2 import builtin_arch_v2_registry
from vkbench.core.runner import eval_all_tasks, eval_tasks
from vkbench.core.task import list_tasks
from vkbench.models import available_model_adapters


app = typer.Typer(help="vkbench - Virtual Kernel Bench")


@app.command("list-tasks")
def list_tasks_cmd() -> None:
    for name in list_tasks():
        typer.echo(name)


@app.command("list-arch")
def list_arch_cmd() -> None:
    legacy = set(builtin_arch_registry().keys())
    v2 = set(builtin_arch_v2_registry().keys())
    for name in sorted(legacy | v2):
        typer.echo(name)


@app.command("list-sim")
def list_sim_cmd() -> None:
    for name in available_backends():
        typer.echo(name)


@app.command("list-models")
def list_models_cmd() -> None:
    for name in available_model_adapters():
        typer.echo(name)


@app.command("list-contrarian-arch")
def list_contrarian_arch_cmd() -> None:
    for arch_id in list_contrarian_arch_ids():
        typer.echo(arch_id)


@app.command("plan-template")
def plan_template_cmd(
    out: Path = typer.Option(..., "--out", help="Path to write plan template JSON."),
) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    import json

    out.write_text(json.dumps(default_plan_template(), indent=2, sort_keys=True), encoding="utf-8")
    typer.echo(f"plan template written: {out}")


@app.command("run-plan")
def run_plan_cmd(
    plan: Path = typer.Option(..., "--plan", help="Experiment plan JSON path."),
) -> None:
    loaded = load_plan(plan)
    ret = run_plan(loaded)
    typer.echo(
        f"plan={ret['name']} records={ret['record_count']} tasks={ret['task_count']} "
        f"models={ret['model_count']} archs={ret['arch_count']}"
    )
    typer.echo(f"artifacts written: {ret['output_dir']}")


@app.command("report")
def report_cmd(
    in_path: Path = typer.Option(..., "--in", help="Input results.jsonl path."),
    out: Path = typer.Option(..., "--out", help="Output report directory."),
    plan: Path | None = typer.Option(None, "--plan", help="Optional plan.json path."),
) -> None:
    ret = generate_report(results_path=in_path, out_dir=out, plan_path=plan)
    typer.echo(
        f"report generated: records={ret['record_count']} "
        f"tables=[{ret['table1_rows']},{ret['table2_rows']},{ret['table3_rows']},{ret['table4_rows']}]"
    )
    typer.echo(f"report dir: {out}")


@app.command("robustness")
def robustness_cmd(
    in_path: Path = typer.Option(..., "--in", help="Input results.jsonl path."),
    out: Path = typer.Option(..., "--out", help="Output directory."),
) -> None:
    import json

    rows = load_jsonl(in_path)
    metrics = compute_invariance(rows)
    out.mkdir(parents=True, exist_ok=True)
    out_path = out / "robustness_invariance.json"
    out_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    typer.echo(f"robustness groups={metrics['overall']['group_count']}")
    typer.echo(f"invariance written: {out_path}")


@app.command("eval")
def eval_cmd(
    task: str | None = typer.Option(None, help="Task name."),
    all_tasks: bool = typer.Option(False, "--all", help="Evaluate all tasks."),
    arch: str = typer.Option("simd8_spad4k", help="Arch name."),
    model: str = typer.Option("dummy", help="Model adapter name."),
    backend: str = typer.Option("interp", help="Simulator backend."),
    contrarian_arch: str | None = typer.Option(None, "--contrarian-arch", help="Optional analysis-only contrarian arch id."),
    k: int = typer.Option(1, help="Number of attempts per task."),
    out: Path = typer.Option(Path("results"), help="Output directory."),
    fast_p: float = typer.Option(1.1, help="Threshold for fast_p metric."),
    seed: int = typer.Option(0, help="Random seed."),
) -> None:
    if all_tasks:
        ret = eval_all_tasks(
            arch_name=arch,
            model_name=model,
            k=k,
            out_dir=out,
            fast_p=fast_p,
            seed=seed,
            backend_name=backend,
            contrarian_arch_id=contrarian_arch,
        )
    else:
        if task is None:
            raise typer.BadParameter("Either --task or --all is required.")
        ret = eval_tasks(
            task_names=[task],
            arch_name=arch,
            model_name=model,
            k=k,
            out_dir=out,
            fast_p=fast_p,
            seed=seed,
            backend_name=backend,
            contrarian_arch_id=contrarian_arch,
        )
    summary = ret["summary"]
    typer.echo(
        f"backend={backend} pass_rate={summary['pass_rate']:.4f} "
        f"avg_cycles={summary['avg_cycles']} avg_speedup={summary['avg_speedup']}"
    )
    typer.echo(f"results written to: {out}")


if __name__ == "__main__":
    app()
