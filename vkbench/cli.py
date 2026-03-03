from __future__ import annotations

from pathlib import Path

import typer

from vkbench.analysis.contrarian_arch import list_contrarian_arch_ids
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
