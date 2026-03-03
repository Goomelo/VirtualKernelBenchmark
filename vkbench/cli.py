from __future__ import annotations

from pathlib import Path

import typer

from vkbench.core.arch import builtin_arch_registry
from vkbench.core.runner import eval_all_tasks, eval_tasks
from vkbench.core.task import list_tasks


app = typer.Typer(help="vkbench - Virtual Kernel Bench")


@app.command("list-tasks")
def list_tasks_cmd() -> None:
    for name in list_tasks():
        typer.echo(name)


@app.command("list-arch")
def list_arch_cmd() -> None:
    for name in sorted(builtin_arch_registry().keys()):
        typer.echo(name)


@app.command("eval")
def eval_cmd(
    task: str | None = typer.Option(None, help="Task name."),
    all_tasks: bool = typer.Option(False, "--all", help="Evaluate all tasks."),
    arch: str = typer.Option("simd8_spad4k", help="Arch name."),
    model: str = typer.Option("dummy", help="Model adapter name."),
    k: int = typer.Option(1, help="Number of attempts per task."),
    out: Path = typer.Option(Path("results"), help="Output directory."),
    fast_p: float = typer.Option(1.1, help="Threshold for fast_p metric."),
    seed: int = typer.Option(0, help="Random seed."),
) -> None:
    if all_tasks:
        ret = eval_all_tasks(arch_name=arch, model_name=model, k=k, out_dir=out, fast_p=fast_p, seed=seed)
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
        )
    summary = ret["summary"]
    typer.echo(f"pass_rate={summary['pass_rate']:.4f} avg_cycles={summary['avg_cycles']} avg_speedup={summary['avg_speedup']}")
    typer.echo(f"results written to: {out}")


if __name__ == "__main__":
    app()
