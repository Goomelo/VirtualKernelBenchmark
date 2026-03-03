from pathlib import Path

from vkbench.core.runner import eval_tasks


def test_runner_single_task(tmp_path: Path):
    out_dir = tmp_path / "results"
    ret = eval_tasks(
        task_names=["relu"],
        arch_name="simd8_spad4k",
        model_name="dummy",
        k=1,
        out_dir=out_dir,
        fast_p=1.1,
        seed=0,
    )
    assert (out_dir / "results.jsonl").exists()
    assert (out_dir / "summary.json").exists()
    assert ret["summary"]["total_trials"] == 1
