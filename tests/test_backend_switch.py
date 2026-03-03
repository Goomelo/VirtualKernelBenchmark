from pathlib import Path

from vkbench.core.runner import eval_tasks


def test_backend_interp_and_pipeline_switch(tmp_path: Path):
    out_interp = tmp_path / "interp"
    ret_interp = eval_tasks(
        task_names=["elementwise_add"],
        arch_name="simd8_spad4k",
        model_name="dummy",
        k=1,
        out_dir=out_interp,
        fast_p=1.0,
        seed=1,
        backend_name="interp",
    )
    assert ret_interp["summary"]["total_trials"] == 1

    out_pipeline = tmp_path / "pipeline"
    ret_pipeline = eval_tasks(
        task_names=["elementwise_add"],
        arch_name="simd8_spad4k",
        model_name="dummy_ir",
        k=1,
        out_dir=out_pipeline,
        fast_p=1.0,
        seed=1,
        backend_name="pipeline",
    )
    assert ret_pipeline["summary"]["total_trials"] == 1
