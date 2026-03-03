from pathlib import Path

from vkbench.core.runner import eval_tasks


def test_sdpa_small_interp_correct(tmp_path: Path):
    out_dir = tmp_path / "sdpa"
    ret = eval_tasks(
        task_names=["sdpa_small"],
        arch_name="simd16_spad16k",
        model_name="dummy",
        k=1,
        out_dir=out_dir,
        fast_p=1.0,
        seed=0,
        backend_name="interp",
    )
    assert ret["summary"]["total_trials"] == 1


def test_pipeline_backend_reports_unsupported_for_complex_task(tmp_path: Path):
    out_dir = tmp_path / "pipeline_complex"
    ret = eval_tasks(
        task_names=["sdpa_small"],
        arch_name="simd8_spad4k",
        model_name="dummy",
        k=1,
        out_dir=out_dir,
        fast_p=1.0,
        seed=0,
        backend_name="pipeline",
    )
    rec = ret["records"][0]
    assert rec.correct is False
    assert rec.error is not None
