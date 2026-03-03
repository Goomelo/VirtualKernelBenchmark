import json
from pathlib import Path

from vkbench.analysis.harness import load_plan, run_plan


def test_run_plan_smoke(tmp_path: Path):
    out_dir = tmp_path / "out"
    plan_obj = {
        "name": "smoke",
        "tasks": ["elementwise_add", "reduce_sum"],
        "arch": ["simd8_spad4k"],
        "backend": "interp",
        "models": ["dummy"],
        "k": 1,
        "seeds": [0],
        "attempts": 1,
        "output_dir": str(out_dir),
        "robustness": {"enable": False, "dsl_variants": 0, "prompt_variants": 0, "seed": 0},
    }
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan_obj), encoding="utf-8")
    plan = load_plan(plan_path)
    ret = run_plan(plan)
    assert ret["record_count"] >= 1

    results_path = out_dir / "results.jsonl"
    assert results_path.exists()
    line = results_path.read_text(encoding="utf-8").splitlines()[0]
    row = json.loads(line)
    for k in ["task", "arch", "model", "trial_id", "correct", "cycles", "speedup", "error", "timestamp"]:
        assert k in row
