import json
from pathlib import Path

from vkbench.analysis.report import generate_report


def test_report_outputs_and_schema(tmp_path: Path):
    results = [
        {
            "task": "elementwise_add",
            "arch": "simd8_spad4k",
            "model": "dummy",
            "backend": "interp",
            "trial_id": 0,
            "correct": True,
            "cycles": 10.0,
            "speedup": 1.2,
            "error": None,
            "timestamp": "2026-01-01T00:00:00+00:00",
            "taxonomy": {"category": "ok", "severity": 0.1},
            "drift": {"mean_pairwise_drift": 0.2},
            "variant": {"enabled": True, "variant_id": "base", "variant_type": "base"},
            "signature": {"op_counts": {"add": 1, "mul": 0, "fma": 0, "reduce": 0, "other": 0}},
        },
        {
            "task": "elementwise_add",
            "arch": "simd8_spad4k",
            "model": "dummy",
            "backend": "interp",
            "trial_id": 1,
            "correct": True,
            "cycles": 11.0,
            "speedup": 1.1,
            "error": None,
            "timestamp": "2026-01-01T00:01:00+00:00",
            "variant": {"enabled": True, "variant_id": "v1", "variant_type": "rename_registers"},
            "signature": {"op_counts": {"add": 1, "mul": 0, "fma": 0, "reduce": 0, "other": 0}},
        },
    ]
    results_path = tmp_path / "results.jsonl"
    results_path.write_text("\n".join(json.dumps(r) for r in results), encoding="utf-8")
    out_dir = tmp_path / "report"
    ret = generate_report(results_path, out_dir)
    assert ret["record_count"] == 2
    assert (out_dir / "report_summary.json").exists()
    assert (out_dir / "report_tables.md").exists()
    assert (out_dir / "report_tables.csv").exists()
    assert (out_dir / "figures_data" / "table1_core_metrics.json").exists()
    summary = json.loads((out_dir / "report_summary.json").read_text(encoding="utf-8"))
    assert "tables" in summary
    assert "table1_core_metrics" in summary["tables"]
