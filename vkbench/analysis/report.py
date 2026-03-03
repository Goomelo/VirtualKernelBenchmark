from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Tuple

from vkbench.analysis.robustness import compute_invariance


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    p = Path(path)
    if not p.exists():
        return rows
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        rows.append(json.loads(s))
    return rows


def _safe_mean(values: Iterable[float]) -> float | None:
    vals = [float(v) for v in values]
    return float(mean(vals)) if vals else None


def _group(rows: List[Dict[str, Any]], keys: Tuple[str, ...]) -> Dict[Tuple[str, ...], List[Dict[str, Any]]]:
    out: Dict[Tuple[str, ...], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        k = tuple(str(row.get(x, "")) for x in keys)
        out[k].append(row)
    return out


def _table1(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    keys = ("task", "model", "arch", "backend")
    grouped = _group(rows, keys)
    out: List[Dict[str, Any]] = []
    for k in sorted(grouped.keys()):
        items = grouped[k]
        n = len(items)
        correct_items = [r for r in items if bool(r.get("correct")) and r.get("cycles") is not None]
        pass_rate = (len(correct_items) / n) if n > 0 else 0.0
        mean_cycles = _safe_mean(float(r["cycles"]) for r in correct_items if r.get("cycles") is not None)
        mean_speedup = _safe_mean(float(r["speedup"]) for r in correct_items if r.get("speedup") is not None)
        fast_rate = (
            sum(1 for r in correct_items if r.get("speedup") is not None and float(r["speedup"]) >= 1.1) / len(correct_items)
            if correct_items
            else None
        )
        out.append(
            {
                "task": k[0],
                "model": k[1],
                "arch": k[2],
                "backend": k[3],
                "n": n,
                "pass_rate": pass_rate,
                "mean_cycles": mean_cycles,
                "mean_speedup": mean_speedup,
                "fast_p_rate": fast_rate,
            }
        )
    return out


def _table2(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped = _group(rows, ("task", "model"))
    out: List[Dict[str, Any]] = []
    for k in sorted(grouped.keys()):
        items = grouped[k]
        dist: Dict[str, int] = defaultdict(int)
        severities: List[float] = []
        for r in items:
            tax = r.get("taxonomy")
            if isinstance(tax, dict):
                cat = tax.get("category")
                if isinstance(cat, str):
                    dist[cat] += 1
                cats = tax.get("categories")
                if isinstance(cats, list):
                    for c in cats:
                        dist[str(c)] += 1
                sev = tax.get("severity")
                if isinstance(sev, (int, float)):
                    severities.append(float(sev))
        out.append(
            {
                "task": k[0],
                "model": k[1],
                "taxonomy_counts": dict(sorted(dist.items())),
                "mean_severity": _safe_mean(severities),
            }
        )
    return out


def _table3(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped = _group(rows, ("task", "model"))
    out: List[Dict[str, Any]] = []
    for k in sorted(grouped.keys()):
        pairwise: List[float] = []
        signature_drift: List[float] = []
        for r in grouped[k]:
            drift = r.get("drift")
            if not isinstance(drift, dict):
                continue
            if isinstance(drift.get("pairwise"), (int, float)):
                pairwise.append(float(drift["pairwise"]))
            if isinstance(drift.get("mean_pairwise_drift"), (int, float)):
                pairwise.append(float(drift["mean_pairwise_drift"]))
            if isinstance(drift.get("signature"), (int, float)):
                signature_drift.append(float(drift["signature"]))
        out.append(
            {
                "task": k[0],
                "model": k[1],
                "n_with_drift": len(pairwise) + len(signature_drift),
                "mean_pairwise_drift": _safe_mean(pairwise),
                "mean_signature_drift": _safe_mean(signature_drift),
            }
        )
    return out


def _table4(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    inv = compute_invariance(rows, group_keys=("task", "model"))
    out: List[Dict[str, Any]] = []
    for g in inv["groups"]:
        out.append(
            {
                "task": g["task"],
                "model": g["model"],
                "n_records": g["n_records"],
                "correctness_invariance_rate": g["correctness_invariance_rate"],
                "speedup_delta_mean": (g.get("speedup_invariance_stats") or {}).get("mean_delta"),
                "signature_drift_mean_l1": (g.get("signature_drift_stats") or {}).get("mean_l1"),
                "taxonomy_stability": g.get("taxonomy_stability"),
            }
        )
    out.sort(key=lambda x: (x["task"], x["model"]))
    return out


def _markdown_table(rows: List[Dict[str, Any]]) -> str:
    if not rows:
        return "_No data._"
    cols = list(rows[0].keys())
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for r in rows:
        vals = []
        for c in cols:
            v = r.get(c)
            if isinstance(v, dict):
                vals.append(json.dumps(v, sort_keys=True, ensure_ascii=False))
            elif v is None:
                vals.append("NA")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _write_csv(path: Path, sections: Dict[str, List[Dict[str, Any]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["table", "row"])
        for name in sorted(sections.keys()):
            for row in sections[name]:
                writer.writerow([name, json.dumps(row, sort_keys=True, ensure_ascii=False)])


def generate_report(results_path: str | Path, out_dir: str | Path, plan_path: str | Path | None = None) -> Dict[str, Any]:
    """Generate standardized report artifacts from results.jsonl."""
    rows = load_jsonl(results_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig = out / "figures_data"
    fig.mkdir(parents=True, exist_ok=True)

    t1 = _table1(rows)
    t2 = _table2(rows)
    t3 = _table3(rows)
    t4 = _table4(rows)
    sections = {
        "table1_core_metrics": t1,
        "table2_taxonomy": t2,
        "table3_drift": t3,
        "table4_robustness": t4,
    }

    plan_obj = None
    if plan_path is not None and Path(plan_path).exists():
        plan_obj = json.loads(Path(plan_path).read_text(encoding="utf-8"))

    summary = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input_results": str(results_path),
        "record_count": len(rows),
        "plan": plan_obj,
        "tables": {k: v for k, v in sections.items()},
    }
    (out / "report_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )

    md = [
        "# vkbench Report",
        "",
        "## Table 1",
        _markdown_table(t1),
        "",
        "## Table 2",
        _markdown_table(t2),
        "",
        "## Table 3",
        _markdown_table(t3),
        "",
        "## Table 4",
        _markdown_table(t4),
        "",
    ]
    (out / "report_tables.md").write_text("\n".join(md), encoding="utf-8")
    _write_csv(out / "report_tables.csv", sections)

    for name, table in sections.items():
        (fig / f"{name}.json").write_text(
            json.dumps(table, indent=2, sort_keys=True, ensure_ascii=False),
            encoding="utf-8",
        )

    return {
        "record_count": len(rows),
        "table1_rows": len(t1),
        "table2_rows": len(t2),
        "table3_rows": len(t3),
        "table4_rows": len(t4),
    }
