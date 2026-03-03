from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List


@dataclass
class EvalRecord:
    task: str
    arch: str
    model: str
    trial_id: int
    correct: bool
    cycles: float | None
    speedup: float | None
    error: str | None
    timestamp: str
    backend: str | None = None
    profile: Dict[str, float] | None = None
    arch_hash: str | None = None
    contrarian_arch: str | None = None
    contrarian_arch_hash: str | None = None
    signature: Dict[str, Any] | None = None
    scores: Dict[str, Any] | None = None
    variant: Dict[str, Any] | None = None
    plan: Dict[str, Any] | None = None

    def to_json(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "task": self.task,
            "arch": self.arch,
            "model": self.model,
            "trial_id": self.trial_id,
            "correct": self.correct,
            "cycles": self.cycles,
            "speedup": self.speedup,
            "error": self.error,
            "timestamp": self.timestamp,
        }
        if self.backend is not None:
            payload["backend"] = self.backend
        if self.profile is not None:
            payload["profile"] = self.profile
        if self.arch_hash is not None:
            payload["arch_hash"] = self.arch_hash
        if self.contrarian_arch is not None:
            payload["contrarian_arch"] = self.contrarian_arch
        if self.contrarian_arch_hash is not None:
            payload["contrarian_arch_hash"] = self.contrarian_arch_hash
        if self.signature is not None:
            payload["signature"] = self.signature
        if self.scores is not None:
            payload["scores"] = self.scores
        if self.variant is not None:
            payload["variant"] = self.variant
        if self.plan is not None:
            payload["plan"] = self.plan
        return payload


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_jsonl(path: Path, records: Iterable[EvalRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record.to_json(), ensure_ascii=False) + "\n")


def summarize(records: List[EvalRecord], fast_p: float) -> Dict[str, Any]:
    total = len(records)
    correct_records = [r for r in records if r.correct and r.cycles is not None]
    pass_rate = (len(correct_records) / total) if total > 0 else 0.0
    avg_cycles = (
        sum(float(r.cycles) for r in correct_records) / len(correct_records)
        if correct_records
        else None
    )
    valid_speedups = [float(r.speedup) for r in correct_records if r.speedup is not None]
    avg_speedup = (sum(valid_speedups) / len(valid_speedups)) if valid_speedups else None
    fast_count = sum(1 for r in correct_records if (r.speedup or 0.0) >= fast_p)
    fast_rate = (fast_count / len(correct_records)) if correct_records else 0.0
    return {
        "total_trials": total,
        "pass_rate": pass_rate,
        "avg_cycles": avg_cycles,
        "avg_speedup": avg_speedup,
        "fast_p_threshold": fast_p,
        "fast_p_rate": fast_rate,
    }


def write_summary_json(path: Path, summary: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def write_summary_md(path: Path, summary: Dict[str, Any]) -> None:
    lines = [
        "# vkbench summary",
        "",
        f"- total_trials: {summary['total_trials']}",
        f"- pass_rate: {summary['pass_rate']:.4f}",
        f"- avg_cycles: {summary['avg_cycles']}",
        f"- avg_speedup: {summary['avg_speedup']}",
        f"- fast_p_threshold: {summary['fast_p_threshold']}",
        f"- fast_p_rate: {summary['fast_p_rate']:.4f}",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
