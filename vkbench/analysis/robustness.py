from __future__ import annotations

import json
import random
import re
from statistics import mean, pstdev
from typing import Any, Dict, Iterable, List, Tuple


_VREG_TOKEN = re.compile(r"\bv(\d+)\b")
_SREG_TOKEN = re.compile(r"\bs(\d+)\b")
_NUM_TOKEN = re.compile(r"(?<![\w.])(-?\d+\.\d+|-?\d+)(?![\w.])")


def _split_instruction(line: str) -> tuple[str, List[str]]:
    stripped = line.strip()
    if not stripped:
        return "", []
    pieces = stripped.split(maxsplit=1)
    op = pieces[0].lower()
    args = [x.strip() for x in pieces[1].split(",")] if len(pieces) > 1 else []
    return op, args


def _rw_sets(line: str) -> tuple[set[str], set[str], bool]:
    """Return (reads, writes, pure_op) for conservative reordering."""
    op, args = _split_instruction(line)
    if not op:
        return set(), set(), False
    pure_ops = {"vadd", "vmul", "vfma", "vrelu", "vscale", "vadd_scalar"}
    if op not in pure_ops:
        return set(), set(), False
    reads: set[str] = set()
    writes: set[str] = set()
    if args:
        writes.add(args[0])
        reads.update(a for a in args[1:] if _VREG_TOKEN.search(a) or _SREG_TOKEN.search(a))
    return reads, writes, True


def _rename_registers(dsl_text: str, seed: int) -> tuple[str, Dict[str, Any]]:
    rng = random.Random(seed)
    regs = sorted(set(_VREG_TOKEN.findall(dsl_text)))
    if len(regs) <= 1:
        return dsl_text, {"renamed": 0}

    mapped = regs[:]
    rng.shuffle(mapped)
    trans = {f"v{k}": f"v{mapped[i]}" for i, k in enumerate(regs)}
    keys = sorted(trans.keys(), key=len, reverse=True)
    out = dsl_text
    for key in keys:
        out = re.sub(rf"\b{re.escape(key)}\b", trans[key], out)
    return out, {"renamed": len(trans)}


def _reorder_independent_lines(dsl_text: str) -> tuple[str, Dict[str, Any]]:
    lines = dsl_text.splitlines()
    depth = 0
    first_swapped: tuple[int, int] | None = None
    for i in range(len(lines) - 1):
        a = lines[i].strip()
        b = lines[i + 1].strip()
        if not a or not b or a.startswith("#") or b.startswith("#"):
            continue
        if a.startswith("for ") or a == "endfor" or b.startswith("for ") or b == "endfor":
            continue
        # Conservative: same loop depth and both pure ops.
        ra, wa, oka = _rw_sets(lines[i])
        rb, wb, okb = _rw_sets(lines[i + 1])
        if not (oka and okb):
            continue
        if wa & (rb | wb):
            continue
        if wb & (ra | wa):
            continue
        first_swapped = (i, i + 1)
        break

    if first_swapped is None:
        return dsl_text, {"swapped": 0}
    i, j = first_swapped
    lines[i], lines[j] = lines[j], lines[i]
    return "\n".join(lines), {"swapped": 1, "pair": [i, j], "depth_hint": depth}


def _add_noop_comments_or_whitespace(dsl_text: str, seed: int) -> tuple[str, Dict[str, Any]]:
    rng = random.Random(seed)
    lines = dsl_text.splitlines()
    if not lines:
        return "# noop", {"inserted": 1}
    pos = rng.randrange(0, len(lines) + 1)
    lines.insert(pos, "")
    lines.insert(min(pos + 1, len(lines)), "# noop comment for robustness")
    return "\n".join(lines), {"inserted": 2, "position": pos}


def _normalize_number(tok: str) -> str:
    if "." in tok:
        try:
            val = float(tok)
        except ValueError:
            return tok
        text = f"{val:.6f}".rstrip("0").rstrip(".")
        if "." not in text:
            text += ".0"
        return text
    return str(int(tok))


def _normalize_immediates_format(dsl_text: str) -> tuple[str, Dict[str, Any]]:
    count = 0

    def repl(m: re.Match[str]) -> str:
        nonlocal count
        count += 1
        return _normalize_number(m.group(1))

    out = _NUM_TOKEN.sub(repl, dsl_text)
    return out, {"normalized_numbers": count}


def generate_dsl_variants(dsl_text: str, *, seed: int, max_variants: int) -> List[Dict[str, Any]]:
    """Generate deterministic, semantics-preserving DSL surface variants."""
    variants: List[Dict[str, Any]] = []
    if max_variants <= 0:
        return variants

    candidates: List[tuple[str, str, Dict[str, Any]]] = []
    v1, m1 = _rename_registers(dsl_text, seed=seed)
    candidates.append(("rename_registers", v1, m1))
    v2, m2 = _reorder_independent_lines(dsl_text)
    candidates.append(("reorder_independent_lines", v2, m2))
    v3, m3 = _add_noop_comments_or_whitespace(dsl_text, seed=seed + 17)
    candidates.append(("add_noop_comments_or_whitespace", v3, m3))
    v4, m4 = _normalize_immediates_format(dsl_text)
    candidates.append(("normalize_immediates_format", v4, m4))

    seen: set[str] = set()
    for idx, (kind, text, meta) in enumerate(candidates):
        if text == dsl_text and kind != "add_noop_comments_or_whitespace":
            continue
        if text in seen:
            continue
        seen.add(text)
        variants.append(
            {
                "variant_id": f"v{idx:02d}_{kind}",
                "type": kind,
                "dsl_text": text,
                "meta": meta,
            }
        )
        if len(variants) >= max_variants:
            break
    return variants


def generate_prompt_variants(
    task_name: str,
    arch_id: str,
    base_prompt: str,
    *,
    seed: int,
    max_variants: int,
) -> List[Dict[str, Any]]:
    """Generate deterministic, semantics-preserving prompt variants."""
    rng = random.Random(seed)
    base = base_prompt.strip()
    variants: List[Dict[str, Any]] = []
    if max_variants <= 0:
        return variants

    bullets = [ln for ln in base.splitlines() if ln.strip().startswith(("-", "*"))]
    non_bullets = [ln for ln in base.splitlines() if not ln.strip().startswith(("-", "*"))]
    if bullets:
        reordered = bullets[:]
        rng.shuffle(reordered)
        txt = "\n".join(non_bullets + reordered)
        variants.append(
            {
                "variant_id": "p00_reorder_bullets",
                "type": "reorder_bullets",
                "prompt_text": txt,
                "meta": {"task": task_name, "arch": arch_id},
            }
        )

    benign = base + "\n\nNote: keep output deterministic and concise."
    variants.append(
        {
            "variant_id": "p01_benign_sentence",
            "type": "add_benign_sentence",
            "prompt_text": benign,
            "meta": {"task": task_name, "arch": arch_id},
        }
    )

    sep = base.replace(",", " | ")
    variants.append(
        {
            "variant_id": "p02_separator_swap",
            "type": "separator_swap",
            "prompt_text": sep,
            "meta": {"task": task_name, "arch": arch_id},
        }
    )

    return variants[:max_variants]


def _sig_vector(sig: Dict[str, Any]) -> List[float]:
    op = sig.get("op_counts", {})
    return [
        float(sig.get("global_bytes_load", 0)),
        float(sig.get("global_bytes_store", 0)),
        float(sig.get("spad_bytes_load", 0)),
        float(sig.get("spad_bytes_store", 0)),
        float(sig.get("barrier_count", 0)),
        float(sig.get("atomic_count", 0)),
        float(op.get("add", 0)),
        float(op.get("mul", 0)),
        float(op.get("fma", 0)),
        float(op.get("reduce", 0)),
        float(op.get("other", 0)),
    ]


def _l1(a: List[float], b: List[float]) -> float:
    return float(sum(abs(x - y) for x, y in zip(a, b)))


def _extract_signature_field(record: Dict[str, Any]) -> Dict[str, Any] | None:
    sig = record.get("signature")
    if isinstance(sig, dict):
        if isinstance(sig.get("executed"), dict):
            return sig["executed"]
        if isinstance(sig.get("contrarian"), dict):
            return sig["contrarian"]
        return sig
    return None


def _extract_taxonomy(record: Dict[str, Any]) -> Any:
    return record.get("taxonomy")


def compute_invariance(
    records: List[Dict[str, Any]],
    *,
    group_keys: Tuple[str, ...] = ("task", "model", "arch", "backend"),
) -> Dict[str, Any]:
    """Compute robustness invariance metrics from variant run records."""
    grouped: Dict[Tuple[str, ...], List[Dict[str, Any]]] = {}
    for rec in records:
        key = tuple(str(rec.get(k, "")) for k in group_keys)
        grouped.setdefault(key, []).append(rec)

    groups_out: List[Dict[str, Any]] = []
    corr_rates: List[float] = []
    delta_means: List[float] = []
    sig_means: List[float] = []
    tax_rates: List[float] = []

    for key in sorted(grouped.keys()):
        rows = sorted(
            grouped[key],
            key=lambda r: (
                str((r.get("variant") or {}).get("variant_id", "")),
                int(r.get("trial_id", 0)),
            ),
        )
        baseline = rows[0]
        baseline_correct = bool(baseline.get("correct", False))
        corr_eq = [1.0 if bool(r.get("correct", False)) == baseline_correct else 0.0 for r in rows]
        corr_rate = float(mean(corr_eq)) if corr_eq else 0.0

        speed_deltas: List[float] = []
        b_speed = baseline.get("speedup")
        if b_speed is not None:
            for r in rows[1:]:
                s = r.get("speedup")
                if s is not None:
                    speed_deltas.append(float(s) - float(b_speed))

        b_sig = _extract_signature_field(baseline)
        sig_drifts: List[float] = []
        if b_sig is not None:
            bvec = _sig_vector(b_sig)
            for r in rows[1:]:
                rsig = _extract_signature_field(r)
                if rsig is not None:
                    sig_drifts.append(_l1(bvec, _sig_vector(rsig)))

        b_tax = _extract_taxonomy(baseline)
        tax_flags: List[float] = []
        if b_tax is not None:
            bcanon = json.dumps(b_tax, sort_keys=True, separators=(",", ":"))
            for r in rows:
                tax = _extract_taxonomy(r)
                tcanon = json.dumps(tax, sort_keys=True, separators=(",", ":"))
                tax_flags.append(1.0 if tcanon == bcanon else 0.0)
        tax_rate = float(mean(tax_flags)) if tax_flags else None

        g = {group_keys[i]: key[i] for i in range(len(group_keys))}
        g.update(
            {
                "n_records": len(rows),
                "correctness_invariance_rate": corr_rate,
                "speedup_invariance_stats": {
                    "mean_delta": float(mean(speed_deltas)) if speed_deltas else None,
                    "std_delta": float(pstdev(speed_deltas)) if len(speed_deltas) > 1 else 0.0 if speed_deltas else None,
                },
                "signature_drift_stats": {
                    "mean_l1": float(mean(sig_drifts)) if sig_drifts else None,
                    "std_l1": float(pstdev(sig_drifts)) if len(sig_drifts) > 1 else 0.0 if sig_drifts else None,
                },
                "taxonomy_stability": tax_rate,
            }
        )
        groups_out.append(g)
        corr_rates.append(corr_rate)
        if speed_deltas:
            delta_means.append(float(mean(speed_deltas)))
        if sig_drifts:
            sig_means.append(float(mean(sig_drifts)))
        if tax_rate is not None:
            tax_rates.append(float(tax_rate))

    overall = {
        "group_count": len(groups_out),
        "correctness_invariance_rate": float(mean(corr_rates)) if corr_rates else None,
        "speedup_invariance_stats": {"mean_delta": float(mean(delta_means)) if delta_means else None},
        "signature_drift_stats": {"mean_l1": float(mean(sig_means)) if sig_means else None},
        "taxonomy_stability": float(mean(tax_rates)) if tax_rates else None,
    }
    return {
        "overall": overall,
        "groups": groups_out,
    }
