from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import yaml

from vkbench.reference import ops as ref_ops


ROOT = Path(__file__).resolve().parent.parent
TASK_DIR = ROOT / "tasks"
BASELINE_DIR = ROOT / "baselines"


@dataclass(frozen=True)
class IOSpec:
    name: str
    shape: List[Any]
    dtype: str
    generator: str | None = None


@dataclass(frozen=True)
class TaskSpec:
    name: str
    description: str
    inputs: List[IOSpec]
    outputs: List[IOSpec]
    reference: str
    op: str | None
    baseline_kernel: str
    metrics: Dict[str, float]
    params: Dict[str, Any]


def _resolve_shape(shape: List[Any], variables: Dict[str, Any]) -> List[int]:
    dims: List[int] = []
    for dim in shape:
        if isinstance(dim, int):
            dims.append(dim)
        elif isinstance(dim, str):
            if dim.isdigit():
                dims.append(int(dim))
            elif dim in variables:
                dims.append(int(variables[dim]))
            else:
                raise ValueError(f"Unknown shape symbol '{dim}'")
        else:
            raise TypeError(f"Unsupported dim type: {dim!r}")
    return dims


def _sample_params(spec: TaskSpec, rng: np.random.Generator) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in spec.params.items():
        if isinstance(value, list):
            out[key] = value[int(rng.integers(0, len(value)))]
        else:
            out[key] = value
    return out


def _make_input_array(io: IOSpec, shape: List[int], rng: np.random.Generator) -> np.ndarray:
    if io.dtype != "float32":
        raise ValueError(f"Only float32 is supported in MVP. Got: {io.dtype}")
    gen = io.generator or "normal"
    if gen == "normal":
        return rng.normal(0.0, 1.0, size=shape).astype(np.float32)
    if gen == "uniform":
        return rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)
    if gen == "ones":
        return np.ones(shape, dtype=np.float32)
    if gen == "zeros":
        return np.zeros(shape, dtype=np.float32)
    raise ValueError(f"Unknown input generator '{gen}'")


def load_task(name: str) -> TaskSpec:
    path = TASK_DIR / f"{name}.yaml"
    if not path.exists():
        known = ", ".join(sorted(p.stem for p in TASK_DIR.glob("*.yaml")))
        raise FileNotFoundError(f"Task '{name}' not found at {path}. Known: {known}")
    return load_task_file(path)


def load_task_file(path: Path) -> TaskSpec:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    baseline_field = raw["baseline_kernel"]
    if isinstance(baseline_field, str) and baseline_field.endswith(".dsl"):
        baseline_path = BASELINE_DIR / baseline_field
        baseline_text = baseline_path.read_text(encoding="utf-8")
    else:
        baseline_text = str(baseline_field)
    return TaskSpec(
        name=raw["name"],
        description=raw["description"],
        inputs=[IOSpec(**item) for item in raw["inputs"]],
        outputs=[IOSpec(**item) for item in raw["outputs"]],
        reference=raw["reference"],
        op=raw.get("op"),
        baseline_kernel=baseline_text,
        metrics=raw.get("metrics", {"atol": 1e-5, "rtol": 1e-4}),
        params=raw.get("params", {}),
    )


def list_tasks() -> List[str]:
    return sorted(p.stem for p in TASK_DIR.glob("*.yaml"))


def generate_case(task: TaskSpec, seed: int) -> tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    params = _sample_params(task, rng)
    variables = dict(params)
    inputs: Dict[str, np.ndarray] = {}
    for io in task.inputs:
        shape = _resolve_shape(io.shape, variables)
        inputs[io.name] = _make_input_array(io, shape, rng)
    outputs: Dict[str, np.ndarray] = {}
    for io in task.outputs:
        shape = _resolve_shape(io.shape, variables)
        outputs[io.name] = np.zeros(shape, dtype=np.float32)
    return inputs, outputs, params


def run_reference(task: TaskSpec, inputs: Dict[str, np.ndarray], params: Dict[str, Any]) -> Dict[str, np.ndarray]:
    if task.reference == "elementwise_add":
        return {"y": (inputs["x"] + inputs["y_in"]).astype(np.float32)}
    if task.reference == "relu":
        return {"y": np.maximum(inputs["x"], 0.0).astype(np.float32)}
    if task.reference == "reduce_sum":
        return {"out": np.array([np.sum(inputs["x"], dtype=np.float32)], dtype=np.float32)}
    if task.reference == "matmul_small":
        return {"C": ref_ops.matmul(inputs["A"], inputs["B"])}
    if task.reference == "rmsnorm":
        x = inputs["x"].astype(np.float32)
        weight = inputs["weight"].astype(np.float32)
        eps = float(params.get("eps", 1e-5))
        return {"y": ref_ops.rmsnorm(x.reshape(1, -1), weight=weight, eps=eps).reshape(-1).astype(np.float32)}
    if task.reference == "sdpa_small":
        return {"out": ref_ops.sdpa(inputs["q"], inputs["k"], inputs["v"])}
    if task.reference == "flashattn_fwd_small":
        block = int(params.get("block", 4))
        return {"out": ref_ops.flashattn_like(inputs["q"], inputs["k"], inputs["v"], block=block)}
    if task.reference == "ffn_swiglu_small":
        return {"out": ref_ops.swiglu_ffn(inputs["x"], inputs["w1"], inputs["w2"], inputs["w3"])}
    if task.reference == "fused_rmsnorm_residual":
        eps = float(params.get("eps", 1e-5))
        return {
            "y": ref_ops.fused_rmsnorm_residual(
                inputs["x"],
                inputs["residual"],
                inputs["weight"],
                eps=eps,
            )
        }
    raise ValueError(f"Unknown reference function '{task.reference}'")


def check_correctness(
    task: TaskSpec,
    actual: Dict[str, np.ndarray],
    expected: Dict[str, np.ndarray],
) -> tuple[bool, str | None]:
    atol = float(task.metrics.get("atol", 1e-5))
    rtol = float(task.metrics.get("rtol", 1e-4))
    for out in task.outputs:
        name = out.name
        if name not in actual:
            return False, f"Missing output '{name}'"
        if actual[name].shape != expected[name].shape:
            return False, f"Shape mismatch for '{name}': {actual[name].shape} vs {expected[name].shape}"
        if not np.allclose(actual[name], expected[name], atol=atol, rtol=rtol):
            max_abs = float(np.max(np.abs(actual[name] - expected[name])))
            return False, f"Output '{name}' mismatch (max_abs_diff={max_abs:.6g})"
    return True, None
