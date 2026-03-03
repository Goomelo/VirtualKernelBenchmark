# vkbench (Virtual Kernel Bench)

`vkbench` is a lightweight and extensible benchmark framework for evaluating model-generated kernels on virtual hardware cmodels.

This repository keeps the original DSL interpreter path and incrementally adds:

- `ArchSpecV2` (GPU/TPU/NPU-like layered architecture description)
- pluggable simulator backends (`interp`, `pipeline`)
- a minimal structured IR (`ProgramIR/KernelIR/OpIR`)
- new complex tasks (SDPA, flash-attn-like, SwiGLU FFN, fused RMSNorm+residual)

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Quick Start

```bash
vkbench list-tasks
vkbench list-arch
vkbench list-sim
vkbench list-models
```

Evaluate one task with default interpreter backend:

```bash
vkbench eval --task elementwise_add --arch simd8_spad4k --model dummy --backend interp --k 1 --out results/
```

Switch to pipeline backend with IR model adapter:

```bash
vkbench eval --task elementwise_add --arch simd8_spad4k --model dummy_ir --backend pipeline --k 1 --out results_pipeline/
```

Evaluate all tasks:

```bash
vkbench eval --all --arch simd16_spad16k --model dummy --backend interp --k 1 --out results_all/
```

## Backward Compatibility

- Existing DSL parser/interpreter remains default backend (`interp`).
- Existing CLI commands still work; new flags are optional.
- `results.jsonl`/`summary.json`/`summary.md` schema remains backward compatible.
  - Optional new fields in JSONL: `backend`, `profile`.

## New Architecture Layer

`vkbench/core/arch.py` remains unchanged for compatibility.

`vkbench/core/arch_v2.py` adds layered definitions:

- `compute`: SIMD width, issue width, tensor-core knobs
- `memory`: DRAM bandwidth/latency, L2/SMEM/REG sizes
- `execution`: warp size, SM count, occupancy knobs
- `scheduling`: scoreboard / OOO issue switches

Built-in `ArchSpecV2` presets include:

- legacy mapped presets: `simd8_spad4k`, `simd16_spad4k`, `simd16_spad16k`
- industrial-style presets: `gpu_like_sm80`, `tpu_like_v4`, `npu_like_edge`

## IR and Backends

### IR

Minimal IR is defined in `vkbench/ir/types.py`:

- `ProgramIR`
- `KernelIR`
- `OpIR`

### Backends

`vkbench/backends/base.py` defines backend interface:

- `compile(program, arch, arch_v2) -> CompiledProgram`
- `run(compiled, inputs, outputs, params) -> BackendRunResult`

Backends:

- `interp`: wraps existing DSL interpreter path
- `pipeline`: structured cycle model over IR; supports a subset of ops
  - can minimally translate simple DSL elementwise-add pattern to IR
  - unsupported opcodes raise clear `NotImplementedError`

## New Tasks

New YAML tasks in `vkbench/tasks/`:

- `sdpa_small.yaml`
- `flashattn_fwd_small.yaml`
- `ffn_swiglu_small.yaml`
- `fused_rmsnorm_residual.yaml`

References are implemented in `vkbench/reference/ops.py`.
Baseline DSL files are in `vkbench/baselines/`.

## Model Adapters

Model adapter contract now supports both DSL and IR output:

- return DSL string
- or return `ModelGeneration(program=<ProgramIR>, program_format="ir")`

Built-in adapters:

- `dummy`
- `dummy_ir`
- `openai_stub`

## Repro Script

```bash
bash scripts/repro.sh
```

## Tests

```bash
pytest -q
```

## License

MIT
