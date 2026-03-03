# vkbench (Virtual Kernel Bench)

`vkbench` 是一个轻量、可复现的 LLM kernel 评测框架：  
把模型输出的 kernel DSL 放到自定义虚拟硬件上解释执行，并给出正确性与 cycles 性能指标。

## 特性

- 轻量 cycle model simulator（无 GPU、无系统级编译依赖）
- 可插拔 model adapter（内置 `dummy`，预留 `openai_stub`）
- 统一任务格式（YAML）+ 参考实现（NumPy）+ baseline kernel（DSL）
- 评测闭环：`generate -> parse/execute -> correctness -> cycles/speedup -> summary`
- 硬件变体 registry（内置 3 个 arch）

## 安装

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## 快速开始

列出任务与架构：

```bash
vkbench list-tasks
vkbench list-arch
```

单任务评测：

```bash
vkbench eval --task elementwise_add --arch simd8_spad4k --model dummy --k 1 --out results/
```

全任务评测：

```bash
vkbench eval --all --arch simd8_spad4k --model dummy --k 1 --out results_all/
```

## 输出格式

- `results.jsonl`：每行一条 trial 记录
- `summary.json` / `summary.md`：聚合结果

`results.jsonl` 示例（单行）：

```json
{"task":"relu","arch":"simd8_spad4k","model":"dummy","trial_id":0,"correct":true,"cycles":272.0,"speedup":1.0,"error":null,"timestamp":"2026-03-03T07:00:00+00:00"}
```

## DSL 概览（MVP）

支持的核心指令：

- 内存：`vload`, `vstore`, `sload`, `sstore`
- scratchpad：`spad_alloc`, `vload_spad`, `vstore_spad`
- 向量 ALU：`vadd`, `vmul`, `vfma`, `vrelu`, `vscale`, `vadd_scalar`, `vreduce_sum`
- 标量 ALU：`smov`, `sadd`, `ssub`, `smul`, `sdiv`, `ssqrt`
- 循环：`for i in start:end:step` + `endfor`

## 硬件模型

每个 arch 定义：

- SIMD 宽度
- scratchpad 大小
- global/scratch memory 延迟与带宽
- 各类 ALU 指令开销

内置 arch：

- `simd8_spad4k`
- `simd16_spad4k`
- `simd16_spad16k`

## 如何新增任务

1. 在 `vkbench/tasks/` 新增 YAML（字段参考现有 5 个任务）。
2. 在 `vkbench/baselines/` 新增 baseline `.dsl` 并在 YAML 中引用。
3. 在 `vkbench/core/task.py` 的 `run_reference` 中添加 NumPy reference 分支。
4. 运行：

```bash
vkbench eval --task <new_task> --arch simd8_spad4k --model dummy --k 1
```

## 如何新增硬件变体

在 `vkbench/core/arch.py` 的 `builtin_arch_registry()` 增加 `ArchSpec` 条目，然后：

```bash
vkbench list-arch
vkbench eval --all --arch <new_arch> --model dummy
```

## 如何接入真实 LLM

1. 新建 adapter（可参考 `vkbench/models/base.py`）：
   - 实现 `generate(task_spec, arch_spec, seed, attempt_id) -> str`
2. 在 `vkbench/core/runner.py` 的 `get_model_adapter()` 注册新 adapter。
3. 保证返回文本是合法 DSL。

当前 `vkbench/models/openai_stub.py` 为占位实现，可在其中接入真实 API 调用逻辑。

## 可复现实验脚本

```bash
bash scripts/repro.sh
```

会固定 seed，依次在 3 个 arch 上跑全任务，并把结果写到 `artifacts/`。

## 项目结构

```text
vkbench/
  core/         # arch/task/runner/results
  sim/          # DSL parser + interpreter + cycles + machine
  models/       # adapter interface + dummy + stub
  tasks/        # task yaml
  baselines/    # baseline dsl
tests/
```

## License

MIT
