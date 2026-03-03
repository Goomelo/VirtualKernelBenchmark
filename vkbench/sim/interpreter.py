from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np

from vkbench.core.arch import ArchSpec
from vkbench.reference import ops as ref_ops
from vkbench.sim.cycles import CycleCounter
from vkbench.sim.dsl import ForLoop, Instruction, Node, parse_program
from vkbench.sim.machine import MachineError, MachineState


class ExecutionError(RuntimeError):
    pass


def _safe_eval(expr: str, env: Dict[str, Any]) -> float:
    tree = ast.parse(expr, mode="eval")
    allowed_nodes = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.FloorDiv,
        ast.USub,
        ast.Name,
        ast.Load,
        ast.Constant,
    )
    for node in ast.walk(tree):
        if not isinstance(node, allowed_nodes):
            raise ExecutionError(f"Unsafe expression: '{expr}'")
    compiled = compile(tree, "<vkbench-expr>", "eval")
    value = eval(compiled, {"__builtins__": {}}, env)  # noqa: S307
    return float(value)


@dataclass
class ExecutionResult:
    outputs: Dict[str, np.ndarray]
    cycles: float


class Interpreter:
    def __init__(self, arch: ArchSpec):
        self.arch = arch

    def run(
        self,
        kernel_text: str,
        inputs: Dict[str, np.ndarray],
        outputs: Dict[str, np.ndarray],
        params: Dict[str, Any],
    ) -> ExecutionResult:
        program = parse_program(kernel_text)
        state = MachineState(arch=self.arch, memories=inputs, outputs=outputs)
        counter = CycleCounter(self.arch)
        env = dict(params)
        try:
            self._exec_nodes(program, state, counter, env)
        except (MachineError, ValueError, ZeroDivisionError) as e:
            raise ExecutionError(str(e)) from e
        return ExecutionResult(outputs=outputs, cycles=counter.total_cycles)

    def _eval(self, token: str, state: MachineState, env: Dict[str, Any]) -> float:
        merged = dict(env)
        merged.update(state.scalar_regs)
        return _safe_eval(token, merged)

    def _int_eval(self, token: str, state: MachineState, env: Dict[str, Any]) -> int:
        return int(round(self._eval(token, state, env)))

    def _read_vec(self, state: MachineState, reg: str, n: int) -> np.ndarray:
        if reg not in state.vector_regs:
            raise ExecutionError(f"Unknown vector register '{reg}'")
        return state.vector_regs[reg][:n]

    def _exec_nodes(
        self,
        nodes: List[Node],
        state: MachineState,
        counter: CycleCounter,
        env: Dict[str, Any],
    ) -> None:
        for node in nodes:
            if isinstance(node, ForLoop):
                start = self._int_eval(node.start, state, env)
                end = self._int_eval(node.end, state, env)
                step = self._int_eval(node.step, state, env)
                if step == 0:
                    raise ExecutionError(f"Line {node.line}: for step cannot be zero")
                rng = range(start, end, step) if step > 0 else range(start, end, step)
                for i in rng:
                    env[node.var] = i
                    self._exec_nodes(node.body, state, counter, env)
                continue
            self._exec_instruction(node, state, counter, env)

    def _exec_instruction(
        self,
        ins: Instruction,
        state: MachineState,
        counter: CycleCounter,
        env: Dict[str, Any],
    ) -> None:
        op = ins.op
        a = ins.args
        if op == "spad_alloc":
            name, size = a
            state.alloc_spad(name, self._int_eval(size, state, env))
            return
        if op == "vload":
            dst, mem, offset, n_expr = a
            n = self._int_eval(n_expr, state, env)
            self._check_n(n, ins.line)
            off = self._int_eval(offset, state, env)
            state.vector_regs[dst] = state.read_global(mem, off, n)
            counter.global_mem(n)
            return
        if op == "vstore":
            mem, offset, src, n_expr = a
            n = self._int_eval(n_expr, state, env)
            self._check_n(n, ins.line)
            off = self._int_eval(offset, state, env)
            state.write_global(mem, off, self._read_vec(state, src, n))
            counter.global_mem(n)
            return
        if op == "vload_spad":
            dst, spad, offset, n_expr = a
            n = self._int_eval(n_expr, state, env)
            self._check_n(n, ins.line)
            off = self._int_eval(offset, state, env)
            state.vector_regs[dst] = state.read_spad(spad, off, n)
            counter.scratch_mem(n)
            return
        if op == "vstore_spad":
            spad, offset, src, n_expr = a
            n = self._int_eval(n_expr, state, env)
            self._check_n(n, ins.line)
            off = self._int_eval(offset, state, env)
            state.write_spad(spad, off, self._read_vec(state, src, n))
            counter.scratch_mem(n)
            return
        if op == "vadd":
            dst, x, y, n_expr = a
            n = self._int_eval(n_expr, state, env)
            state.vector_regs[dst] = self._read_vec(state, x, n) + self._read_vec(state, y, n)
            counter.alu("vadd", n)
            return
        if op == "vmul":
            dst, x, y, n_expr = a
            n = self._int_eval(n_expr, state, env)
            state.vector_regs[dst] = self._read_vec(state, x, n) * self._read_vec(state, y, n)
            counter.alu("vmul", n)
            return
        if op == "vfma":
            dst, x, y, z, n_expr = a
            n = self._int_eval(n_expr, state, env)
            state.vector_regs[dst] = self._read_vec(state, x, n) * self._read_vec(state, y, n) + self._read_vec(
                state, z, n
            )
            counter.alu("vfma", n)
            return
        if op == "vrelu":
            dst, src, n_expr = a
            n = self._int_eval(n_expr, state, env)
            state.vector_regs[dst] = np.maximum(self._read_vec(state, src, n), 0.0)
            counter.alu("vrelu", n)
            return
        if op == "vscale":
            dst, src, scalar, n_expr = a
            n = self._int_eval(n_expr, state, env)
            s = self._eval(scalar, state, env)
            state.vector_regs[dst] = self._read_vec(state, src, n) * np.float32(s)
            counter.alu("vscale", n)
            return
        if op == "vadd_scalar":
            dst, src, scalar, n_expr = a
            n = self._int_eval(n_expr, state, env)
            s = self._eval(scalar, state, env)
            state.vector_regs[dst] = self._read_vec(state, src, n) + np.float32(s)
            counter.alu("vadd_scalar", n)
            return
        if op == "vreduce_sum":
            dst, src, n_expr = a
            n = self._int_eval(n_expr, state, env)
            state.scalar_regs[dst] = float(np.sum(self._read_vec(state, src, n), dtype=np.float32))
            counter.alu("vreduce_sum", n)
            return
        if op == "sload":
            dst, mem, offset = a
            off = self._int_eval(offset, state, env)
            state.scalar_regs[dst] = float(state.read_global(mem, off, 1)[0])
            counter.global_mem(1)
            counter.alu("sload")
            return
        if op == "sstore":
            mem, offset, src = a
            off = self._int_eval(offset, state, env)
            val = np.array([np.float32(self._eval(src, state, env))], dtype=np.float32)
            state.write_global(mem, off, val)
            counter.global_mem(1)
            counter.alu("sstore")
            return
        if op == "smov":
            dst, value = a
            state.scalar_regs[dst] = self._eval(value, state, env)
            counter.alu("smov")
            return
        if op in {"sadd", "ssub", "smul", "sdiv"}:
            dst, lhs, rhs = a
            lv = self._eval(lhs, state, env)
            rv = self._eval(rhs, state, env)
            if op == "sadd":
                out = lv + rv
            elif op == "ssub":
                out = lv - rv
            elif op == "smul":
                out = lv * rv
            else:
                out = lv / rv
            state.scalar_regs[dst] = out
            counter.alu(op)
            return
        if op == "ssqrt":
            dst, src = a
            v = self._eval(src, state, env)
            if v < 0:
                raise ExecutionError("sqrt received negative input")
            state.scalar_regs[dst] = float(np.sqrt(np.float32(v)))
            counter.alu("ssqrt")
            return
        if op == "sdpa_fwd":
            out_name, q_name, k_name, v_name, t_expr, d_expr = a
            t = self._int_eval(t_expr, state, env)
            d = self._int_eval(d_expr, state, env)
            q = state.get_mem(q_name).reshape(t, d)
            k = state.get_mem(k_name).reshape(t, d)
            v = state.get_mem(v_name).reshape(t, d)
            out = ref_ops.sdpa(q, k, v)
            self._write_tensor(state, out_name, out)
            counter.global_mem(int(4 * t * d))
            counter.alu("vfma", elements=int(4 * t * t * d))
            return
        if op == "flashattn_fwd":
            out_name, q_name, k_name, v_name, t_expr, d_expr, block_expr = a
            t = self._int_eval(t_expr, state, env)
            d = self._int_eval(d_expr, state, env)
            block = self._int_eval(block_expr, state, env)
            q = state.get_mem(q_name).reshape(t, d)
            k = state.get_mem(k_name).reshape(t, d)
            v = state.get_mem(v_name).reshape(t, d)
            out = ref_ops.flashattn_like(q, k, v, block=block)
            self._write_tensor(state, out_name, out)
            counter.global_mem(int(4 * t * d))
            counter.alu("vfma", elements=int(3 * t * t * d))
            return
        if op == "ffn_swiglu":
            out_name, x_name, w1_name, w2_name, w3_name, t_expr, d_expr, h_expr = a
            t = self._int_eval(t_expr, state, env)
            d = self._int_eval(d_expr, state, env)
            h = self._int_eval(h_expr, state, env)
            x = state.get_mem(x_name).reshape(t, d)
            w1 = state.get_mem(w1_name).reshape(d, h)
            w2 = state.get_mem(w2_name).reshape(d, h)
            w3 = state.get_mem(w3_name).reshape(h, d)
            out = ref_ops.swiglu_ffn(x, w1, w2, w3)
            self._write_tensor(state, out_name, out)
            counter.global_mem(int((x.size + w1.size + w2.size + w3.size + out.size)))
            counter.alu("vfma", elements=int(6 * t * d * h))
            return
        if op == "fused_rmsnorm_residual":
            out_name, x_name, r_name, weight_name, t_expr, d_expr, eps_expr = a
            t = self._int_eval(t_expr, state, env)
            d = self._int_eval(d_expr, state, env)
            eps = self._eval(eps_expr, state, env)
            x = state.get_mem(x_name).reshape(t, d)
            r = state.get_mem(r_name).reshape(t, d)
            w = state.get_mem(weight_name).reshape(d)
            out = ref_ops.fused_rmsnorm_residual(x, r, w, eps=float(eps))
            self._write_tensor(state, out_name, out)
            counter.global_mem(int(x.size + r.size + w.size + out.size))
            counter.alu("vfma", elements=int(6 * t * d))
            return
        raise ExecutionError(f"Line {ins.line}: unknown op '{op}'")

    def _check_n(self, n: int, line: int) -> None:
        if n <= 0:
            raise ExecutionError(f"Line {line}: vector width n must be > 0")
        if n > self.arch.simd_width:
            raise ExecutionError(f"Line {line}: n={n} exceeds SIMD width {self.arch.simd_width}")

    def _write_tensor(self, state: MachineState, name: str, value: np.ndarray) -> None:
        target = state.get_mem(name)
        if target.shape != value.shape:
            raise ExecutionError(
                f"Tensor shape mismatch writing '{name}': expected {target.shape}, got {value.shape}"
            )
        target[...] = value.astype(np.float32)
