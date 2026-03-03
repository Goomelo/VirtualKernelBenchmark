from __future__ import annotations

import math

import numpy as np


def matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a @ b).astype(np.float32)


def softmax_stable(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x.astype(np.float32)
    max_x = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - max_x)
    den = np.sum(exp_x, axis=axis, keepdims=True)
    return (exp_x / den).astype(np.float32)


def sdpa(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    d = q.shape[-1]
    scale = np.float32(1.0 / math.sqrt(max(1, d)))
    scores = (q @ k.T).astype(np.float32) * scale
    probs = softmax_stable(scores, axis=-1)
    return (probs @ v).astype(np.float32)


def flashattn_like(q: np.ndarray, k: np.ndarray, v: np.ndarray, block: int) -> np.ndarray:
    # Simplified online-softmax style block compute for small tensors.
    t, d = q.shape
    out = np.zeros((t, d), dtype=np.float32)
    scale = np.float32(1.0 / math.sqrt(max(1, d)))
    for i in range(t):
        m_i = np.float32(-1e30)
        l_i = np.float32(0.0)
        acc = np.zeros((d,), dtype=np.float32)
        for start in range(0, t, block):
            end = min(t, start + block)
            scores = (q[i : i + 1] @ k[start:end].T).reshape(-1).astype(np.float32) * scale
            m_new = np.maximum(m_i, np.max(scores))
            exp_old = np.exp(m_i - m_new) * l_i
            exp_blk = np.exp(scores - m_new)
            l_new = exp_old + np.sum(exp_blk)
            if l_new == 0:
                continue
            acc = (acc * (exp_old / l_new)) + ((exp_blk @ v[start:end]) / l_new)
            m_i = m_new
            l_i = l_new
        out[i] = acc
    return out.astype(np.float32)


def silu(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return (x / (1.0 + np.exp(-x))).astype(np.float32)


def swiglu_ffn(x: np.ndarray, w1: np.ndarray, w2: np.ndarray, w3: np.ndarray) -> np.ndarray:
    g = matmul(x, w1)
    u = matmul(x, w2)
    h = silu(g) * u
    return matmul(h, w3)


def rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    x = x.astype(np.float32)
    w = weight.astype(np.float32)
    mean_sq = np.mean(np.square(x), axis=-1, keepdims=True, dtype=np.float32)
    inv_rms = 1.0 / np.sqrt(mean_sq + np.float32(eps))
    return (x * inv_rms * w.reshape(1, -1)).astype(np.float32)


def fused_rmsnorm_residual(x: np.ndarray, residual: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    return rmsnorm((x + residual).astype(np.float32), weight=weight, eps=eps)
