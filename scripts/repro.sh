#!/usr/bin/env bash
set -euo pipefail

OUT_ROOT="${1:-artifacts/repro_$(date +%Y%m%d_%H%M%S)}"
SEED="${SEED:-42}"
K="${K:-1}"
MODEL="${MODEL:-dummy}"

mkdir -p "${OUT_ROOT}"

for ARCH in simd8_spad4k simd16_spad4k simd16_spad16k; do
  echo "[vkbench] running ARCH=${ARCH}"
  vkbench eval --all --arch "${ARCH}" --model "${MODEL}" --k "${K}" --seed "${SEED}" --out "${OUT_ROOT}/${ARCH}"
done

echo "[vkbench] done. artifacts: ${OUT_ROOT}"
