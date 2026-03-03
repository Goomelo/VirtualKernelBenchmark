from vkbench.analysis.contrarian_arch import get_contrarian_arch
from vkbench.analysis.scoring import score_signature
from vkbench.analysis.signature import extract_signature
from vkbench.core.arch_v2 import get_arch_v2


def test_tiny_spad_penalty_not_lower_than_normal_arch():
    dsl = """
spad_alloc s0, 1024
for i in 0:64:8
vload v0, x, i, 8
vstore_spad s0, i, v0, 8
vload_spad v1, s0, i, 8
vstore y, i, v1, 8
endfor
"""
    tiny_arch = get_contrarian_arch("tiny_spad_1k")
    normal_arch = get_arch_v2("simd16_spad16k")
    sig_tiny = extract_signature(dsl, arch_v2=tiny_arch, backend_name="interp")
    sig_normal = extract_signature(dsl, arch_v2=normal_arch, backend_name="interp")
    tiny_score = score_signature(sig_tiny, tiny_arch, contrarian_id="tiny_spad_1k")
    normal_score = score_signature(sig_normal, normal_arch, contrarian_id=None)
    assert tiny_score["penalty"] >= normal_score["penalty"]
