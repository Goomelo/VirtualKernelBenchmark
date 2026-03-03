from pathlib import Path

from vkbench.analysis.signature import extract_signature
from vkbench.core.arch_v2 import get_arch_v2


def test_signature_extract_from_baseline_dsl():
    dsl_path = Path(__file__).resolve().parent.parent / "vkbench" / "baselines" / "elementwise_add.dsl"
    text = dsl_path.read_text(encoding="utf-8")
    sig = extract_signature(text, arch_v2=get_arch_v2("simd8_spad4k"), backend_name="interp")
    assert sig["parse_success"] is True
    assert sig["format"] == "dsl"
    assert sig["op_counts"]["load"] > 0
    assert sig["global_bytes_load"] > 0
