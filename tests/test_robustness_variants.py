from pathlib import Path

from vkbench.analysis.robustness import generate_dsl_variants
from vkbench.sim.dsl import parse_program


def test_generate_dsl_variants_parseable():
    dsl_path = Path(__file__).resolve().parent.parent / "vkbench" / "baselines" / "elementwise_add.dsl"
    dsl = dsl_path.read_text(encoding="utf-8")
    variants = generate_dsl_variants(dsl, seed=0, max_variants=4)
    assert len(variants) >= 2
    for v in variants:
        parsed = parse_program(v["dsl_text"])
        assert len(parsed) >= 1
