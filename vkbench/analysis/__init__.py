"""Analysis helpers for architecture-stress experiments."""

from vkbench.analysis.contrarian_arch import (
    arch_hash_v2,
    get_contrarian_arch,
    list_contrarian_arch_ids,
)
from vkbench.analysis.harness import ExperimentPlan, load_plan, run_plan
from vkbench.analysis.report import generate_report
from vkbench.analysis.robustness import compute_invariance, generate_dsl_variants, generate_prompt_variants
from vkbench.analysis.scoring import compute_adaptation, score_signature
from vkbench.analysis.signature import extract_signature

__all__ = [
    "arch_hash_v2",
    "get_contrarian_arch",
    "list_contrarian_arch_ids",
    "generate_dsl_variants",
    "generate_prompt_variants",
    "extract_signature",
    "score_signature",
    "compute_adaptation",
    "compute_invariance",
    "ExperimentPlan",
    "load_plan",
    "run_plan",
    "generate_report",
]
