"""Analysis helpers for architecture-stress experiments."""

from vkbench.analysis.contrarian_arch import (
    arch_hash_v2,
    get_contrarian_arch,
    list_contrarian_arch_ids,
)
from vkbench.analysis.scoring import compute_adaptation, score_signature
from vkbench.analysis.signature import extract_signature

__all__ = [
    "arch_hash_v2",
    "get_contrarian_arch",
    "list_contrarian_arch_ids",
    "extract_signature",
    "score_signature",
    "compute_adaptation",
]
