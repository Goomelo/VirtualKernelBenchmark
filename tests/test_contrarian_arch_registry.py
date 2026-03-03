from vkbench.analysis.contrarian_arch import arch_hash_v2, get_contrarian_arch, list_contrarian_arch_ids


def test_contrarian_arch_count():
    ids = list_contrarian_arch_ids()
    assert len(ids) >= 12


def test_contrarian_arch_hash_deterministic():
    spec = get_contrarian_arch("tiny_spad_1k")
    h1 = arch_hash_v2(spec)
    h2 = arch_hash_v2(spec)
    assert h1 == h2
