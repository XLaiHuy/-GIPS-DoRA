from scripts.run_counterfactual_gen import build_shared_g_extractor_map


def test_shared_g_extractor_map_only_marks_multi_writer_chunks():
    manifest_groups = {
        ("train", "llama", "g_independent"): {"anchor-1", "llama-only"},
        ("train", "deepseek", "g_independent"): {"anchor-1"},
        ("train", "gpt-6-luna", "g_independent"): {"anchor-1"},
        ("train", "llama", "p_light"): {"anchor-1"},
        ("test", "gemma", "g_independent"): {"ood-1"},
        ("test", "qwen", "g_independent"): {"ood-1"},
    }

    assert build_shared_g_extractor_map(manifest_groups) == {
        ("train", "anchor-1"): "gpt-6-luna",
        ("test", "ood-1"): "gpt-6-luna",
    }
