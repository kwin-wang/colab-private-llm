"""预设表的纯逻辑测试：不联网、不建实例。"""

from colab_private_llm.presets import GPU_TIERS, PRESETS, get, recommend


def test_every_preset_points_at_a_known_tier():
    for preset in PRESETS.values():
        assert preset.gpu in GPU_TIERS, preset.name


def test_disk_estimate_covers_weights_and_pack():
    for preset in PRESETS.values():
        assert preset.total_disk_gb() > preset.weights_gb


def test_40g_card_is_not_offered_the_231gb_model():
    """核心产品判断：放不下的模型不该出现在推荐里。"""
    names = [p.name for p in recommend(GPU_TIERS["A100"])]
    assert "qwen-fast" in names
    assert "deepseek-max" not in names


def test_80g_card_gets_the_quality_tier():
    names = [p.name for p in recommend(GPU_TIERS["A100-80"])]
    assert "qwen-quality" in names


def test_unknown_preset_fails_loudly():
    try:
        get("nope")
    except SystemExit as exc:
        assert "未知预设" in str(exc)
    else:
        raise AssertionError("应当报错")


def test_default_context_is_the_model_maximum():
    assert get("qwen-fast").context == 1_048_576
