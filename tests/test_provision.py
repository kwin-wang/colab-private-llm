"""会话列表解析的纯逻辑测试。"""

from colab_private_llm.provision import parse_sessions

EMPTY = "[colab] No active sessions found on server.\n"


def test_empty_listing_yields_no_sessions():
    """CLI 自己的提示不能被当成会话名。"""
    assert parse_sessions(EMPTY) == []


def test_real_session_is_parsed():
    line = "[a100-verify-model] gpu-a100-s-euw4a0 | Hardware: A100 | Variant: GPU\n"
    rows = parse_sessions(line)
    assert [r["name"] for r in rows] == ["a100-verify-model"]


def test_chatter_and_sessions_mix():
    text = EMPTY + "[qwen4-test] gpu-x | Hardware: A100\n"
    rows = parse_sessions(text)
    assert [r["name"] for r in rows] == ["qwen4-test"]
