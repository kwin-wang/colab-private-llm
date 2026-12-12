"""Colab 会话生命周期。幂等：有就复用，不重复计费。"""

from __future__ import annotations

import json
import os
import subprocess

from .presets import GpuTier


def _colab(argv: list[str], timeout: int = 300) -> str:
    env = dict(os.environ)
    # 分配可能长时间挂起，限制请求超时让它快速失败
    env.setdefault("COLAB_CLI_REQUEST_TIMEOUT", "35")
    env.setdefault("COLAB_CLI_ASSIGN_RETRIES", "1")
    env.setdefault("COLAB_CLI_RETRY_BACKOFF", "3")
    try:
        proc = subprocess.run(
            ["colab", *argv], capture_output=True, text=True,
            timeout=timeout, env=env,
        )
    except FileNotFoundError:
        raise RuntimeError(
            "找不到 colab 命令。先安装并登录：\n"
            "  uv tool install google-colab-cli\n"
            "  colab sessions      # 首次会走一次 Google 授权"
        ) from None
    if proc.returncode != 0:
        raise RuntimeError(
            f"colab {' '.join(argv)} 失败：{(proc.stderr or proc.stdout)[:900]}"
        )
    return proc.stdout


def parse_sessions(text: str) -> list[dict]:
    """把 `colab sessions` 的输出解析成会话列表。

    CLI 自己的提示也是 "[...]" 开头（例如 "[colab] No active sessions found"），
    不加这层过滤就会凭空造出一个叫 colab 的会话。
    """
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("[") or "]" not in line:
            continue
        name = line[1 : line.index("]")]
        if name == "colab":
            continue
        rows.append({"name": name, "raw": line})
    return rows


def sessions() -> list[dict]:
    return parse_sessions(_colab(["sessions"], timeout=60))


def find(name: str) -> dict | None:
    return next((s for s in sessions() if s["name"] == name), None)


def ensure(session: str, tier: GpuTier) -> str:
    """确保实例存在且规格正确；已存在则直接复用。"""
    if find(session):
        return session

    argv = ["new", "-s", session, "--gpu", tier.name]
    if tier.high_mem:
        argv.append("--high-mem")
    try:
        _colab(argv, timeout=900)
    except RuntimeError as exc:
        msg = str(exc)
        if "503" in msg:
            raise RuntimeError(
                f"申请 {tier.name} 失败（HTTP 503）：容量不足或账号未接受条款。\n"
                "  · 首次使用请先在浏览器打开 https://colab.research.google.com/ 接受条款\n"
                "  · 否则等几分钟重试，或换 --gpu L4"
            ) from None
        if "400" in msg:
            raise RuntimeError(
                f"当前账号没有 {tier.name} 的额度。试试 --gpu L4 或 --gpu T4。"
            ) from None
        raise
    return session


def stop(session: str) -> None:
    if not find(session):
        return
    _colab(["stop", "-s", session], timeout=300)
