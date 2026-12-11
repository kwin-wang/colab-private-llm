"""本地隧道：把远端 127.0.0.1:8081 映射到本地回环。

注意：不能用 `colab ssh -s X -- -N -L ...` —— `--` 后面是要执行的命令，
`-N` 会被当成命令名。必须走 OpenSSH 的 ProxyCommand 形式。
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request

PROXY_TEMPLATE = "colab ssh --proxy-mode -s {session}"


def _ssh_available() -> bool:
    return shutil.which("ssh") is not None


def start(session: str, local_port: int, remote_port: int) -> subprocess.Popen:
    if not _ssh_available():
        raise RuntimeError("找不到 ssh 客户端")
    argv = [
        "ssh", "-N",
        "-L", f"{local_port}:127.0.0.1:{remote_port}",
        "-o", f"ProxyCommand={PROXY_TEMPLATE.format(session=session)}",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ExitOnForwardFailure=yes",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=3",
        "root@colab-runtime",
    ]
    return subprocess.Popen(
        argv,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )


def wait_ready(local_port: int, timeout: int = 120) -> dict:
    """等到本地能拿到 /v1/models。"""
    deadline = time.monotonic() + timeout
    last: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{local_port}/v1/models", timeout=5
            ) as r:
                return __import__("json").load(r)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = exc
            time.sleep(2)
    raise RuntimeError(f"隧道 {timeout}s 内没通：{last}")


def stop(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), 15)
    except (ProcessLookupError, PermissionError):
        proc.terminate()


def smoke(local_port: int, model_id: str) -> dict:
    """冒烟测试：确认能真的生成，而不只是端口开着。"""
    import json

    body = json.dumps({
        "model": model_id,
        "messages": [{"role": "user", "content": "只回复两个字：可以"}],
        "max_tokens": 16,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{local_port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic()
    with urllib.request.urlopen(req, timeout=180) as r:
        out = json.load(r)
    return {
        "latency_s": round(time.monotonic() - started, 2),
        "answer": out["choices"][0]["message"]["content"][:80],
        "usage": out.get("usage", {}),
    }
