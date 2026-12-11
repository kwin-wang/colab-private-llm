"""和 Colab 实例打交道的唯一入口。

两条硬规矩（都是被坑出来的）：
1. 超过 30 秒的活一律 nohup 后台跑，靠日志哨兵判断完成 —— 长连接会被判静默。
2. 端口先探测再用 —— Colab 自己占着 8080。
"""

from __future__ import annotations

import shlex
import subprocess
import time
from dataclasses import dataclass

COLAB = "colab"
WORKDIR = "/content/cpl"


class RemoteError(RuntimeError):
    pass


def _run(argv: list[str], timeout: int = 120) -> str:
    proc = subprocess.run(
        argv, capture_output=True, text=True, timeout=timeout
    )
    if proc.returncode != 0:
        raise RemoteError(
            f"{' '.join(argv[:3])} 失败（{proc.returncode}）："
            f"{(proc.stderr or proc.stdout).strip()[:800]}"
        )
    return proc.stdout


def ssh(session: str, command: str, timeout: int = 120) -> str:
    """在实例上跑一条 shell 命令。"""
    return _run([COLAB, "ssh", "-s", session, "--", command], timeout=timeout)


def run_background(session: str, script: str, log: str) -> None:
    """把一段脚本扔到后台，立即返回。"""
    ssh(
        session,
        f"mkdir -p {WORKDIR} && "
        f"nohup bash -c {shlex.quote(script)} > {log} 2>&1 < /dev/null &",
    )


def wait_for_marker(
    session: str, log: str, marker: str, timeout: int = 1800, interval: int = 10
) -> str:
    """轮询日志直到出现哨兵行。返回日志尾部。"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        tail = ssh(session, f"tail -c 4000 {log} 2>/dev/null || true")
        if marker in tail:
            return tail
        for bad in ("Traceback", "command not found", "No space left"):
            if bad in tail:
                raise RemoteError(f"后台任务失败：\n{tail[-1200:]}")
        time.sleep(interval)
    raise RemoteError(f"等待 {marker} 超时（{timeout}s）。日志尾部：\n{tail[-1200:]}")


def port_free(session: str, port: int) -> bool:
    out = ssh(
        session,
        f"curl -s -m 2 -o /dev/null http://127.0.0.1:{port}/v1/models "
        f"&& echo BUSY || echo FREE",
    )
    return "FREE" in out


def pick_port(session: str, preferred: int) -> int:
    """从 preferred 往上找第一个没人用的端口。"""
    for port in range(preferred, preferred + 20):
        if port_free(session, port):
            return port
    raise RemoteError(f"{preferred}-{preferred + 19} 全被占用")


def disk_free_gb(session: str) -> float:
    out = ssh(session, "df -B1G /content | tail -1 | awk '{print $4}'")
    return float(out.strip() or 0)


def gpu(session: str) -> tuple[str, int, int]:
    """(型号, 总显存 MiB, 已用 MiB)"""
    out = ssh(
        session,
        "nvidia-smi --query-gpu=name,memory.total,memory.used "
        "--format=csv,noheader,nounits",
    )
    name, total, used = [x.strip() for x in out.strip().split(",")[:3]]
    return name, int(total), int(used)
