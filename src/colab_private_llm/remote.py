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
    """把一段脚本扔到后台，立即返回。

    必须用 setsid 把子进程放进新会话：只用 `nohup ... &` 时，后台任务仍挂着
    继承来的通道，ssh 会一直等到它跑完（实测下载阶段被本地 120s 超时打断）。
    """
    out = ssh(
        session,
        f"mkdir -p {WORKDIR}; "
        f"setsid bash -c {shlex.quote(script)} > {log} 2>&1 < /dev/null & "
        f"echo LAUNCHED",
        timeout=60,
    )
    if "LAUNCHED" not in out:
        raise RemoteError(f"后台任务没能启动：{out[:400]}")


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


def wait_http(session: str, port: int, timeout: int = 1800, interval: int = 10) -> str:
    """等远端服务真的能应答 /v1/models。

    比日志哨兵可靠：日志里出现 "serve:" 时模型可能还没加载完。
    """
    deadline = time.monotonic() + timeout
    last = ""
    while time.monotonic() < deadline:
        last = ssh(
            session,
            f"curl -s -m 4 http://127.0.0.1:{port}/v1/models || true",
            timeout=30,
        )
        if '"object"' in last and '"data"' in last:
            return last
        time.sleep(interval)
    tail = ssh(session, f"tail -c 1500 {WORKDIR}/serve.log 2>/dev/null || true")
    raise RemoteError(f"服务 {timeout}s 内没起来。日志尾部：\n{tail}")


LOG_FILES = {
    "serve": f"{WORKDIR}/serve.log",       # 启动器输出：加载进度、端口、就绪
    "download": f"{WORKDIR}/download.log",  # 权重下载
    "pack": f"{WORKDIR}/pack.log",         # 原生包构建
    "install": f"{WORKDIR}/install.log",   # 引擎安装
}

# 引擎自己的日志由启动器写在 state 目录，按时间取最新一份
ENGINE_LOG_GLOB = "/root/.local/state/strata/launch/*.engine.log"


def log_path(session: str, source: str) -> str:
    """把来源名解析成远端真实路径。"""
    if source == "engine":
        path = ssh(
            session, f"ls -1t {ENGINE_LOG_GLOB} 2>/dev/null | head -1"
        ).strip()
        if not path:
            raise RemoteError("还没有引擎日志（模型没启动过？）")
        return path
    try:
        return LOG_FILES[source]
    except KeyError:
        raise RemoteError(
            f"未知日志来源 {source!r}，可选：{', '.join(LOG_FILES)}, engine"
        ) from None


def tail(session: str, path: str, lines: int = 60) -> str:
    return ssh(session, f"tail -n {lines} {path} 2>/dev/null || echo '(还没有内容)'")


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
