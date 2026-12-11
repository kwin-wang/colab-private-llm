"""本地状态：让 cpl up 可以从断点续跑，让 cpl status 说真话。"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

STATE_DIR = Path(os.environ.get("CPL_HOME", Path.home() / ".config" / "cpl"))
STATE_FILE = STATE_DIR / "state.json"

PHASES = (
    "planned",
    "provisioning",
    "downloading",
    "packing",
    "serving",
    "tunneled",
    "ready",
    "stopped",
    "failed",
)


@dataclass
class State:
    preset: str = ""
    session: str = ""
    remote_port: int = 8081
    local_port: int = 8081
    phase: str = "planned"
    detail: str = ""
    updated_at: float = field(default_factory=time.time)

    # 运行时事实，用于 cpl status 和幂等判断
    gpu_name: str = ""
    vram_used_mib: int = 0
    model_id: str = ""
    context: int = 0
    pid: int = 0
    owner_pid: int = 0

    def save(self) -> None:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        self.updated_at = time.time()
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False))
        tmp.replace(STATE_FILE)

    @classmethod
    def load(cls) -> "State":
        if not STATE_FILE.exists():
            return cls()
        try:
            data = json.loads(STATE_FILE.read_text())
        except (OSError, ValueError):
            return cls()
        known = {k: v for k, v in data.items() if k in cls.__annotations__}
        return cls(**known)

    def advance(self, phase: str, detail: str = "") -> "State":
        if phase not in PHASES:
            raise ValueError(f"未知阶段 {phase!r}")
        self.phase = phase
        self.detail = detail
        self.save()
        return self

    def clear(self) -> "State":
        return self.advance("stopped", "")


def reset() -> None:
    STATE_FILE.unlink(missing_ok=True)


LOCK_FILE = STATE_DIR / "lock"


class Busy(RuntimeError):
    """另一个 cpl 进程正持有锁。"""


def acquire_lock() -> "object":
    """拿部署锁，防止两个 cpl up 同时跑。

    没有锁的时候踩过一次：一个早期 up 在后台超时，把已经成功的状态覆盖成 failed，
    `cpl status` 于是说谎。锁解决并发，下面的 `advance_if_owner` 解决覆盖。
    """
    import fcntl

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    handle = LOCK_FILE.open("w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise Busy("另一个 cpl 正在部署，等它结束或先 cpl down") from None
    handle.write(str(os.getpid()))
    handle.flush()
    return handle


def advance_if_owner(state: "State", phase: str, detail: str = "") -> None:
    """只在状态仍归本进程所有时才落盘。

    判断依据是磁盘上的 owner_pid：别的进程接手过（或已经写过终态），就不覆盖。
    中间步骤由本进程自己写，owner_pid 一直是自己，所以不会被误跳过。
    """
    current = State.load()
    if current.owner_pid not in (0, os.getpid()) and current.phase in ("ready", "stopped"):
        return
    state.advance(phase, detail)


def describe(state: State) -> str:
    """给 cpl status 用的一行摘要。"""
    if state.phase in ("planned", "stopped"):
        return f"未运行（上次预设：{state.preset or '无'}）"
    age = int(time.time() - state.updated_at)
    return (
        f"{state.preset} · {state.phase}"
        f"{' · ' + state.detail if state.detail else ''}"
        f" · 状态更新于 {age}s 前"
    )
