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
