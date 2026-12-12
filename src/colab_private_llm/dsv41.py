"""DeepSeek V4.1 Flash 的运行时。

这条路径和 Qwen 那条不一样，三处差别值得记下来：

1. **引擎是另一个可执行文件。** DeepSeek 走 `strata-dsv41`，不是 `strata`；
   而且发布包里的架构不含 A100 需要的 sm_80，必须从源码编译。
2. **包的格式是 maya-ds4。** 用 `tools/dsv41/pack_gguf.py` 打，产物里有
   `ds4.txt` / `tensors.txt` / `engram.bin` / `tokenizer/`，不是 Qwen 那套 index.txt。
3. **Engram 表在另一个仓库。** 111 GB 的 n-gram 表由 ISTA-DASLab 单独发布，
   uncensored 和原版共用同一份；转包时还要一份 unsloth 首片提供哈希参数。

服务层复用官方的 `serve/server.py`，它接受 `--config` 指定任意可执行文件和参数，
正好用来挂我们编译出来的引擎。
"""

from __future__ import annotations

import json

from . import remote
from .presets import Preset

SOURCE_DIR = f"{remote.WORKDIR}/src13"
BUILD_DIR = f"{remote.WORKDIR}/build13"
DSV41_EXE = f"{BUILD_DIR}/strata-dsv41"
PACK_DIR = f"{remote.WORKDIR}/dsv41-pack"
CONFIG = f"{remote.WORKDIR}/dsv41-serve.json"

STRATA_VERSION = "v0.2.13"   # 最后一个支持 DeepSeek 的版本


def build_script() -> str:
    """拉源码并编译 sm_80 的 strata-dsv41。"""
    return (
        f"set -e; cd {remote.WORKDIR}; "
        f"curl -fsSL https://codeload.github.com/Niko1221/Strata/tar.gz/refs/tags/"
        f"{STRATA_VERSION} -o src13.tgz; "
        f"rm -rf {SOURCE_DIR}; mkdir -p {SOURCE_DIR}; "
        f"tar -xzf src13.tgz -C {SOURCE_DIR} --strip-components=1; "
        f"cmake -S {SOURCE_DIR} -B {BUILD_DIR} -DCMAKE_BUILD_TYPE=Release "
        f"-DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_DSV41=ON -DSTRATA_BUILD_TESTS=OFF "
        f"-DCMAKE_CUDA_ARCHITECTURES=80 > {remote.WORKDIR}/cmake13.log 2>&1; "
        f"cmake --build {BUILD_DIR} --target strata-dsv41 -j 8 "
        f"> {remote.WORKDIR}/build13.log 2>&1; "
        f"test -x {DSV41_EXE}; echo DSV41_BUILD_DONE"
    )


def ensure_built(session: str) -> None:
    out = remote.ssh(session, f"test -x {DSV41_EXE} && echo yes || echo no", timeout=60)
    if "yes" in out:
        return
    log = f"{remote.WORKDIR}/dsv41-build.log"
    remote.run_background(session, build_script(), log)
    remote.wait_for_marker(session, log, "DSV41_BUILD_DONE", timeout=3600)


def _ggufs(session: str, wdir: str) -> list[str]:
    listing = remote.ssh(session, f"ls -1 {wdir}/*.gguf | sort", timeout=60)
    return [p.strip() for p in listing.splitlines() if p.strip()]


def _split(session: str, wdir: str) -> tuple[list[str], str, str, str]:
    """分成 (模型分片, Engram 文件, Engram 元数据, 草稿模型)。

    Engram 和元数据必须显式排除，否则会被当成模型分片传给转包工具。
    """
    paths = _ggufs(session, wdir)
    # 草稿模型和 Engram、元数据都不是模型分片，混进去会让转包工具解析错
    skip = ("Engram", "UD-Q8_K_XL", "dspark")
    shards = [p for p in paths if not any(k in p for k in skip)]
    engram = [p for p in paths if "Engram" in p]
    meta = [p for p in paths if "UD-Q8_K_XL" in p]
    if not shards or not engram or not meta:
        raise remote.RemoteError(
            f"权重不全：模型分片 {len(shards)}、Engram {len(engram)}、元数据 {len(meta)}"
        )
    drafter = [p for p in paths if "dspark" in p]
    return shards, engram[0], meta[0], (drafter[0] if drafter else "")


def pack_script(session: str, wdir: str) -> str:
    shards, engram, meta, drafter = _split(session, wdir)
    dspark = f"--dspark-gguf {drafter} " if drafter else ""
    return (
        f"set -e; cd {SOURCE_DIR}; "
        f"python3 tools/dsv41/pack_gguf.py --model {wdir} "
        f"--shards {' '.join(shards)} "
        f"--engram {engram} --engram-meta {meta} {dspark}--out {PACK_DIR}; "
        f"echo DSV41_PACK_DONE"
    )


def pack(session: str, wdir: str) -> str:
    log = f"{remote.WORKDIR}/dsv41-pack.log"
    remote.run_background(session, pack_script(session, wdir), log)
    remote.wait_for_marker(session, log, "DSV41_PACK_DONE", timeout=3600)
    return PACK_DIR


def serve_script(preset: Preset, wdir: str, port: int) -> str:
    """写一份 server.py 的配置再起它。

    引擎本身不接受 --port，端口由服务层持有；这正是复用 server.py 的原因。
    """
    cfg = {
        "exe": DSV41_EXE,
        # DSV41 的开关和 Qwen 引擎不同：没有 --expert-cache / --prefill，
        # 多传一个就整条命令被拒（只打印用法）。这里只留实测存在的。
        "args": [
            "--pack", PACK_DIR,
            "--serve",
            "--max-context", str(preset.context),
            "--dspark", "auto",
        ],
        "cwd": remote.WORKDIR,
        "tokenizer": f"{PACK_DIR}/tokenizer",
        "model_name": preset.alias or preset.name,
        "log": f"{remote.WORKDIR}/dsv41-engine.log",
        "host": "127.0.0.1",
        "port": port,
    }
    payload = json.dumps(cfg, indent=2)
    terminal = "/root/.local/share/strata/terminal/current"
    # 服务层必须用 v0.2.13 源码里那份：新版终端的 server.py 会主动拒绝
    # DeepSeek（"This version of Strata no longer runs DeepSeek models"）。
    return (
        f"set -e; cat > {CONFIG} <<'JSON'\n{payload}\nJSON\n"
        f"{terminal}/python/bin/python3 {SOURCE_DIR}/serve/server.py "
        f"--engine strata --config {CONFIG} --host 127.0.0.1 --port {port} "
        f"> {remote.WORKDIR}/serve.log 2>&1"
    )
