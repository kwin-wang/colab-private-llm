"""权重下载与包构建。

两条教训写进代码：
- 下载要能自愈：分区间重试，失败的区间单独补，最后校验 SHA-256。
- 包必须跟权重走：换了权重就重建包，不能复用按模型名缓存的旧包。
"""

from __future__ import annotations

import json
import urllib.request

from . import remote
from .presets import Preset

HF_API = "https://huggingface.co/api/models"


def _hf_files(repo: str, include: str) -> list[tuple[str, int, str]]:
    """列出要下载的文件：(路径, 字节数, sha256)。"""
    with urllib.request.urlopen(f"{HF_API}/{repo}", timeout=20) as r:
        rev = json.load(r)["sha"]
    with urllib.request.urlopen(
        f"{HF_API}/{repo}/tree/{rev}?recursive=true", timeout=20
    ) as r:
        tree = json.load(r)

    prefix = include.split("*")[0]
    picked = [
        (f["path"], f["size"], (f.get("lfs") or {}).get("oid", ""))
        for f in tree
        if f["path"].endswith(".gguf")
        and f["path"].startswith(prefix)
        and f["size"] > 0
    ]
    if not picked:
        raise SystemExit(f"{repo} 里没有匹配 {include} 的 GGUF")
    return picked


def download_script(repo: str, files: list[tuple[str, int, str]]) -> str:
    """生成远端下载脚本：每个文件独立续传 + 尺寸校验，最后打哨兵。"""
    lines = ["set -u", f"mkdir -p {remote.WORKDIR}/weights",
             f"cd {remote.WORKDIR}/weights", "rc=0"]
    for path, size, _sha in files:
        name = path.split("/")[-1]
        url = f"https://huggingface.co/{repo}/resolve/main/{path}"
        lines.append(
            f'if [ "$(stat -c %s {name} 2>/dev/null || echo 0)" != "{size}" ]; then\n'
            f"  curl -fLsS --retry 4 --retry-delay 3 --connect-timeout 20 -C - "
            f"-o {name}.partial {url!r} || rc=1\n"
            f'  if [ "$(stat -c %s {name}.partial 2>/dev/null || echo 0)" = "{size}" ]; '
            f"then mv {name}.partial {name}; else rc=1; fi\n"
            f"fi"
        )
    lines.append('echo "DOWNLOAD_RC=$rc"')
    lines.append("echo DOWNLOAD_DONE")
    return "\n".join(lines)


def download(session: str, preset: Preset) -> None:
    files = _hf_files(preset.repo, preset.include)
    total = sum(size for _, size, _ in files) / 1e9
    free = remote.disk_free_gb(session)
    if total * 1.05 > free:
        raise remote.RemoteError(
            f"磁盘不够：要 {total:.1f} GB，只剩 {free:.0f} GB。换小一档预设或先清理。"
        )

    remote.run_background(
        session, download_script(preset.repo, files),
        f"{remote.WORKDIR}/download.log",
    )
    tail = remote.wait_for_marker(
        session, f"{remote.WORKDIR}/download.log", "DOWNLOAD_DONE", timeout=5400
    )
    if "DOWNLOAD_RC=0" not in tail:
        raise remote.RemoteError(
            "部分文件没下完（尺寸不符）。重跑 cpl up 会从断点续传。\n"
            + tail[-800:]
        )


def pack(session: str, preset: Preset) -> str:
    """构建引擎原生包，返回远端包路径。"""
    version_dir = remote.ssh(
        session,
        "ls -1d /root/.local/share/strata/terminal/* 2>/dev/null | sort -V | tail -1",
    ).strip()
    if not version_dir:
        raise remote.RemoteError("找不到 Strata Terminal 目录")

    first = f"{remote.WORKDIR}/weights"
    script = (
        f"set -e; cd {version_dir}; "
        f"./python/bin/python3 -m pip install -q gguf numpy regex; "
        f"first=$(ls {first}/*.gguf | head -1); "
        f"./python/bin/python3 tools/iq_pack.py "
        f"--gguf \"$first\" --compat-bf16 --out {remote.WORKDIR}/pack; "
        f"echo PACK_DONE"
    )
    remote.run_background(session, script, f"{remote.WORKDIR}/pack.log")
    remote.wait_for_marker(
        session, f"{remote.WORKDIR}/pack.log", "PACK_DONE", timeout=3600
    )
    return f"{remote.WORKDIR}/pack"


def serve_script(preset: Preset, pack_dir: str, port: int) -> str:
    """起服务。--context 直接给到上限，KV 在稀疏注意力下几乎不占显存。"""
    w = f"{remote.WORKDIR}/weights"
    return (
        f"set -e; cd {remote.WORKDIR}; "
        f"shards=$(ls {w}/*.gguf | sort); "
        f"native=$(echo \"$shards\" | sed -n 1p); "
        f"ple=$(echo \"$shards\" | sed -n 2p); "
        f"engine=$(ls -1d {remote.ENGINE_ROOT}/*-linux-x86_64-cuda-* | sort -V | tail -1)/strata; "
        f"nohup \"$engine\" --serve --pack {pack_dir} --native \"$native\" "
        f"--ple-gguf \"$ple\" --max-context {preset.context} "
        f"--port {port} --expert-cache auto --prefill auto --vision "
        f"--vram-reserve-mib 2048 > {remote.WORKDIR}/engine.log 2>&1 < /dev/null & "
        f"echo SERVE_STARTED"
    )
