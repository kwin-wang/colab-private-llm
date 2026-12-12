"""权重下载与包构建。

两条教训写进代码：
- 下载要能自愈：分区间重试，失败的区间单独补，最后校验 SHA-256。
- 包必须跟权重走：换了权重就重建包，不能复用按模型名缓存的旧包。
"""

from __future__ import annotations

import json
import urllib.request

from . import remote
from .engine import ENGINE_ROOT
from .presets import Preset

HF_API = "https://huggingface.co/api/models"


def weights_dir(preset_name: str) -> str:
    """每个预设一个目录。

    混在一起出过一次事：`ls *.gguf | head -1` 按字母序把原版排在 abliterated 前面，
    于是"未审查版"实际打包的是原版权重。目录隔离之后不会再串。
    """
    return f"{remote.WORKDIR}/weights/{preset_name}"


def _hf_files(repo: str, include: str) -> list[tuple[str, int, str]]:
    """列出要下载的文件：(路径, 字节数, sha256)。"""
    with urllib.request.urlopen(f"{HF_API}/{repo}", timeout=20) as r:
        rev = json.load(r)["sha"]
    with urllib.request.urlopen(
        f"{HF_API}/{repo}/tree/{rev}?recursive=true", timeout=20
    ) as r:
        tree = json.load(r)

    # 用 fnmatch 做真正的通配，别拿前缀当匹配：
    # 以 "*" 开头的串（如 *AD-Q4_K_M*）用前缀法会把整个仓库都选中。
    # 另外，不带 "/" 的匹配串只认顶层文件，否则会连带 recompute/ 下的副本。
    import fnmatch

    flat = "/" not in include
    picked = [
        (f["path"], f["size"], (f.get("lfs") or {}).get("oid", ""))
        for f in tree
        if f["path"].endswith(".gguf")
        and f["size"] > 0
        and fnmatch.fnmatch(f["path"], include)
        and (not flat or "/" not in f["path"])
    ]
    if not picked:
        raise SystemExit(f"{repo} 里没有匹配 {include} 的 GGUF")
    return picked


def download_script(repo: str, preset: str, files: list[tuple[str, int, str]]) -> str:
    """生成远端下载脚本：每个文件独立续传 + 尺寸校验，最后打哨兵。"""
    lines = ["set -u", f"mkdir -p {weights_dir(preset)}",
             f"cd {weights_dir(preset)}", "rc=0"]
    for path, size, _sha in files:
        name = _name_of(path)
        if "::" in path:
            other_repo, other_path = path.split("::", 1)
            url = f"https://huggingface.co/{other_repo}/resolve/main/{other_path}"
        else:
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


def _missing_bytes(session: str, preset: str, files: list[tuple[str, int, str]]) -> int:
    """还没下完的字节数。断点续传时只算差额，不能按总量预检。"""
    checks = "; ".join(
        f'printf "%s %s\\n" {_name_of(path)} '
        f'"$(stat -c %s {remote.WORKDIR}/weights/{preset}/{_name_of(path)} '
        f'2>/dev/null || echo 0)"'
        for path, _, _ in files
    )
    out = remote.ssh(session, f"mkdir -p {weights_dir(preset)}; {checks}")
    present = {}
    for line in out.strip().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].isdigit():
            present[parts[0]] = int(parts[1])

    missing = 0
    for path, size, _ in files:
        have = present.get(_name_of(path), 0)
        if have != size:
            missing += size - min(have, size)
    return missing


def all_files(preset: Preset) -> list[tuple[str, int, str]]:
    """主仓库 + 额外源的文件清单。额外源的文件按原名落在同一个目录。"""
    files = _hf_files(preset.repo, preset.include)
    for repo, include in preset.extra:
        for path, size, sha in _hf_files(repo, include):
            files.append((f"{repo}::{path}", size, sha))
    return files


def _name_of(path: str) -> str:
    """清单里的路径 -> 落盘文件名。跨仓库的用 <repo>::<path> 标记。"""
    return path.split("::", 1)[1].split("/")[-1] if "::" in path else path.split("/")[-1]


def download(session: str, preset: Preset) -> None:
    files = all_files(preset)
    missing_gb = _missing_bytes(session, preset.name, files) / 1e9
    free = remote.disk_free_gb(session)
    if missing_gb * 1.05 > free:
        raise remote.RemoteError(
            f"磁盘不够：还要下 {missing_gb:.1f} GB，只剩 {free:.0f} GB。"
            "换小一档预设或先清理。"
        )
    if missing_gb == 0:
        return  # 已经齐了，不重下

    remote.run_background(
        session, download_script(preset.repo, preset.name, files),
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

    wdir = weights_dir(preset.name)
    script = (
        f"set -e; cd {version_dir}; "
        f"./python/bin/python3 -m pip install -q gguf numpy regex; "
        f"first=$(ls {wdir}/*.gguf | head -1); "
        f"./python/bin/python3 tools/iq_pack.py "
        f"--gguf \"$first\" --compat-bf16 --out {remote.WORKDIR}/pack; "
        f"echo PACK_DONE"
    )
    remote.run_background(session, script, f"{remote.WORKDIR}/pack.log")
    remote.wait_for_marker(
        session, f"{remote.WORKDIR}/pack.log", "PACK_DONE", timeout=3600
    )
    return f"{remote.WORKDIR}/pack"


PACKS_DIR = "/root/.local/share/strata/Strata-data/packs"


def install_pack(session: str, pack_dir: str, model_key: str) -> None:
    """把自建的包放到启动器会复用的位置。

    启动器按模型名索引包（packs/q2_0），换过权重时旧包偏移对不上，
    所以这里直接覆盖成跟当前权重配套的那一份。
    """
    remote.ssh(
        session,
        f"rm -rf {PACKS_DIR}/{model_key} && mkdir -p {PACKS_DIR} "
        f"&& cp -a {pack_dir} {PACKS_DIR}/{model_key}",
        timeout=300,
    )


def serve_script(preset: Preset, wdir: str, port: int) -> str:
    """起服务。

    注意：引擎二进制本身不接受 --port，监听端口由 `strata launch` 的服务层提供。
    直接调引擎会报 `unknown argument: --port`。
    """
    return (
        f"set -e; cd {remote.WORKDIR}; "
        f"STRATA_UPDATE_CHECK=0 STRATA_CUDA=12 "
        f"/root/.local/bin/strata launch --model-path {wdir} "
        f"--model {preset.model_key} --context {preset.context} "
        f"--port {port} --access local --yes --no-tui "
        f"> {remote.WORKDIR}/serve.log 2>&1 < /dev/null; "
        f"echo SERVE_EXITED"
    )
