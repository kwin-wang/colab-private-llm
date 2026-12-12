"""llama.cpp 运行时。

为什么需要它：Strata 的原生专家路径会拒绝某些社区量化档。
实测 AtomicChat 的 Qwen4 AD-Q4_K_M，引擎报
`native experts: expert geometry is not whole blocks` —— 包是按官方配方做的
（qwen4_split_gguf → iq_pack --compat-bf16），但那份文件的专家张量区域之间
夹了别的张量，引擎按连续布局算步长就对不上。模型卡本身也说 llama.cpp 能跑，
所以这类模型走这条后端。

驱动版本是硬约束：Colab 的驱动是 CUDA 13.0，用 13.5 编译的预编译包会在加载时
报 `the provided PTX was compiled with an unsupported toolchain`，所以固定用 12.8 包。
"""

from __future__ import annotations

from . import remote
from .presets import Preset

LLAMA_BUILD = "b13171"
LLAMA_CUDA = "12.8"          # 匹配 Colab 的驱动；13.5 的包会因为 PTX 版本被拒
# 目录名带上 CUDA 版本：不隔离的话，手动下过的 13.5 包会被当成已安装而复用，
# 然后在加载时报 PTX 工具链不匹配。
LLAMA_DIR = f"{remote.WORKDIR}/llama-cuda{LLAMA_CUDA}"
_RELEASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_BUILD}"


def install_script() -> str:
    return (
        f"set -e; mkdir -p {LLAMA_DIR}; cd {LLAMA_DIR}; "
        f"curl -fLsS --retry 3 -o bin.tgz "
        f"{_RELEASE}/llama-{LLAMA_BUILD}-bin-ubuntu-cuda-{LLAMA_CUDA}-x64.tar.gz; "
        f"curl -fLsS --retry 3 -o cudart.tgz "
        f"{_RELEASE}/cudart-llama-{LLAMA_BUILD}-bin-ubuntu-cuda-{LLAMA_CUDA}-x64.tar.gz; "
        f"tar -xzf bin.tgz --strip-components=1; "
        f"tar -xzf cudart.tgz --strip-components=1; "
        f"test -x {LLAMA_DIR}/llama-server; "
        f"touch {LLAMA_DIR}/.cuda{LLAMA_CUDA}; "
        f"echo LLAMA_INSTALL_DONE"
    )


def install(session: str) -> None:
    log = f"{remote.WORKDIR}/llama-install.log"
    remote.run_background(session, install_script(), log)
    remote.wait_for_marker(session, log, "LLAMA_INSTALL_DONE", timeout=1800)


def installed(session: str) -> bool:
    out = remote.ssh(
        session,
        f"test -x {LLAMA_DIR}/llama-server "
        f"&& test -f {LLAMA_DIR}/.cuda{LLAMA_CUDA} && echo yes || echo no",
        timeout=60,
    )
    return "yes" in out


def serve_script(preset: Preset, wdir: str, port: int) -> str:
    """起 llama-server。

    -ngl 99 把能放的层全放卡上；--jinja 用模型自带的对话模板；
    shard 2（PLE 表）由 llama.cpp 按文件名自己找，不用显式指定。
    """
    alias = preset.alias or preset.name
    return (
        f"set -e; cd {remote.WORKDIR}; "
        f"export LD_LIBRARY_PATH={LLAMA_DIR}:$LD_LIBRARY_PATH; "
        f"first=$(ls {wdir}/*.gguf | grep -v -e trunk -e '\\.part' | sort | head -1); "
        f"{LLAMA_DIR}/llama-server -m \"$first\" "
        f"--host 127.0.0.1 --port {port} -ngl 99 -fa on --jinja "
        f"-c {preset.context} --alias {alias} "
        f"> {remote.WORKDIR}/serve.log 2>&1"
    )
