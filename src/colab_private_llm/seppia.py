"""seppia 运行时。

第三方推理引擎，对 Qwen4-35B-A3B 做了深度优化。实测（A100 40G，见 docs/SEPPIA_EVAL.md）：

- 纯解码 195.8 tok/s，开 MTP 草稿 305.6 tok/s（llama.cpp 同机 98）
- 1M 上下文只占 20.5 GB（llama.cpp 512K 就要 37.4 GB）
- 447K token 预填充 56.6 秒

两条必须写在代码里的约束：

1. **许可证是 BUSL-1.1，不是开源。** 个人和小规模商用免费，但「提供托管推理 API」
   需要商业授权。所以只能做成用户显式选择的可选后端，不能随项目默认分发。
2. **上游没有 sm_80 预设。** 官方只发 sm_86/89/120/121。A100 需要自己指定
   CMAKE_CUDA_ARCHITECTURES 编译——实测零源码改动可编，但属于未验证路径。
"""

from __future__ import annotations

from . import remote
from .presets import Preset

REPO = "https://github.com/sfumato-ai/seppia.git"
SRC_DIR = f"{remote.WORKDIR}/seppia"
BUILD_ROOT = f"{SRC_DIR}/build"

LICENSE_NOTICE = """\
seppia 使用 BUSL-1.1 许可证，不是开源许可：
  · 个人、学术、年收入/融资低于 100 万美元的商用：免费
  · 对外提供托管推理 API：需要商业授权（enterprise@scrapegraphai.com）
它不会随本项目分发，只在你的实例上按需编译。
"""

# 卡型 -> CUDA 计算能力。上游只发 86/89/120/121，其余要自编。
SM_BY_GPU = {
    "A100": "80",
    "H100": "90",
    "L4": "89",
    "G4": "89",
    "T4": "75",
}


def sm_for(gpu_name: str) -> str:
    for key, sm in SM_BY_GPU.items():
        if key in gpu_name:
            return sm
    return "89"   # 兜底：上游支持的那代


def build_dir(sm: str) -> str:
    return f"{BUILD_ROOT}/sm{sm}"


def binary(sm: str) -> str:
    return f"{build_dir(sm)}/seppia"


def installed(session: str, sm: str) -> bool:
    out = remote.ssh(
        session, f"test -x {binary(sm)} && echo yes || echo no", timeout=60
    )
    return "yes" in out


def build_script(sm: str) -> str:
    return (
        f"set -e; "
        f"command -v ninja >/dev/null || apt-get install -y -qq ninja-build > /dev/null 2>&1; "
        f"rm -rf {SRC_DIR}; "
        f"git clone --depth 1 {REPO} {SRC_DIR} 2>&1 | tail -1; "
        f"cd {SRC_DIR}; "
        f"cmake -B {build_dir(sm)} -DCMAKE_BUILD_TYPE=Release "
        f"-DCMAKE_CUDA_ARCHITECTURES={sm} -G Ninja > {remote.WORKDIR}/seppia-cmake.log 2>&1; "
        f"cmake --build {build_dir(sm)} -j 8 > {remote.WORKDIR}/seppia-build.log 2>&1; "
        f"test -x {binary(sm)}; "
        f"echo SEPPIA_BUILD_DONE"
    )


def ensure_built(session: str, gpu_name: str) -> str:
    """编译并返回 sm 值。已编过则跳过。"""
    sm = sm_for(gpu_name)
    if installed(session, sm):
        return sm
    log = f"{remote.WORKDIR}/seppia-build-run.log"
    remote.run_background(session, build_script(sm), log)
    remote.wait_for_marker(session, log, "SEPPIA_BUILD_DONE", timeout=3600)
    return sm


def serve_script(preset: Preset, wdir: str, port: int, sm: str) -> str:
    """起服务。

    --quant kv=seal2 是 1M 上下文的关键：低比特 KV 压缩把上下文压进 20 GB。
    --embed-host 把 n-gram 表放主机内存，不占显存。
    """
    return (
        f"set -e; cd {remote.WORKDIR}; "
        f"first=$(ls {wdir}/*.gguf | grep -v -e trunk -e '\\.part' | sort | head -1); "
        f"{binary(sm)} serve \"$first\" "
        f"--quant kv=seal2 --embed-host "
        f"--ctx {preset.context} --port {port} "
        f"> {remote.WORKDIR}/serve.log 2>&1"
    )
