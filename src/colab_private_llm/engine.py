"""引擎（Strata）的安装与架构探测。

核心判断：发布包不一定覆盖你的卡。A100 要 sm_80，而部分发布包只有 86/89/120。
先探测，缺了才编译 —— 编译要 10 分钟，能省就省。
"""

from __future__ import annotations

import re

from . import remote

# 引擎版本按模型挑，不能全局写死：
#   v0.2.13 是最后一个能跑 DeepSeek 的版本
#   Qwen4-35B-A3B 从 v0.2.2x 起才进模型表
STRATA_VERSION = "v0.2.13"
STRATA_FEED = f"https://github.com/Niko1221/Strata/releases/download/{STRATA_VERSION}"


def feed(version: str) -> str:
    return f"https://github.com/Niko1221/Strata/releases/download/{version}"
ENGINE_ROOT = "/root/.local/share/strata/components/engine"

# 卡型 -> CUDA 计算能力，用于判断发布包是否覆盖
SM_BY_GPU = {
    "A100": "sm_80",
    "H100": "sm_90",
    "L4": "sm_89",
    "G4": "sm_89",
    "T4": "sm_75",
}


def install_script(version: str) -> str:
    url = feed(version)
    return (
        f"cd {remote.WORKDIR} && "
        f"curl -fsSL {url}/install.sh -o install-{version}.sh && "
        f"STRATA_FEED={url} bash install-{version}.sh && "
        f"echo ENGINE_INSTALL_DONE"
    )


def install(session: str, version: str = STRATA_VERSION) -> str:
    """装指定版本的 Terminal。装过再跑是幂等的。"""
    log = f"{remote.WORKDIR}/install-{version}.log"
    remote.run_background(session, install_script(version), log)
    remote.wait_for_marker(session, log, "ENGINE_INSTALL_DONE", timeout=1200)
    return engine_binary(session)


def engine_binary(session: str, kind: str = "strata") -> str:
    """找到已安装的引擎可执行文件（取最新版本目录）。"""
    out = remote.ssh(
        session,
        f"ls -1d {ENGINE_ROOT}/*-linux-x86_64-cuda-* 2>/dev/null | sort -V | tail -1",
    )
    root = out.strip()
    if not root:
        raise remote.RemoteError("引擎目录不存在，先跑 cpl up 的安装阶段")
    return f"{root}/{kind}"


def supported_arches(session: str, binary: str) -> set[str]:
    """二进制里实际带的目标架构（ELF cubin + PTX）。"""
    out = remote.ssh(
        session,
        f"cuobjdump -lelf {binary} 2>/dev/null; cuobjdump -lptx {binary} 2>/dev/null",
        timeout=180,
    )
    return set(re.findall(r"sm_\d+", out))


def ensure_arch(session: str, gpu_name: str, version: str = STRATA_VERSION) -> None:
    """目标架构缺失时源码编译。已经覆盖则直接返回。"""
    target = None
    for key, sm in SM_BY_GPU.items():
        if key in gpu_name:
            target = sm
            break
    if target is None:
        return  # 不认识的卡，交给运行时判断

    binary = engine_binary(session)
    if target in supported_arches(session, binary):
        return

    build = (
        f"set -e; cd {remote.WORKDIR}; "
        f"curl -fsSL https://codeload.github.com/Niko1221/Strata/tar.gz/refs/tags/"
        f"{version} -o src.tgz; mkdir -p src; "
        f"tar -xzf src.tgz -C src --strip-components=1; "
        f"cmake -S src -B build -DCMAKE_BUILD_TYPE=Release "
        f"-DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_DSV41=ON "
        f"-DSTRATA_BUILD_TESTS=OFF "
        f"-DCMAKE_CUDA_ARCHITECTURES={target.replace('sm_', '')}; "
        f"cmake --build build --target strata-dsv41 -j 8; "
        f"echo ARCH_BUILD_DONE"
    )
    log = f"{remote.WORKDIR}/build-{version}.log"
    remote.run_background(session, build, log)
    remote.wait_for_marker(session, log, "ARCH_BUILD_DONE", timeout=3600)
