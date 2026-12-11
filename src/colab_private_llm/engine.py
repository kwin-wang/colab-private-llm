"""引擎（Strata）的安装与架构探测。

核心判断：发布包不一定覆盖你的卡。A100 要 sm_80，而部分发布包只有 86/89/120。
先探测，缺了才编译 —— 编译要 10 分钟，能省就省。
"""

from __future__ import annotations

import re

from . import remote

STRATA_VERSION = "v0.2.13"          # 最后一个支持 DeepSeek 的版本，也是 Qwen 路径稳定的版本
STRATA_FEED = f"https://github.com/Niko1221/Strata/releases/download/{STRATA_VERSION}"
ENGINE_ROOT = "/root/.local/share/strata/components/engine"

# 卡型 -> CUDA 计算能力，用于判断发布包是否覆盖
SM_BY_GPU = {
    "A100": "sm_80",
    "H100": "sm_90",
    "L4": "sm_89",
    "G4": "sm_89",
    "T4": "sm_75",
}


def install_script() -> str:
    return (
        f"cd {remote.WORKDIR} && "
        f"curl -fsSL {STRATA_FEED}/install.sh -o install.sh && "
        f"STRATA_FEED={STRATA_FEED} bash install.sh && "
        f"echo ENGINE_INSTALL_DONE"
    )


def install(session: str) -> str:
    """装 Terminal。已装过则秒返回。"""
    remote.run_background(session, install_script(), f"{remote.WORKDIR}/install.log")
    remote.wait_for_marker(
        session, f"{remote.WORKDIR}/install.log", "ENGINE_INSTALL_DONE", timeout=900
    )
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


def ensure_arch(session: str, gpu_name: str) -> None:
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
        f"{STRATA_VERSION} -o src.tgz; mkdir -p src; "
        f"tar -xzf src.tgz -C src --strip-components=1; "
        f"cmake -S src -B build -DCMAKE_BUILD_TYPE=Release "
        f"-DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_DSV41=ON "
        f"-DSTRATA_BUILD_TESTS=OFF "
        f"-DCMAKE_CUDA_ARCHITECTURES={target.replace('sm_', '')}; "
        f"cmake --build build --target strata-dsv41 -j 8; "
        f"echo ARCH_BUILD_DONE"
    )
    remote.run_background(session, build, f"{remote.WORKDIR}/build.log")
    remote.wait_for_marker(
        session, f"{remote.WORKDIR}/build.log", "ARCH_BUILD_DONE", timeout=3600
    )
