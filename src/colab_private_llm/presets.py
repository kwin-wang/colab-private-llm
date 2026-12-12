"""预设目录：把"选模型"这件事从用户手里拿走。

每条预设描述一次完整部署：要什么卡、下多少权重、用什么参数起服务。
纯数据，没有副作用，可以单独测试。
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class GpuTier:
    name: str            # colab --gpu 的取值
    vram_gib: int
    high_mem: bool = False
    note: str = ""


GPU_TIERS: dict[str, GpuTier] = {
    "T4": GpuTier("T4", 16, note="免费档，只够跑小模型"),
    "L4": GpuTier("L4", 24),
    "G4": GpuTier("G4", 24),
    "A100": GpuTier("A100", 40, note="性价比首选"),
    "A100-80": GpuTier("A100", 80, high_mem=True, note="需要 Pro+，抢不到是常态"),
}


@dataclass(frozen=True)
class Preset:
    name: str
    description: str
    repo: str                    # Hugging Face 仓库
    include: str                 # HF 文件匹配串
    weights_gb: float            # 权重总量
    gpu: str                     # GPU_TIERS 的键
    context: int = 1_048_576
    remote_port: int = 8081
    need_repack: bool = False    # 社区改版权重需要重建包
    expected_tps: str = "未实测"
    review: str = "原版"
    # 启动器按模型名索引包和预设，不同家族必须分开
    model_key: str = "q2_0"
    # 引擎版本要按模型挑：v0.2.13 是最后一个能跑 DeepSeek 的，Qwen4 需要新版
    engine_version: str = "v0.2.13"
    # 运行时：strata 能跑的就用 strata；它的原生专家路径不认的量化档走 llama.cpp
    backend: str = "strata"
    # llama.cpp 后端的别名，给客户端一个稳定的模型 id
    alias: str = ""
    # 额外的下载源：(仓库, 匹配串)。DeepSeek 的 Engram 表在另一个仓库里
    extra: tuple[tuple[str, str], ...] = ()

    def total_disk_gb(self) -> float:
        """权重 + 原生包 + 日志余量。包约占权重的 2%，另留 5 GB 缓冲。"""
        return round(self.weights_gb * 1.02 + 5, 1)

    def fits(self, tier: GpuTier) -> bool:
        return tier.vram_gib >= _min_vram(self)


def _min_vram(preset: "Preset") -> int:
    """能"跑得动"的最低显存：至少要把 dense 部分和一部分专家放进卡里。"""
    return {
        "qwen-fast": 24,
        "qwen-uncensored": 24,
        "qwen-quality": 32,
        "deepseek-max": 80,
        "qwen4-uncensored": 24,
        "qwen4-quality": 32,
    }.get(preset.name, 24)


PRESETS: dict[str, Preset] = {
    "qwen-fast": Preset(
        name="qwen-fast",
        description="Qwen3.8-Flash-Next Q2_0，40 GiB 卡上的默认选择",
        repo="ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
        include="Q2_0/*",
        weights_gb=66.4,
        gpu="A100",
        expected_tps="116-147 tok/s",
    ),
    "qwen-uncensored": Preset(
        name="qwen-uncensored",
        description="SC117 abliterated Q2_0，去掉拒答方向，速度几乎无损",
        repo="SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF",
        include="Q2_0/*",
        weights_gb=66.8,
        gpu="A100",
        need_repack=True,
        expected_tps="110-147 tok/s",
        review="abliterated（无内置护栏）",
    ),
    "qwen-quality": Preset(
        name="qwen-quality",
        description="Qwen3.8-Flash-Next IQ3_XXS，质量更好但更吃显存",
        repo="ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
        include="IQ3_XXS/*",
        weights_gb=75.8,
        gpu="A100-80",
        expected_tps="未实测",
    ),
    "qwen4-uncensored": Preset(
        name="qwen4-uncensored",
        description="Qwen4-35B-A3B Uncensored Q4_K_M，35B 总参 / 3B 激活，40 GiB 卡跑得轻松",
        repo="AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
        include="*AD-Q4_K_M*",
        weights_gb=38.6,
        gpu="A100",
        backend="llama",
        alias="qwen4-35b-a3b-uncensored",
        # 实测：38.6 GB 权重在 40 GiB 卡上，上下文越大 KV 越挤显存。
        # seppia 后端下 8K→181 tok/s、64K→113 tok/s，所以默认给 32K。
        context=32_768,
        expected_tps="98 tok/s（llama）/ 181 tok/s（seppia@32K）",
        review="abliterated（无内置护栏）",
    ),
    "qwen4-quality": Preset(
        name="qwen4-quality",
        description="Qwen4-35B-A3B Uncensored Q6_K，质量更高，需要 80 GiB 卡",
        repo="AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
        include="*AD-Q6_K-*",
        weights_gb=54.1,
        gpu="A100-80",
        backend="llama",
        alias="qwen4-35b-a3b-uncensored-q6",
        context=262_144,
        expected_tps="未实测",
        review="abliterated（无内置护栏）",
    ),
    "deepseek-max": Preset(
        name="deepseek-max",
        description="DeepSeek V4.1 Flash Uncensored IQ1_M，763B 参数 / 16B 激活，1M 上下文；40 GiB 上能跑但很慢",
        repo="AtomicChat/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-GGUF",
        include="*IQ1_M-*",
        # Engram 表（约 111 GB）由 ISTA-DASLab 单独发布，两种权重共用同一份
        extra=(
            ("ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF", "*Engram*"),
            # Engram 的哈希参数只在 unsloth 的首片里，转包时要用（5.8 MB）
            ("unsloth/DeepSeek-V4.1-Flash-1017-GGUF", "UD-Q8_K_XL/*00001*"),
            # DSpark 草稿模型（8 GB）：没有它投机解码是关的，实测只有约 1/2 的速度
            ("unsloth/DeepSeek-V4.1-Flash-1017-GGUF", "*dspark*Q8_0.gguf"),
        ),
        weights_gb=240.0,
        gpu="A100-80",
        backend="dsv41",
        context=1_048_576,
        expected_tps="1.5 tok/s @40G（读盘瓶颈）",
        review="uncensored",
    ),
}


def get(name: str) -> Preset:
    try:
        return PRESETS[name]
    except KeyError:
        raise SystemExit(
            f"未知预设 {name!r}。可选：{', '.join(PRESETS)}"
        ) from None


def recommend(tier: GpuTier) -> list[Preset]:
    """按显存给出可用预设，快的排前面。"""
    return sorted(
        (p for p in PRESETS.values() if p.fits(tier)),
        key=lambda p: p.weights_gb,
    )
