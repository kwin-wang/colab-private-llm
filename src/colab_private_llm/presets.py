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
    "deepseek-max": Preset(
        name="deepseek-max",
        description="DeepSeek V4.1 Flash IQ1_M，763B 参数；40 GiB 卡上极慢，仅作对照",
        repo="AtomicChat/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-GGUF",
        include="*IQ1_M*",
        weights_gb=231.0,
        gpu="A100-80",
        expected_tps="1.5 tok/s @40G",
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
