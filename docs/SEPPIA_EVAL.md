# seppia 在 A100 上的实测评估

日期：2026-12-12 · 环境：Colab A100-SXM4-40GB（sm_80）· CUDA 13.0 · seppia v0.6.4

## 结论

**能编译、能跑、明显更快。** 上游没有 sm_80 预设，但**零源码改动**就能编出来，
跑起来没有功能问题。

## 编译

```bash
cmake -B build/sm80 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=80 -G Ninja
cmake --build build/sm80 -j 8
```

- 产物只含 `sm_80` cubin，143 MB
- 全程只有 `ptxas` 的 local-memory 警告，无错误
- 需要 `ninja-build`（Colab 镜像默认没装）
- `l2_hints` 在 CUDA 13.0 下构建期报"needs 13.4+"，运行期 `doctor` 又显示 `on`

## 吞吐（Qwen4-35B-A3B UD-IQ4_XS，llm-serving-bench v3.3，60 prompts）

| 配置 | all short+code | math | qa |
|---|---:|---:|---:|
| 纯解码（`--drafter none`） | **195.8 tok/s** | 197.8 | 195.5 |
| 默认（MTP 草稿） | **305.6 tok/s** | 396.6 | 275.1 |

TTFT 中位数 45 ms。

## 同条件对照（同一份权重、同一台卡、同一组提示）

权重 `unsloth Qwen4-35B-A3B UD-IQ4_XS`（31 GB），A100 40GB，32K 上下文，
4 条中文提示、各生成 128 token、温度 0、先热身 4 轮：

| 引擎 | 每次 | 中位 |
|---|---|---:|
| **llama.cpp**（`-ngl 99 -fa on --jinja`） | 67.5 / 68.7 / 73.5 / 75.5 | **73.5 tok/s** |
| **seppia**（`--quant kv=seal2 --embed-host`，MTP 草稿默认开） | 245.9 / 242.9 / 253.2 / 283.7 | **253.2 tok/s** |

**3.4 倍。**

口径说明：llama.cpp 取的是它自报的 `timings.predicted_per_second`（纯解码）；
seppia 取的是墙钟时间（含 HTTP 与预填充），所以这个倍数偏保守。

另外 seppia 自带的 60-prompt 基准在同一权重上是：纯解码 195.8、开 MTP 305.6
（64K 上下文）。按纯解码算，对 llama.cpp 的倍数是 **2.7×**。

## 对照：同一张 A100 上的 llama.cpp（不同权重，仅供参考）

| 引擎 | 量化 | 草稿 | 解码 |
|---|---|---|---:|
| llama.cpp | Q4_K_M 38.6 GB | 无（用不了 Qwen4 的 MTP 块） | 98 tok/s |
| seppia | UD-IQ4_XS 31 GB | 无 | **195.8 tok/s（2.0×）** |
| seppia | UD-IQ4_XS 31 GB | MTP | **305.6 tok/s（3.1×）** |

**注意**：两者量化档不同（Q4_K_M vs UD-IQ4_XS），不是严格同权重对比。
UD-IQ4_XS 更小，llama.cpp 换过去可能会快一些，所以 2.0× 应视为上限附近。

## 上下文：它确实做得到

`--quant kv=seal2 --ctx 1048576`，A100 上：

- `/v1/models` 报告 `max_model_len: 1048576`
- **显存只占 20.5 GB**（llama.cpp 在 512K 就要 37.4 GB，1M 直接 OOM）
- 加载 9.7 秒

检索实测（口令藏在中段）：

| 提示长度 | 耗时 | 预填充速度 | 结果 |
|---:|---:|---:|---|
| 89,154 token | 10.2 s | 8,764 tok/s | 命中 |
| 447,101 token | 56.6 s | 7,898 tok/s | 命中 |

对照同机 DeepSeek（dsv41）的 21 tok/s 预填充：89K 要约 70 分钟。
**这里是 10 秒。**

## 代价与风险

| 项 | 说明 |
|---|---|
| **许可证** | BUSL-1.1，非开源。个人/年收入 <100 万美元免费；**提供托管 API 需商业授权**。与本项目的 MIT 不兼容，只能作为外部可选后端 |
| **上游支持** | 官方只发 `sm_86/89/120/121`，A100 不在支持列表。我们是自己编的，出问题上游不认 |
| **成熟度** | 作者自标 "super early beta"，明说会有破坏性 CLI 变更 |
| **测量** | 以上是单次运行，不是多次中位数 |
| **商用** | 若把本项目做成服务，seppia 部分要单独授权 |

## 未审查版（AtomicChat）的兼容性

用户关心的那个 Uncensored 仓库，实测结果分三档：

| 权重 | 结果 |
|---|---|
| `AD-Q4_K_M`（38.6 GB） | ✅ 能跑，但慢一些（见下） |
| `AD-IQ4_XS`（35.4 GB） | ❌ **不支持** |
| unsloth `UD-IQ4_XS`（31 GB，非未审查） | ✅ 最快 |

**`AD-IQ4_XS` 失败的原因很具体：**

```
seppia bench: gguf ...-00002-of-00002.gguf:
  tensor per_layer_token_embd.weight has unsupported ggml_type 3
```

AtomicChat 把 n-gram 表（`per_layer_token_embd`）存成 **Q4_1**（ggml type 3），
seppia 的 PLE 加载器不认这个类型。unsloth 和 AtomicChat 的 Q4_K_M 用的是别的类型，
所以能读。

**`AD-Q4_K_M` 的速度随上下文变化很大**（38.6 GB 权重在 40 GiB 卡上，KV 挤显存）：

| 上下文 | all short+code | TTFT 中位 |
|---:|---:|---:|
| 8,192 | **181.4 tok/s** | 178 ms |
| 32,768 | 约 217–247 tok/s（本地实测） | — |
| 65,536 | 113.5 tok/s | 323 ms |

64K 时日志出现 `tier_lru_evict(x11: host KV parking evicted LRU conversation)`，
说明显存已经吃紧到开始驱逐 KV。

因此 `qwen4-uncensored` 预设的默认上下文从 262,144 调到了 **32,768**。

**结论**：想要「未审查 + 最快」，目前没有现成组合——
未审查仓库里最快的可用档是 `AD-Q4_K_M`，速度约为未审查的 `UD-IQ4_XS` 的 60–70%。

## 建议

**值得作为可选后端接进来**，但不要设成默认：

- 它在本机的实际收益是 2–3 倍解码、预填充快两个数量级，这不是营销数字
- 但 BUSL 许可证意味着只能「用户自己选装」，不能随项目分发
- A100 属于未验证路径，需要保留回退

`cpl` 里可以加一个 `--backend seppia`，首次使用时提示许可证，失败自动回退到 llama。
