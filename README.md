# colab-private-llm

一条命令，把 Google Colab 变成你自己的私人模型服务器。

不用买显卡、不用配 CUDA、不用懂量化。跑 `cpl up`，几分钟后你本地就多了一个
`http://127.0.0.1:8081/v1` 的 OpenAI 兼容接口，接哪个客户端都行。

> 状态：设计 + 可运行骨架。核心流程按真实跑通的路径实现，细节见 [docs/DESIGN.md](docs/DESIGN.md)。

## 它解决什么问题

想在本地用私有模型，通常只有三条路，每条都硌脚：

| 路线 | 痛点 |
|---|---|
| 买显卡自己跑 | 一张能跑大 MoE 的卡动辄上万，还得自己编译推理引擎 |
| 用云 API | 不是私有，数据出网，长期按量付费 |
| 自己在 Colab 里手搓 | 要处理授权、显存规划、量化档选择、引擎编译、端口转发、断线重连……每步都能卡一天 |

`colab-private-llm` 把第三条路里所有脏活封装起来：**你只管说"我要多快、多私密"，剩下的它做。**

## 设计要点（都是踩过的坑换来的）

1. **按显存选模型，而不是按参数选。** 40 GiB 卡上跑 763B 的 DeepSeek 只有 1.5 tok/s（权重读盘瓶颈），跑 125B 的 Qwen 有 120+ tok/s。工具内置按卡型匹配的预设表，默认就不会给你一个"能跑但没法用"的组合。
2. **推理引擎锁版本。** Strata 的发布包架构覆盖不全（A100 需要的 `sm_80` 在部分版本里缺失），工具会先探测二进制里的 `sm_XX`，缺了就自动源码编译。
3. **权重与包分离。** 引擎的包缓存按模型名索引，换 abliterated 权重后偏移对不上。工具会校验 `native_experts.txt` 并自动重建包，而不是让你对着报错猜。
4. **端口默认避开 8080。** Colab 自己的服务占了 8080，工具默认用 8081。
5. **长任务全部后台化。** Colab 的 kernel 连接会静默超时，所有下载/编译/加载都走 `nohup + 日志轮询`，不依赖长连接。
6. **下载可续、可校验、可修复。** 大文件走 Range 分片，校验大小与 SHA-256，失败分片单独补，而不是整包重下。
7. **显式成本控制。** Colab 实例闲置照样烧计算单元，`cpl up` 会打印预计消耗，`cpl down` 一定释放，还有可选的空闲自动关停。

## 快速开始

```bash
# 0. 前置：Colab CLI 已登录（cpl 会检查并提示）
uv tool install google-colab-cli
colab sessions            # 首次会走一次 Google 授权

# 1. 装
uv tool install git+https://github.com/kwin-wang/colab-private-llm

# 2. 看方案（不花钱、不建实例）
cpl plan --preset qwen-fast

# 3. 起
cpl up --preset qwen-fast

# 4. 用
curl http://127.0.0.1:8081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-flash-next-q2_0","messages":[{"role":"user","content":"你好"}]}'

# 5. 收工（务必）
cpl down
```

## 命令

| 命令 | 作用 |
|---|---|
| `cpl plan` | 打印将要做什么：选哪张卡、下多少 GB、预计速度、花多少计算单元。不创建实例 |
| `cpl up` | 申请实例 → 装引擎 → 下权重 → 建包 → 起服务 → 建本地隧道 → 冒烟测试 |
| `cpl status` | 实例、服务、隧道、模型、显存占用 |
| `cpl down` | 停服务、释放实例、关隧道 |
| `cpl logs` | 跟随远端引擎日志 |
| `cpl bench` | 跑一轮首字延迟 / 生成速度 / 长文检索 |
| `cpl presets` | 列出预设和它们需要的显存 |

## 预设

| 预设 | 模型 | 权重 | 推荐卡 | 实测 |
|---|---|---:|---|---|
| `qwen-fast` | Qwen3.8-Flash-Next `Q2_0` | 66.4 GB | A100 40G | 116–147 tok/s |
| `qwen-uncensored` | SC117 abliterated `Q2_0` | 66.8 GB | A100 40G | 110–147 tok/s |
| `qwen4-uncensored` | Qwen4-35B-A3B Uncensored `Q4_K_M` | 38.6 GB | A100 40G | 49–98 tok/s，512K 上下文 |
| `qwen4-quality` | Qwen4-35B-A3B Uncensored `Q6_K` | 54.1 GB | A100 80G | 未实测 |
| `qwen-quality` | Qwen3.8-Flash-Next `IQ3_XXS` | 75.8 GB | A100 80G | 未实测 |
| `deepseek-max` | DeepSeek V4.1 Flash Uncensored `IQ1_M` | 240 GB | A100 80G | 2–11 tok/s（看缓存热度），1M 上下文 |

速度是 40 GiB A100、短提示、无思考模式下的实测值。

预设分三个运行时：`strata`（Qwen 主路径）、`llama`（Strata 原生专家路径不认的量化档）、
`dsv41`（DeepSeek 专用引擎，发布包不含 A100 的 sm_80，需源码编译）。
`cpl plan` 会把运行时打出来。`cpl up --backend seppia` 可以切到第三方引擎
（[实测快 2–3 倍，1M 上下文只占 20 GB](docs/SEPPIA_EVAL.md)，但许可证是 BUSL-1.1，
不随本项目分发）。

`deepseek-max` 是唯一不进推荐列表的预设：它**能跑**，但在 40 GiB 卡上预填充只有约
21 tok/s（专家权重从磁盘读），100K 上下文的提示要等一个多小时。要它就用
`cpl up -p deepseek-max` 显式指定。

## 兼容的客户端

服务是标准 OpenAI 格式，`base_url` 填 `http://127.0.0.1:8081/v1`，不需要 API key：

- OpenAI Python / Node SDK
- Continue、Cline、opencode 等编码助手
- Open WebUI、LobeChat 等前端
- `examples/` 里有现成配置

## 边界与不承诺

- **不是无限免费。** Colab 的 GPU 额度按账号订阅走，工具只负责把每次调用的性价比做到最高，不绕过配额。
- **会话不是永久的。** Colab 会回收实例，工具支持 `cpl up` 幂等重建，但别把它当生产服务。
- **合规自担。** 预设里包含 uncensored 变体，仅供本地研究；对外的服务请自行加审核层。

## 文档

- [设计方案](docs/DESIGN.md) — 架构、选型依据、失败模式与对策
- [排障手册](docs/TROUBLESHOOTING.md) — 真实遇到过的报错和修法

## License

MIT
