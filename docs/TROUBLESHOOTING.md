# 排障手册

下面每条都是真实遇到过的，不是设想。

---

## 1. `colab new` 反复要求授权

**现象**

```
Enter the authorization code:
To authorize colab-cli, visit this URL in any browser: ...
Aborted.
```

每次调用都要重新授权，钥匙串里查不到 `google-colab-cli` 条目。

**原因**：OAuth 授权码只能交互式输入，非 TTY 环境下 `input()` 直接读到 EOF。

**修法**：在真实终端里跑一次任意 `colab` 命令完成授权，之后 token 存进系统钥匙串：

```bash
colab sessions
```

如果钥匙串被锁（Linux 的 SecretService），改用 ADC：

```bash
gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
colab --auth=adc sessions
```

---

## 2. 申请 A100 卡住十几分钟没有输出

**现象**：`colab new --gpu A100` 停在 `Creating session...`，`colab sessions` 也看不到实例。

**原因**：分配请求可能长时间挂起，CLI 默认没有请求超时。

**修法**：给请求加超时并限制重试次数，让它快速失败而不是干等：

```bash
COLAB_CLI_REQUEST_TIMEOUT=35 \
COLAB_CLI_ASSIGN_RETRIES=1 \
COLAB_CLI_RETRY_BACKOFF=3 \
colab new --gpu A100 -s my-model
```

---

## 3. `HTTP 503` 分配失败

**现象**

```
Backend returned HTTP 503 while allocating A100.
```

**两种可能**，区分方法看账号是否第一次用 Colab：

- **首次使用**：需要先在浏览器打开 <https://colab.research.google.com/> 接受条款。
- **容量不足**：等一会儿重试，或换 accelerator（`A100` → `L4` → `T4`）。

`--high-mem`（80 GiB）比标准规格更难抢，失败率明显更高。

---

## 4. `Port 8080 is already in use`

**现象**

```
strata: Port 8080 is already in use by another program.
```

**原因**：Colab 运行时自己占了 8080。

**修法**：换端口，`--port 8081`。本项目默认就用 8081。

---

## 5. `no kernel image is available` / 架构缺失

**现象**：引擎启动即崩，或者用 `cuobjdump` 检查发现包里没有目标架构。

```bash
cuobjdump -lelf strata-dsv41     # 看 ELF cubin
cuobjdump -lptx strata-dsv41     # 看 PTX
```

实测 v0.2.13 的 CUDA13 包只有 `sm_86 / sm_89 / sm_120`，A100 的 `sm_80` 不在里面。

**修法**：从源码编译目标架构：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_DSV41=ON -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build --target strata-dsv41 -j 8
```

Colab 的 12 核机器上约 10 分钟。

---

## 6. `native_experts.txt does not match the model`

**现象**

```
strata generate: ArenaExpertSource: the pack's native_experts.txt does not match the model:
blk.0.ffn_gate_exps.weight ... starts at byte 994812192, the pack says 994197792
```

**原因**：换了量化档或社区改版权重，但引擎复用了按模型名缓存的旧包。专家张量偏移变了。

**修法**：用新权重重建包，别改缓存目录名糊过去：

```bash
cd /root/.local/share/strata/terminal/<版本>
./python/bin/python3 tools/iq_pack.py \
  --gguf /path/to/model-00001-of-00002.gguf \
  --compat-bf16 \
  --out /path/to/new-pack
```

然后把 `new-pack` 放到 `~/.local/share/strata/Strata-data/packs/<模型名>`。

> 依赖：`iq_pack.py` 需要 `gguf`、`numpy`、`regex`。
> 装到引擎自带的 Python 里：`./python/bin/python3 -m pip install gguf numpy regex`。

---

## 7. `Timeout waiting for output` 长任务被杀

**现象**

```
TimeoutError: Timeout waiting for output: no message from the kernel for 30s.
```

**原因**：下载 / 编译 / 模型加载期间没有输出，kernel 连接被判定静默。

**修法**：不要用长连接等结果，改成后台任务 + 日志哨兵：

```bash
nohup bash job.sh > job.log 2>&1 < /dev/null &
# 之后轮询
grep -q JOB_DONE job.log && tail -20 job.log
```

---

## 8. 大文件下载中断 / SHA 校验不过

**现象**：分片下载到一半 `RuntimeError`，或最后校验不一致。

**原因**：HF 的 Range 请求在并发较高时会偶发中断，重试也可能连续失败。

**修法**：分区间下载 + 单区间补传，最后统一校验：

```python
# 伪代码
for chunk in chunks(size, 2 << 30):
    retry(download_range, chunk, times=4)
# 主下载结束后，只补失败区间
for chunk in failed:
    repair(chunk)
assert sha256(file) == expected
```

---

## 9. 服务起来了，但本地 `curl` 连不上

**检查顺序**

```bash
# 1. 实例内是否活着
colab ssh -s <name> -- 'curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8081/v1/models'

# 2. 本地是否有监听
lsof -nP -iTCP:8081 -sTCP:LISTEN

# 3. 隧道是否真的转发到对的端口
ssh -N -L 8081:127.0.0.1:8081 \
  -o "ProxyCommand=colab ssh --proxy-mode -s <name>" \
  -o ExitOnForwardFailure=yes \
  root@colab-runtime
```

**常见坑**：`colab ssh -s name -- -N -L ...` 这种写法不行——`colab ssh` 的 `--` 后面是
要执行的命令，`-N` 会被当成命令名报 `command not found`。必须用 `ProxyCommand` 形式。

---

## 10. 实例闲置也在烧额度

**现象**：什么都没干，计算单元还在掉。

**原因**：Colab 实例只要没释放就一直计费，跟有没有请求无关。

**修法**：

```bash
colab stop -s <name>      # 或 cpl down
colab sessions            # 确认列表为空
```

---

## 11. 模型能跑但只有 1–2 tok/s

**现象**：生成速度极慢，日志里大量磁盘读。

```
decode reads from the disk: 211.1 MB a token
store: 85.4% of the CPU lane's experts were in RAM ...
```

**原因**：模型太大，专家权重放不进显存，每个 token 都要从盘上读。

**修法**：换小一档的模型。40 GiB 卡上 66 GB 的 Qwen 有 120+ tok/s，
231 GB 的 DeepSeek 只有 1.5 tok/s——**这不是配置问题，是物理问题**。

---

## 12. 后台任务启动了，但 `ssh` 一直不返回

**现象**：`nohup cmd &` 明明加了 `&`，`colab ssh` 还是挂住，最后被本地超时打断。

**原因**：后台进程仍挂在继承来的通道上，ssh 会等到它跑完才关闭。

**修法**：用 `setsid` 把它放进独立会话：

```bash
setsid bash -c 'long job' > job.log 2>&1 < /dev/null & echo LAUNCHED
```

实测从"挂满 120 秒超时"变成 **0.8 秒返回**。

---

## 13. `unknown argument: --port`

**现象**

```
unknown argument: --port
strata generate --pack DIR --tokens "1,2,3" [options]
```

**原因**：引擎二进制本身不监听端口，8081 是 `strata launch` 的服务层提供的。
直接调 `strata --serve --port 8081` 一定失败。

**修法**：走启动器：

```bash
strata launch --model-path /content/cpl/weights --model q2_0 \
  --context 1048576 --port 8081 --access local --yes --no-tui
```

注意启动器会复用 `Strata-Data/packs/<模型名>` 下的包，换过权重时要先覆盖那份包。

---

## 14. 磁盘预检误报"不够"

**现象**：权重已经下完 62 GB，重跑仍然报 `磁盘不够：要 66.4 GB，只剩 68 GB`。

**原因**：预检按总量算，没扣掉已经存在的文件。断点续传场景下这是错的。

**修法**：只统计"缺失字节数"：

```python
missing = sum(size - min(have, size) for name, size in files if have != size)
```

缺额为 0 就直接跳过下载，不重下也不报错。

---

## 15. `cpl logs` 看到的是上一次失败的日志

**现象**：服务明明跑着，`cpl logs` 却打出一大段参数帮助文本。

**原因**：日志命令写死了 `engine.log`，而那个文件是早期手工调引擎失败时留下的；
真正在写的是启动器输出的 `serve.log`，引擎内部日志则在 `~/.local/state/strata/launch/`。

**修法**：按来源解析路径，默认看服务日志：

```bash
cpl logs                     # 服务启动日志
cpl logs -s engine           # 引擎内部：吞吐、专家缓存命中率
cpl logs -s download         # 下载
cpl logs -f                  # 持续刷新
```

---

## 16. `cpl status` 说 failed，但服务明明是好的

**现象**：接口能正常返回，`cpl status` 却显示 `failed · 等待 serve: 超时`。

**原因**：早期一次 `cpl up` 在后台没退出，30 分钟后超时，把已经成功的状态覆盖成失败。
两个进程同时写同一个 `state.json`，后写的赢。

**修法**：

- 部署期加文件锁（`fcntl.flock`），第二个 `cpl up` 直接报"另一个 cpl 正在部署"。
- 落盘前检查 `owner_pid`，已经写成 `ready`/`stopped` 的状态不被别的进程覆盖。

状态被写坏时，按实际服务校正即可：

```bash
curl -s http://127.0.0.1:8081/v1/models | jq '.data[0].id'
```

---

## 17. 换了预设，跑的却还是旧模型

**现象**：`cpl up -p qwen-uncensored` 全流程成功，但模型行为跟原版一模一样。

**原因**：所有预设的权重都下到同一个 `weights/` 目录，打包脚本用
`ls *.gguf | head -1` 挑第一个分片。字母序里 `...-Q2_0-...` 排在 `...-abliterated-...`
前面，于是"未审查版"打包的是原版权重。

**修法**：每个预设一个目录 `weights/<preset>/`，下载、校验、打包、启动全部指向它。
验证办法是看引擎启动行里的 `--native` 路径：

```bash
cpl logs -s engine | grep "engine started" | tail -1
```

路径里必须出现你要的那个预设的权重名。

---

## 18. `expert geometry is not whole blocks`

**现象**：按官方配方（`qwen4_split_gguf.py` → `iq_pack.py --compat-bf16`）打好包，引擎启动即退：

```
strata generate: native experts: expert geometry is not whole blocks
```

**原因**：那份 GGUF 的专家张量区域之间夹了别的张量，不是连续排布。
引擎按"区域连续"推算每个专家的步长，算出来不是整块，于是拒绝加载。
包本身是按文档做的，问题在文件布局。

**修法**：这类量化档改用 llama.cpp 后端。模型卡本身也把 llama.cpp 列为可运行方式。

---

## 19. `the provided PTX was compiled with an unsupported toolchain`

**现象**：llama.cpp 预编译包一加载模型就报这个 CUDA 错误。

**原因**：驱动版本低于预编译包用的 CUDA。Colab 的驱动是 **CUDA 13.0**，
而 llama.cpp 的 `cuda-13.5` 包用它编出来的 PTX 无法被 13.0 驱动 JIT。

**修法**：用 `cuda-12.8` 的包。并且**把安装目录带上 CUDA 版本**
（`llama-cuda12.8/`）——否则手动下过的 13.5 包会被 `installed()` 判定为已就绪而复用，
问题会以"改完代码还是老错误"的形式复现。

---

## 20. 预设选中的文件比预期多几百 GB

**现象**：`*AD-Q4_K_M*` 这种以 `*` 开头的匹配串，会把整个仓库的 GGUF 都算进下载量。

**原因**：用"取 `*` 之前的前缀"来筛选文件——前缀是空串，等于全选；
连带 `recompute-20261205/` 下的副本也进来了。

**修法**：用 `fnmatch` 做真正的通配；匹配串里不含 `/` 时只认顶层文件。

---

## 21. `pkill -f <模式>` 把自己的命令杀了

**现象**：一条 `colab ssh ... 'pkill -f llama-server; ...'` 发出去之后什么都没发生，
日志没生成，进程也没起。

**原因**：`pkill -f` 匹配的是**完整命令行**，而远程执行的那条 shell 命令行里
本身就含 `llama-server` 这个字符串 —— 它把自己杀了。

**修法**：让模式不匹配自身，常用写法是把其中一个字符放进方括号：

```bash
pkill -f "llama[-]server"
```

---

## 22. 新版终端拒绝 DeepSeek

**现象**：服务层一起来就退出：

```
[strata] this config runs a DeepSeek model (engine strata-dsv41).
This version of Strata no longer runs DeepSeek models, so the server stops here.
```

**原因**：v0.2.14 起 Strata 移除了 DeepSeek 支持，新版 `serve/server.py` 里
有一道主动拦截。引擎本身（v0.2.13 编译出来的 `strata-dsv41`）是好的，
是新版服务层不让它跑。

**修法**：服务层改用 v0.2.13 源码里的那份：

```bash
terminal/python/bin/python3 <src-v0.2.13>/serve/server.py \
  --engine strata --config cfg.json --port 8081
```

配置里的 `exe` 指向自己编译的 `strata-dsv41` 即可。

---

## 23. DSV41 的开关和 Qwen 引擎不是一套

**现象**：服务起不来，引擎只打印一大段用法，第一行是：

```
unknown option --expert-cache
```

**原因**：两个引擎的参数集不同。Qwen 引擎有 `--expert-cache auto` / `--prefill auto`，
DSV41 没有；DSV41 用的是 `--expert-profile` / `--prefill-chunk` / `--ssd-cache`。
多传一个不存在的开关，整条命令就被拒。

**修法**：DSV41 只留实测存在的开关：

```json
["--pack", "<pack>", "--serve", "--max-context", "1048576", "--dspark", "auto"]
```

排错办法是看引擎日志的前几行——`unknown option X` 会直接点名。

---

## 24. v0.2.13 装不上：feed 被拒

**现象**

```
strata: this update source is older than the one already accepted on this computer
(its sequence is 124, the accepted one is 154; refusing a replayed feed).
```

**原因**：这台机器上装过更新的版本，安装器记住的 feed 序号更高，默认拒绝回退。

**修法**：两条路——
① 按提示删掉 `~/.local/share/strata/components/.updates/state.json`；
② 更好：**根本不用降级装终端**。编译和转包只需要 v0.2.13 的**源码**
（`tools/dsv41/` 和 `serve/` 都在源码里），拉 tar 包解压即可。

---

## 25. 加了投机解码反而更慢

**现象**：下载了 8 GB 的 DSpark 草稿模型、打进包里，速度没有提升。

**原因**：引擎在启动时就判断过并拒绝加载，日志里写得很直白：

```
ds4: DSpark not loaded: the routed experts (115 GB) are far more than the GPU holds (41 GB),
where its verify rounds read 3.3x a token's bytes and gain nothing (--dspark on loads it anyway)
```

投机解码靠"草稿 + 批量验证"省时间，但验证轮要按 3.3 倍读盘。
当模型是**磁盘瓶颈**（专家放不进显存）时，多读的字节吃掉了省下的时间，
净收益为负——所以 `--dspark auto` 不加载它。`--dspark on` 能强制加载，但会更慢。

**结论**：这不是故障，是正确判断。草稿模型只在专家能驻留显存时才值得用
（例如 80 GiB 卡）。排错时先看引擎日志里的这一行，别急着怀疑配置。

---

## 26. `cpl status` 报出一个不存在的会话

**现象**：明明已经释放了所有实例，`cpl status` 还列出一个叫 `colab` 的会话：

```
未运行（上次预设：deepseek-max）
  会话 colab
```

**原因**：`colab sessions` 没有实例时会输出 `[colab] No active sessions found on server.`。
解析器把"以 `[` 开头、包含 `]`"当成会话行，于是把 CLI 自己的提示前缀当成了会话名。

**修法**：跳过 `[colab]` 这一种前缀。解析逻辑拆成了纯函数 `parse_sessions()`，
配了三个测试覆盖（空列表、真实会话、提示与真实会话混排）。

---

## 27. seppia：`tensor per_layer_token_embd.weight has unsupported ggml_type 3`

**现象**：用 seppia 加载 AtomicChat 的 `AD-IQ4_XS` 权重，启动即失败：

```
seppia bench: gguf ...-00002-of-00002.gguf:
  tensor per_layer_token_embd.weight has unsupported ggml_type 3
```

**原因**：ggml type 3 是 **Q4_1**。这个仓库把 Qwen4 的 n-gram 表
（`per_layer_token_embd`，第二分片）存成了 Q4_1，而 seppia 的 PLE 加载器只认
部分类型。同仓库的 `AD-Q4_K_M` 和 unsloth 的 `UD-IQ4_XS` 用的类型可以读。

**修法**：换量化档。要在 seppia 上跑未审查版，目前只能用 `AD-Q4_K_M`。

---

## 28. seppia 在 40 GiB 卡上速度随上下文骤降

**现象**：同一个未审查模型，8K 上下文 181 tok/s，64K 只剩 113 tok/s，TTFT 从 178 ms 涨到 323 ms。

**原因**：38.6 GB 权重已经吃掉大部分显存，KV 再大就挤不下。日志里能看到：

```
[strata:perf:warn] tier_lru_evict(x11: host KV parking evicted LRU conversation)
```

**修法**：把上下文调到和显存匹配的量级。`qwen4-uncensored` 预设已按实测把默认值
从 262,144 改成 32,768。要更大上下文，换更小的量化档（如 `UD-IQ4_XS` 31 GB）。
