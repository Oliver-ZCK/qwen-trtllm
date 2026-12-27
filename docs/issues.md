# 关键技术问题与解决

面向读者：快速理解本项目遇到的深层技术问题与排查思路。
操作类问题（缺包、路径、工具链版本）见 [REPRO.md](../REPRO.md) 速查表。

每条按 **现象 → 根因 → 解法 → 工程启示** 组织。

---

## 1. 16GB 显存无法运行 BF16 7B——KV cache 预算公式

**现象**：加载 Qwen2.5-7B（BF16）时报
`AssertionError: Impossible to fit in any sequence in kvCache`。
六种配置（默认 / 砍上下文 / KV 池比例 5%→95% 扫描）全部失败。

**根因**：KV cache 预分配池的预算公式为

```
池预算 = free_gpu_memory_fraction × 总显存 − 已占用显存
```

BF16 权重 14.2GB 加载后仅剩 ~700MB。而单序列 KV 需求随上下文线性增长：

```
每 token KV = 2(K+V) × 层数(28) × KV头(4) × 头维(128) × 2B ≈ 57KB/token
默认 32K 上下文 → 单序列 1.87GB ≫ 剩余显存
```

**解法**：FP8 量化（权重 8.2GB），剩余 ~8GB，问题消失。

**工程启示**：
- 消费级显卡部署 7B 级模型，**量化是运行前提而非优化手段**
- 显存预算算术（权重 + 激活 + KV 池 + 上下文开销）应成为部署工程师的肌肉记忆
- 证据链价值：六次实验每次排除一个假设，最终定位为结构性资源约束而非配置错误

---

## 2. TRT-LLM 1.x 架构转向：PyTorch-first，无引擎编译

**现象**：按 0.x 教程寻找 `trtllm-build` 命令，不存在。

**根因**：TRT-LLM 1.x 转向 PyTorch-first 架构——模型直接从 HF checkpoint 目录
运行，优化在运行时完成（torch.compile + JIT kernel），引擎编译退居 legacy 路径。

**解法**：直接 `trtllm-serve serve <HF目录>` 或 llmapi Python API 加载。

**工程启示**：大版本升级会改变工作流范式。网上教程存在版本滞后，
以实装版本的 CLI（`--help`）和自带示例为准，并锁定版本记录。

---

## 3. wheel ABI 约束与 NVIDIA 双源分发结构

**现象**：Python 3.14 环境装 tensorrt-llm 报 `Didn't find wheel`；装完 import 失败。

**根因**：①TRT-LLM 轮子含针对特定 CPython 版本编译的二进制（cp310/cp312），
ABI 不匹配无法使用——**venv 只隔离包，不更换解释器**，需要 conda 安装
Python 3.12 本体；②PyPI 上的 tensorrt-llm 是占位包，真身托管在
pypi.nvidia.com（NVIDIA 双源分发结构）。

**解法**：conda 建 Python 3.12 + `--extra-index-url https://pypi.nvidia.com/`。

**工程启示**：wheel 是编译产物，"支持哪个 Python 版本"由上游构建矩阵决定；
NVIDIA 系包的"PyPI 占位 + nvidia 源真身"是常见分发模式。

---

## 4. flashinfer JIT 编译的工具链完整性

**现象**：`import tensorrt_llm` 通过，但首次 `generate()` 时 flashinfer
现场 JIT 编译采样 kernel，依次缺 ninja、nvcc、CUDA 头文件（cuda_runtime.h、
curand.h）、驱动库（libcuda），五连失败。

**根因分析**：torch 后端的推理 kernel 是运行时编译的，编译链每一环都有
独立来源：ninja（pip）、nvcc 完整版（pip 包只含 ptxas，需 conda NVIDIA 频道
的 cuda-nvcc 并解决其对 gcc 的依赖）、CUDA 头文件（运行库轮子不带）、
libcuda（WSL 场景由 Windows 驱动直通层 `/usr/lib/wsl/lib/` 提供）。

**解法**：nvcc 装入独立 conda 环境（与主环境隔离，避免求解器冲突），
通过符号链接"窗口"目录暴露给 CUDA_HOME；驱动库单独链接。
已固化为一键脚本 `scripts/setup/build_toolchain.sh`。

**工程启示**：**环境验证通过（import OK）≠ 推理可用**。JIT 编译型框架的
首次真实推理才会暴露完整工具链需求——部署验收必须包含一次端到端真实推理。

---

## 5. 系统库与 Python 包的分层边界

**现象**：`import tensorrt_llm` 报 `cannot load MPI library`。

**根因**：TRT-LLM 架构自带多卡并行（MPI 通信层），pip 的 mpi4py 是编译产物，
MPI 运行库本体是系统 C 库，pip 无法提供。

**解法**：`apt install libopenmpi-dev openmpi-bin`。

**工程启示**：部署环境的依赖分布在三层——Python 包（pip）、解释器版本
（conda）、系统 C 库（apt）。排查依赖问题时先定位"它住在哪一层"。

---

## 6. 量化格式 × runtime 兼容性矩阵（实测）

**现象**：INT8 SmoothQuant 量化 5 秒完成，却无法被任何 runtime 加载；
INT8 weight-only 在 TRT-LLM 是甜点档，vLLM 却拒绝加载。

**根因**：不同 runtime 对量化格式的支持列表独立演化：
- INT8-SQ（SmoothQuant）：TRT-LLM torch 后端 `unsupported quant mode: [14]`，
  vLLM ModelOpt loader 白名单外——SQ 是 legacy C++ 引擎格式，torch-native
  生态已抛弃
- INT8 weight-only：TRT-LLM ✅，vLLM 的 ModelOpt loader 白名单中
  `INT8_PB_WO` 与 ModelOpt `INT8_WEIGHT_ONLY` 导出**命名相似但格式不对应**

**实测矩阵**（同一套 ModelOpt 导出产物）：

| 格式 | TRT-LLM 1.3.0 torch | vLLM 0.36.0 | FP8 档速度对比 |
|---|---|---|---|
| FP8 | ✅ 63.8/59.4 tok/s | ✅ | TRT-LLM 63.8 vs **vLLM 70.1**（vLLM 快 ~10%） |
| INT8-WO | ✅ 71.0 tok/s | ❌ | — |
| W4A16 AWQ | ✅ 109.5 tok/s | ❌（白名单外） | — |
| INT8-SQ | ❌ | ❌ | — |

**工程启示**：能量化 ≠ 能部署 ≠ 能被目标 runtime 加载——三个独立问题。
量化格式的选型必须查目标 runtime 的兼容列表并实测——本项目中三次加载
拒绝全部在部署阶段才暴露。附加发现：FP8 档 vLLM 反而快 ~10%，
"TRT-LLM 一定更快"的默认假设不成立，框架选型必须实测自己的模型与硬件。

---

## 7. TRT-LLM 引擎 PPL 系统性失真裁决——双独立测量通道

**现象**：量化档引擎口径 PPL（FP8 340.7 / INT8-WO 379.8 / W4A16 411.8）
相对 BF16 参照 7.459 退化 +4500~5400%，远超正常量化损失（+5~30%）。
四轮诊断留下两个候选解释（分布外损伤 / 引擎打分路径），未裁决。

**实验设计**：双通道交叉验证——同一模型文件、同一批文本（wikitext-2 test，
584 × 512-token 窗口）、同一公式（prompt_logprobs 累计 NLL），TRT-LLM 与
vLLM 各测一遍。vLLM 只能加载 FP8（ModelOpt 白名单）；计划中的 vLLM BF16
校准点因显存墙失败（util=1.0 仍无 KV 块余量——同一堵墙第三次被撞上：
transformers 靠无 KV 预分配挤进、TRT-LLM 六次配置全败、vLLM 初始化即拒），
裁决由三条独立证据完成。

**证据链**：
1. **框架矛盾**：同权重同文本同公式，TRT-LLM 340.7 vs vLLM 10.21——
   33× 差异必有一方失真
2. **生成证伪**：FP8 模型实测 63.8 tok/s 连贯输出；真 PPL 340 的模型
   每步近似等概率乱选，输出必为乱码——340.7 被物理常识排除
3. **量级合理**：vLLM FP8 = 10.21，对 BF16 参照 +37%，落在 FP8 量化
   损伤正常区间（+10~40%）

**结论**：TRT-LLM 引擎 prompt_logprobs 打分路径存在系统性失真（30+ 倍
膨胀）。真实 FP8 PPL = 10.21（vs BF16 7.459 = +37%）。TRT-LLM 三档相对
排序（与量化强度单调一致）可能仍有效，绝对值不可采信。

**修复方案**：绝对 PPL 一律走 vLLM prompt_logprobs 通道（584 窗口 36 秒，
比 TRT-LLM 逐窗口 generate 快约一个量级）；TRT-LLM 通道仅用于相对对比。

**工程启示**：单一框架的内部指标无法自证正确——当指标与常识矛盾时，
用第二个独立实现做交叉验证是最快的裁决路径。**双框架部署的价值不止于
性能对比，还在于互为对方的验证器**。

### 7.1 机理定位（2026-12-27 深夜补充）：不是"系统性膨胀"，是"间歇性丢结果"

A1–A4 指纹实验（`scripts/ppl_mech_trt.py`，结果 `results/raw/ppl_mech_trt.json`，
vLLM 参照 `results/raw/ppl_mech_vllm.json`）：

| 实验 | 结果 | 结论 |
|---|---|---|
| A1：chunk0 第 1 次（新鲜引擎） | **PPL 7.813**，511 位置，lp 均值 −2.06 | **完全正常** |
| A2：chunk0 立即重复 | 0 个 logprob | 空返回 |
| A3：连续 20 窗口 | 17 正常（NLL 2.0–2.7）+ 2 膨胀（14.08/13.63）+ 1 空 | 失真间歇出现 |
| A4：第 22 次请求 | 0 个 logprob，耗时 0.02 s（正常窗口 1.3 s） | **forward 根本没跑** |
| vLLM 参照：同 chunk0 | **PPL 7.88**，511 位置 | 与 A1 仅差 1% |

三个更正与结论：

1. **打分精度无罪**：新鲜请求下 TRT-LLM 与 vLLM 打分一致（7.81 vs 7.88）——
   kernel 与数值路径没有问题；
2. **失真是间歇性的**：空返回（响应丢失，llmapi 层竞态，某些请求未执行
   forward）+ 少数窗口膨胀（疑似 KV 块复用残留，待定）——全量平均的
   340.7 是被异常窗口拉爆的产物；
3. **修复方案升级**：绝对 PPL 走 vLLM 通道不变；若必须用 TRT-LLM 打分，
   每请求校验 `len(pairs) == len(tokens) - 1`（空返回直接作废重试），
   且仅接受新鲜会话的单窗口请求。

**工程启示（补充）**：引擎指标的正确性要按"请求级"验证，不能按"实现级"
假设——同一个引擎，第 1 次请求和第 22 次请求的行为可以完全不同。
顺带的运维发现：`prompt_logprobs` 后处理需在全词表上做 log_softmax
（约 298 MiB 缓冲），KV 池 0.85 时一发打分即 OOM，且 llmapi 的等待线程
OOM 死亡后主线程永远阻塞（挂死 55 分钟不报错）——打分任务 KV 池应降至
0.6 并给外层加 timeout。

---

## 8. 口径错位——"复现了两次"验证的是口径自洽，不是口径正确

**现象**：阶梯表单流速度"INT8-WO 71.0 比 FP8 63.8 快 12%"，并被解释为
"W8A16 反量化内核路径效率更高"（phase_b 2.2）。2026-12-27 同口径复核
（长输出满额 128 tok）：**FP8 74.8 vs INT8-WO 72.5——FP8 反而快 ~3%**，
原结论与机理说明双双证伪。

**根因**：两个数字的输出长度不同。FP8 的 63.8/59.4 是短输出冒烟口径
（19 tok）：每请求固定开销 ~40ms（调度 + 后处理）在短输出上占比大，
decode 速度被系统性低估 ~15%；INT8-WO 的 71.0 是长输出口径。两个口径
各自内部"复现良好"（FP8 两次 ±7%、INT8-WO 复测 +2%），但跨口径比较
无意义。FP8 的 bench 75.1（Phase C）其实早已给出真实值——只是从未与
71.0 拉齐比较。

**复核数据**（同会话、同 prompt、长输出满额，2026-12-27）：

| 档位 | 记录值 | 同口径复核 | 判定 |
|---|---|---|---|
| FP8 | 63.8（短输出）/ 75.1（bench） | **74.8** | 与 bench 吻合（-0.4%），短输出口径低估确认 |
| INT8-WO | 71.0 | **72.5** | 复现（+2%） |
| AWQ | 109.5 | **111.2** | 复现（+1.5%） |

AWQ 的完美复现排除了机器整体漂移——差异来自口径而非环境。

**修正**：单流速度同口径排序为 FP8 74.8 > INT8-WO 72.5 >> BF16 36.5；
phase_c 4.3 的"单流反转、并发反超"叙事取消——**反量化税单流 -3%、
并发 -11%，FP8 全程占优，方向统一**；"INT8-WO 甜点档"依然成立，但
理由改为精度最高（MMLU 全量 70.36%）+ 速度与 FP8 相当 + 校准成本，
不再是"速度超 FP8"。

**同日第二案（框架对比）**：phase_c 4.4 的"单流 vLLM 快 ~10%（70.1 vs
63.8）"同病——TRT-LLM 的 63.8 是短输出冒烟。同口径长输出复核：
**TRT-LLM 74.8 vs vLLM 67.1（快 ~11%）**，与并发 +6.8% 方向统一，
"框架选型随场景反转"取消。两案同一根因：**TRT-LLM 当时只留下短输出
冒烟数字，而对照组（INT8-WO 71.0、vLLM 70.1）都是更长输出口径**。

**工程启示**：
- "测了两次、复现良好"只证明**该口径自洽**，不证明口径与比较目标对齐——
  固定开销被短输出放大时，同一引擎可呈现 15% 的系统性口径差；
- 跨数字比较前先对齐口径；同一引擎的多个速度数字（bench / 冒烟 / 长 / 短
  输出）并存时，引用任何一个都必须带口径标签；
- 复核优先级应给"**单次测量且参与结论对比**"的数字——本次抓漏的契机
  正是 INT8-WO 71.0 是全项目唯一无复测记录的关键速度。
