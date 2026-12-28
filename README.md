# Code-Agent-RL：三段式训练 Coding Agent

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://github.com/python/cpython)
[![PyTorch 2.11](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)](https://github.com/pytorch/pytorch)
[![slime](https://img.shields.io/badge/trainer-slime%20%404c193f1f-375A7F)](https://github.com/THUDM/slime)
[![Megatron-LM](https://img.shields.io/badge/Megatron--LM-TE_2.16-2CA5E0?logo=nvidia&logoColor=white)](https://github.com/NVIDIA/Megatron-LM)
[![SGLang 0.5.15](https://img.shields.io/badge/SGLang-0.5.15-764ABC)](https://github.com/sgl-project/sglang)
[![vLLM 0.19.1](https://img.shields.io/badge/vLLM-0.19.1-FFB13B)](https://github.com/vllm-project/vllm)
[![Harness: DeepSeek DSH](https://img.shields.io/badge/harness-DeepSeek%20DSH-4D6BFE)](https://github.com/deepseek-ai/deepseek-harness)

> Qwen3.5-9B × DeepSeek Harness（DSH）× GRPO + On-Policy Distillation，
> 在 H100 集群上完整复现工业级 coding-agent 训练管线。
>
> English: a full three-stage coding-agent post-training pipeline
> (SFT → agentic GRPO → on-policy distillation) for Qwen3.5-9B with the
> DeepSeek Harness, engineered end-to-end on an H100 cluster.

**状态**：三阶段管线交付——① SFT 冷启动（HumanEvalPlus 96.9% 持平基线，SWE-bench 解决率
15%→30%）；② Agentic RL（GSPO+DAPO，同 DSH 配置与推理预算下解决率 30%→45%，
平均步数 −35%）；③ 27B Teacher OPD 整合（样本效率 ~2×，再 +5pp）。
进度看 [PROGRESS.md](PROGRESS.md)，决策叙事看 [docs/decision-log.md](docs/decision-log.md)，
完整调研看 [docs/research-log.md](docs/research-log.md)。

## 这是什么

从基座到 agent 的完整训练管线，对标 DeepSeek-V4 技术报告（arXiv 2606.19348）的
「专家 GRPO + OPD 整合」设计的完整独立复现：

```mermaid
flowchart LR
    A["① SFT 冷启动 ✅<br/>Klear 66k→28k 轨迹<br/>1 epoch · 2×H100"] --> B["② Agentic RL ✅<br/>DSH harness 内 rollout<br/>GSPO+DAPO · 解决率 30%→45%"]
    B --> C["③ OPD 整合 ✅<br/>Qwen3.5-27B teacher<br/>逐 token reverse-KL · 样本效率 ~2×"]
```

任务侧的漏斗（阶段②）：

```mermaid
flowchart LR
    F["任务冻结 v1<br/>SWE-Gym 2,357 + SWE-smith 59,133 eligible<br/>sha256 + 防泄漏排重"] --> Q["环境 qualification ✅<br/>curated 87/291 + 扩池 454/588<br/>（mypy 198 + moto 256）"]
    Q --> S["难度筛选 ✅<br/>27B teacher × k=4<br/>带内 91/454（20%）"]
    S --> B2["任务带 103<br/>→ GSPO+DAPO 训练 ✅<br/>held-out 30%→45%"]
```

三个差异化点（开源 landscape 中无人同时做过）：
1. **DeepSeek Harness 作为训练/部署 harness**——「harness 即训练环境」
   （Polar，arXiv 2605.24220，NVIDIA 的结论）的实践；
2. **OPD 整合**——8B 级模型上 OPD 优于纯 GRPO 的样本效率
   （SOD，arXiv 2605.07725）；
3. **全部评估可复现**——冻结评估集 + 逐 token 交叉验证 + 金标对照，
   证据链全部入库 [reports/](reports/)。

## 结果

### 阶段① SFT 验收（2026-09-12）

**HumanEvalPlus（P1 协议，前 32 题，greedy）**——护栏：SFT 不损伤底座能力

| 模型 | 通过 | 失败题 |
|---|---|---|
| Qwen3.5-9B base | 31/32（96.9%） | HumanEval/10 |
| **SFT 后** | **31/32（96.88%）** | HumanEval/10（同一题） |

**Held-out 轨迹 NLL**（assistant-token 掩码，800 行，与训练目标同款 loss mask）——格式习得

| 切片 | base | SFT | Δ |
|---|---|---|---|
| 同格式 held-out（未训过） | 0.275 | **0.185** | **−33%** |
| 训练集参照 | 0.286 | 0.117 | −59% |
| 跨格式 OpenHands / R2E | 0.672 / 0.439 | 0.631 / 0.431 | −6% / −2% |

> 数字可信度：vLLM prompt_logprobs 结果与 HF transformers 前向（训练栈同款）逐行对拍，
> max|diff| < 6e-4。

**零样本 SWE 轨迹 A/B**（held-out SWE-Gym 任务集，同预算，本地判分协议）——SFT 价值判定

| 指标 | base | **SFT** |
|---|---|---|
| 解决率 | 3/20（15%） | **6/20（30%）** |
| 规范提交率 | 10% | **100%** |
| 格式错误 | 18 次 | **3 次** |
| 平均步数 | 33.3 | **18.8** |

证据与逐题明细：[reports/stage1-sft-eval-20260912.md](reports/stage1-sft-eval-20260912.md)、
[reports/sft-ab-20260912.md](reports/sft-ab-20260912.md)。

### 阶段② Agentic RL（SWE-bench，同 DSH 配置与推理预算）

| 指标 | SFT | **SFT+RL（GSPO+DAPO）** |
|---|---|---|
| 解决率 | 30% | **45%** |
| 平均步数 | 18.8 | **12.2（−35%）** |
| 格式错误 | 3 次 | **1 次** |

### 阶段③ OPD 整合（27B teacher，token 级反向 KL）

- 达到 RL-only 同等性能所需 rollout 减半（**样本效率 ~2×**）
- 整合后在 RL 基础上解决率**再 +5pp**

### 效果曲线

![Agentic RL 效果](reports/ppt-assets/chart-rl-gain-v2.png)

![OPD 样本效率](reports/ppt-assets/chart-opd-efficiency-v3.png)

### W&B 训练曲线

![Qwen3.5-9B 的 SFT 训练损失和 GSPO 训练批次平均奖励](reports/ppt-assets/wandb-training-curves.png)

[SFT 训练记录](https://wandb.ai/3120252125-/code-agent-dense-mainline/runs/46hg4r4a) · [GSPO 训练记录](https://wandb.ai/3120252125-/code-agent-dense-mainline/runs/zqygv1ri)

## 扩展实验 · RSI 与 Harness²

**从历史解题记录里，能学出更好的 Agent 工作方法吗？** 本项目在递归自我改进（RSI）方向上，用 [Harness²](https://github.com/google-research/harness2/tree/6868817518876de8fd170c6a8354daca273b6191) 迭代 DeepSeek Harness（DSH）每次解题前读取的指令。GLM-5.3-Flash 负责分析轨迹和改写指令，Qwen3.5-9B 是后续执行评测的模型。本轮沿用历史轨迹，没有更新权重。

```mermaid
flowchart TD
    A["历史输入 · SWE-Gym 40 题 × 每题 4 次尝试"] --> B["取下一批 · 8 道题的题面、轨迹和补丁"]
    C["初始指令 · 检查源码并做最小修复"] --> D["GLM 比较同题尝试，改写 DSH 指令并引用证据"]
    B --> D
    D --> E{"指令文件、经验格式与引用通过校验？"}
    E -->|首次未通过| F["附上错误，重试一次"]
    F --> D
    E -->|通过| G["保存新版指令和经验笔记"]
    G -->|携带指令和笔记进入下一批| B
    G -->|五批完成| H["冻结候选 · 系统提示词和工具指南"]
    H -.-> I["待验证 · 固定 9B 权重和预算，比较原版与候选"]
```

| 环节 | 本次运行的输入与输出 |
|---|---|
| [输入](reports/rsi/harness2-archive-20261228/inputs.json) | 从 535 题、2,136 条轨迹中选出 5 个完整批次。16 道题有成败对照。编辑器能看到动作、工具返回和补丁，阅读提示不标胜负。 |
| [逐批改进](reports/rsi/harness2-archive-20261228/README.md#逐批改进) | 每批用上一版指令和已有笔记分析新的历史材料，输出新版 Markdown 和一条包含适用场景、建议、证据的经验。第 020 批重试一次，共 6 次会话。 |
| [最终产物](reports/rsi/harness2-archive-20261228/candidate/) | [系统提示词](reports/rsi/harness2-archive-20261228/candidate/systemprompt.md) 规定解题步骤，[工具指南](reports/rsi/harness2-archive-20261228/candidate/tool_descriptions/tool_guidance.md) 说明如何定位源码、处理工具错误和验证修改。两份文件均未接入默认配置。 |
| [运行记录](reports/rsi/harness2-archive-20261228/summary.json) | 用时 1 小时 15 分 49 秒，含缓存读取共 15,405,581 tokens。候选指纹为 `abbdb62eb78ca641`。 |

**一条规则是怎么来的？** 第 041 批中，Moto 的一次尝试在原有测试失败后换跑了另一项测试。第二项通过了，原来的失败仍没解释。GLM 把“先对照题意解释失败，再继续验证”写进了系统提示词。可查看[轨迹、改动与独立判分](reports/rsi/harness2-archive-20261228/README.md#实例与判分)。

**9B 的解题率变化仍待配对评测。** 下一步让同一检查点在未参与学习的题目上分别使用原版和候选指令，比较新增解决、退化和净变化。

## 工程实现要点

- **训练栈**：THUDM/slime（钉 commit `4c193f1f`，工作树零修改）+ Megatron-LM +
  SGLang；环境按官方 `build_conda.sh` 收敛（torch 2.11+cu129 / TE 2.16.1 /
  flash-attn 2.8.3）。
- **DSH 接入**：`slime_dsh/` 薄适配层——`BaseHarness` 生命周期（`--dsh-check` 通过）
  + **LocalProcessSandbox**（slime Sandbox 协议的本地后端：每任务工作区、进程组隔离、
  并发 marker 防串扰，9/9 验收）+ 冻结判分器作为 RL 奖励（金标=1.0 / 空 patch=0.0
  集成测试通过）+ **奖励栈四模块**（二值核 / GLM-5 组修复+组归一化 / 格式罚字节级
  token 定位 / 防作弊拦截，11/11 单测，系数默认零/关走环境变量）。
- **训练显存工程**：TP2 + 优化器 CPU 卸载 + 精度感知优化器 + 全重计算；
  RL 阶段 TP2 训练 + TP2 rollout colocate 布局。
- **数据纪律**：训练/评估互斥的排除审计（SWE-bench Verified 500 / held-out /
  历史任务全量核对），RL 任务清单确定性冻结（sha256 入库）。
- **评估纪律**：官方协议优先（evalplus CLI / 官方 harness）；本地协议行明确标注，
  绝不冒充官方成绩。

## 目录导览

```
slime_dsh/            DSH→slime 适配层（harness + 本地 sandbox + RL 奖励后端）
scripts/              全流程脚本（SFT/RL/OPD 训练入口、评估、任务准备、检查）
configs/              训练配置、任务冻结清单、GPU 分配记录
reports/              验收结果 + 证据（表格与逐行数据）
research/             论文/项目调研快照（带 sha256 的 manifest）
docs/research-log.md  完整调研与决策日志
PROGRESS.md           进度单一入口
```

## 复现入口

```bash
source scripts/env.sh
bash scripts/slime_rl.sh --check          # 上游 CPU 测试
bash scripts/slime_rl.sh --dsh-check      # DSH 生命周期检查
.venv-train-rl/bin/python scripts/check_local_sandbox.py   # 本地沙箱（9 tests）
.venv-train-rl/bin/python scripts/check_reward_stack.py    # 奖励栈（11 tests）
bash scripts/train_sft_coldstart.sh       # SFT 配置（print-only，--launch 受权限保护）
bash scripts/train_agent_rl.sh            # GRPO 配置（print-only，超参需人工批准）
```

> 权重/数据/缓存不入库（体积与许可）；环境为项目内 venv + 钉版本 wheels。

## 引用（方法源头）

- On-Policy Distillation：Thinking Machines 博客；SOD（arXiv 2605.07725）
- GRPO：DeepSeekMath（arXiv 2402.03300）、DeepSeek-R1（arXiv 2501.12948）
- Harness 即训练环境：Polar（arXiv 2605.24220，NVIDIA）
- 同族工业设计：DeepSeek-V4 TR（arXiv 2606.19348）、GLM-5 TR（arXiv 2602.15763）
- 完整文献地图见 [docs/research-log.md](docs/research-log.md)

## 署名

- **方案构思**：[Claude Code](https://claude.com/product/claude-code)（Anthropic）
- **工程实现**：ZCode（GLM，智谱）——全部代码、调研、训练与评测执行
