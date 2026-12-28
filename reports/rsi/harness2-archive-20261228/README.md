# RSI 实验 · 用 Harness² 从历史轨迹改进 DSH 指令

2026 年 12 月 28 日，GLM-5.3-Flash 完成了 5 批归档学习，生成一份供 Qwen3.5-9B 使用的 DSH 候选指令。**尚未做 9B 配对评测，解题率的变化未知。** 本次实验没有更新模型权重。

[输入索引](inputs.json) · [逐批改进](#逐批改进) · [实例与判分](#实例与判分) · [系统提示词](candidate/systemprompt.md) · [工具使用指南](candidate/tool_descriptions/tool_guidance.md) · [逐批统计与指纹](summary.json)

## 实验设计

研究问题是固定 9B 权重和推理预算后，能否通过修改代理的常驻指令，让它更经常地交付正确补丁。

从 SWE-Gym 训练集的 535 道题、2,136 条历史轨迹中，按原批次选出 40 道题，每题保留 4 次尝试。样本覆盖 Moto、mypy、Pydantic、Dask、Bokeh 和 Hydra。16 道题同时有成功和失败记录，其中 7 道的优先对照两侧都有补丁。其余 24 道题的四次尝试均未解决。选样优先覆盖同题成败差异，样本的历史成功率不代表全库水平。

本次使用 [Harness² 固定版本](https://github.com/google-research/harness2/tree/6868817518876de8fd170c6a8354daca273b6191) 的 Proposer 和 Library。GLM-5.3-Flash 担任编辑器，五个批次串行运行。

| 原批次 | 题目 | 历史轨迹 | 同题有成败对照 | 编辑会话 | 总 tokens |
|---|---:|---:|---:|---:|---:|
| 020 | 8 | 32 | 6 | 2 | 4,866,628 |
| 021 | 8 | 32 | 3 | 1 | 4,398,049 |
| 030 | 8 | 32 | 3 | 1 | 1,818,880 |
| 041 | 8 | 32 | 2 | 1 | 2,508,847 |
| 053 | 8 | 32 | 2 | 1 | 1,813,177 |
| **合计** | **40** | **160** | **16** | **6** | **15,405,581** |

全程耗时 1 小时 15 分 49 秒。第 020 批首次回复未通过经验记录校验，重试一次后通过。六次会话的 OpenCode 用量记录完整，包含缓存读取 14,354,304 tokens（约 93.2%）。这些计数不能直接换算为实际费用。

## 输入与输出

第一批从这句系统提示词开始。

> Inspect the source and make a minimal repair.

[输入索引](inputs.json) 记录了初始指令、编辑任务原文节选、40 个题号、优先对读的尝试编号和每批的输入指纹。每题都提供 `a1` 到 `a4` 四次尝试。`read_first` 只决定先读哪两次。选样时优先取判分不同、双方都有补丁的组合，提交给编辑器时按尝试编号排序。独立评分表、原始会话和本机路径不进入公开索引。

| 编辑器工作区 | 内容及作用 |
|---|---|
| `MISSION.md` | 要求在同一题内比较行为，只提炼可用于其他题目的指令，引用具体的轨迹编号。 |
| `context/task.md` | 8 道题的原始问题描述及对读提示。 |
| `context/rollouts/` 和 `context/deliverables/` | 32 份历史动作与工具返回，以及逐次对应的补丁或无产物标记。 |
| `context/harness/` | 本轮可改写的常驻 Markdown。首批使用初始指令，后续批次使用上一版。 |
| `context/library/` | 从第二批开始可读，包含此前通过校验的候选和经验笔记。 |

每次改动产生两类输出。编辑器直接修改 `context/harness/` 中的文件，并在回复的 `<notes>` 中提交一个 JSON 对象。`cue` 描述适用场景，`lesson` 提出做法，`evidence` 引用支撑该做法的历史尝试。下批使用这些材料继续编辑。历史轨迹在实验前已生成，循环中没有让 9B 按新指令重新解题。

校验器检查文件范围、非空指令、判分信息泄漏和笔记结构。改动指令时，三个字段都应为非空字符串，且证据至少引用一个本批完整轨迹编号。第 020 批第一次用了缩写，未匹配到完整编号。第二次引用了 `getmoto__moto-7382--a1` 等完整编号，通过校验。校验通过只说明输出符合结构要求，仍需核对事实和适用范围。

## 逐批改进

下表按执行顺序列出每次保留的改动。每行链接到当时的两份完整指令和从模型回复直接提取的三个笔记字段。前四批省略了空文件，第五批链接到原样冻结的目录。

| 批次 | 相对上一版的主要变化 | 当批输出 |
|---|---|---|
| 020 | 将一句初始指令展开为复现、定位、修改和验证流程，限制一次读取的内容。 | [系统提示词](iterations/batch-020/systemprompt.md) · [工具指南](iterations/batch-020/tool_descriptions/tool_guidance.md) · [笔记](iterations/batch-020/notes.json) |
| 021 | 增加导入路径检查，避免复现脚本测到已安装的包，遗漏工作区里的改动。 | [系统提示词](iterations/batch-021/systemprompt.md) · [工具指南](iterations/batch-021/tool_descriptions/tool_guidance.md) · [笔记](iterations/batch-021/notes.json) |
| 030 | 增加连续读取约八次仍未编辑时的提醒，并要求替换失败后重新提取精确文本。八次这个阈值尚未验证。 | [系统提示词](iterations/batch-030/systemprompt.md) · [工具指南](iterations/batch-030/tool_descriptions/tool_guidance.md) · [笔记](iterations/batch-030/notes.json) |
| 041 | 调整多处修改的先后顺序，要求解释因修改而失败的既有测试。 | [系统提示词](iterations/batch-041/systemprompt.md) · [工具指南](iterations/batch-041/tool_descriptions/tool_guidance.md) · [笔记](iterations/batch-041/notes.json) |
| 053 | 增加单提交仓库、依赖版本冲突和相似模块的处理建议。 | [系统提示词](candidate/systemprompt.md) · [工具指南](candidate/tool_descriptions/tool_guidance.md) · [笔记](iterations/batch-053/notes.json) |

笔记记录的是 GLM 当时的推断。例如，第 021 批笔记提到 28 次尝试，但该批实际提供 32 条轨迹。第 030 批笔记把新读到的历史记录描述为应用旧版指令后的表现，实验没有做这一步。批次规模与用量以[运行统计](summary.json)为准。

## 实例与判分

以第 041 批的 `getmoto__moto-6953--a2` 为例。题目要求修正 SNS 重复创建平台端点时的处理逻辑。下面按归档动作还原 GLM 引用的例子，省略本机路径和原始日志。

| 环节 | 可核对的记录 |
|---|---|
| 历史输入 | 第 20 次工具调用修改了 `moto/sns/models.py`。第 25 次运行 `test_create_duplicate_platform_endpoint`，结果为 `DID NOT RAISE`。第 27 次改跑 `test_create_duplicate_platform_endpoint_with_same_attributes` 并通过，随后上下文耗尽。 |
| 第 030 批指令 | 要求重跑复现步骤和相关测试，未说明两个测试结论不一致时如何继续。 |
| 第 041 批输出 | GLM 在[笔记](iterations/batch-041/notes.json)的 `evidence` 中引用了该次尝试，在[系统提示词第 5 步](iterations/batch-041/systemprompt.md)中加入下面的规则。第 053 批保留了它。 |
| 独立判分 | 这份历史补丁通过了 0/3 项目标测试和 16/16 项保留测试，判定为未解决。轨迹中手动运行的测试与独立评分集应分别解读。 |

> A repo test that pinned the old behavior and now fails is the highest-value signal:
> reconcile the patch with the issue before running anything else — never switch to a
> different test that passes and stop there.

要判断这条规则能否减少类似失败，还需要让 9B 分别使用原版和新版指令解题，再比较独立测试结果。

## 使用边界

`candidate/` 原样保留四个输出文件，Harness² 指纹为 `abbdb62eb78ca641`。其中 `LongTermMEMORY.md` 和 `guardrails.md` 为空。文件仅作实验记录，未接入默认运行配置。

候选把历史观察写成了若干通用规则。例如，约八次读取后就应编辑、工具不支持 `view_range`、复现脚本写入 `/tmp`。这些假设依赖特定环境。历史参数类型错误不足以证明工具没有该参数，固定路径也可能违反运行环境的存储要求。评测前需审查这些规则，任何修改都应作为新版本记录。

后续可在与学习样本隔离的题目上，固定权重、工具和预算，交替运行原始指令与候选指令，分别统计新增解决、退化和净变化。
