# Code-Agent 恢复指南

2026-12-30 的快照分三处保存。只查实验结论可直接打开 [五批 RSI 报告](../reports/rsi/harness2-archive-20261228/README.md)。做 9B 推理只需模型。分析历史轨迹只需实验归档。要继续做配对评测，请准备三者。

| 材料 | 仓库和固定版本 | 用途 |
|---|---|---|
| 公开代码 | [GitHub · tlysanhuo/code-agent · rsi-harness](https://github.com/tlysanhuo/code-agent/tree/rsi-harness) · [实现快照 17f7e15](https://github.com/tlysanhuo/code-agent/tree/17f7e15f542a24df98ffac142d0b243d3c2315bf) | Harness²、DSH、OPD 实现，实验报告与冻结指令 |
| 私有模型 | [HF Model · sanhuo11/Code-Agent-Qwen3.5-9B-GSPO](https://huggingface.co/sanhuo11/Code-Agent-Qwen3.5-9B-GSPO/tree/be62c32d1f7491e100e46a967c12c6dba029a927) | RL iter49 推理导出，4 个 safetensors 分片、427 个张量，约 17.93 GB |
| 私有数据 | [HF Dataset · sanhuo11/Code-Agent-Training-Artifacts](https://huggingface.co/datasets/sanhuo11/Code-Agent-Training-Artifacts/tree/a6863fdb7d1ff9c39032f9fd4d83419b9c12ee1e) | 27 个压缩包、校验清单和恢复工具，下载约 2.12 GB |

两个 HF 仓库需登录获授权的账户。如果页面显示 404，先检查登录账号与权限。请勿把 Token、解压数据、训练日志或模型提交到公开仓库。

## 1. 准备目录

下面的代码块在同一个 Linux Bash 会话中执行。需要 Git、Python 3.12 和 GNU coreutils。先将环境变量 `V` 设为自己的已挂载可写数据卷根目录，核对挂载来源、配额和可用空间。恢复全部内容建议预留至少 40 GiB，重建训练环境或评测沙箱另计。

```bash
set -euo pipefail
umask 077
V=$(realpath -e "${V:?请先设置数据卷根目录 V}")
findmnt -T "$V"
test "$V" != / && mountpoint -q "$V" && test -w "$V" || exit 1
df -h "$V"
WORK=$(mktemp -d "$V/code-agent-recovery.XXXXXXXX")
mkdir "$WORK/tmp"
export TMPDIR="$WORK/tmp" TMP="$WORK/tmp" TEMP="$WORK/tmp"
export XDG_CACHE_HOME="$WORK/cache" PIP_CACHE_DIR="$WORK/cache/pip"
export HF_HOME="$WORK/hf" HF_HUB_CACHE="$WORK/hf/hub" HF_XET_CACHE="$WORK/hf/xet"
export UV_CACHE_DIR="$WORK/cache/uv" TORCH_HOME="$WORK/cache/torch"
export npm_config_cache="$WORK/cache/npm" PYTHONDONTWRITEBYTECODE=1
cd "$WORK"
printf '恢复目录 %s\n' "$WORK"
```

## 2. 获取代码及 HF 客户端

```bash
git clone --branch rsi-harness --single-branch https://github.com/tlysanhuo/code-agent.git code-agent
git -C code-agent merge-base --is-ancestor 17f7e15f542a24df98ffac142d0b243d3c2315bf HEAD
python3.12 -m venv "$WORK/hub-env"
"$WORK/hub-env/bin/python" -m pip install "huggingface_hub==1.30.0"
HF="$WORK/hub-env/bin/hf"
"$HF" auth login
"$HF" auth whoami
```

如要从归档时的实现继续开发，在干净的检出目录中执行 `git -C code-agent switch -c continue-rsi 17f7e15f542a24df98ffac142d0b243d3c2315bf`。该提交早于本指南，保留本页链接以便查阅。

## 3. 下载并核对 9B 权重

```bash
MODEL="$WORK/models/dense-9B-rl/round1-gspo/hf-iter49"
"$HF" download sanhuo11/Code-Agent-Qwen3.5-9B-GSPO \
  --repo-type model --revision be62c32d1f7491e100e46a967c12c6dba029a927 --local-dir "$MODEL"
(cd "$MODEL" && sha256sum --check --strict SHA256SUMS)
```

模型目录可以交给支持 Qwen3.5 的推理服务。项目的 DSH 适配器沿用了 `Qwen3.5-27B` 服务别名。评测时检查服务返回的 `root` 与实际 9B 路径一致。此导出不含优化器状态、Megatron 训练检查点或单独的 SFT iter500 权重，无法由它直接恢复原训练进程。

## 4. 下载、检查并恢复实验材料

```bash
DATA="$WORK/artifacts"
"$HF" download sanhuo11/Code-Agent-Training-Artifacts \
  --repo-type dataset --revision a6863fdb7d1ff9c39032f9fd4d83419b9c12ee1e --local-dir "$DATA"
(
  cd "$DATA"
  echo '53372b4a32851f091565ea4a10a37a0657d0617391a84ce445f7e3f4b4fc0620  SHA256SUMS' | sha256sum --check
  sha256sum --check --strict SHA256SUMS
)
python3.12 "$DATA/manifests/restore.py" "$WORK/restored" --check-only
python3.12 "$DATA/manifests/restore.py" "$WORK/restored"
```

恢复脚本要求目标目录尚未创建。数据和代码分开保存，脚本会核对 35,636 个文件并恢复 5 个相对链接。`manifests/summary.json` 是归档目录，`manifests/sources.json` 记录来源，`manifests/redactions.json` 记录 65 份脱敏文件。模型可见输入须与参考补丁、隐藏测试及判分字段隔离。旧日志中的绝对路径需要适配新机器。

## 5. 离线核对五批 Harness² 输入

下列命令只进行本地一致性检查，无需 GPU 或 GLM 凭证。先安装锁定的 DSH 依赖和 Harness² 源码。

```bash
cd "$WORK/code-agent"
PIN=6868817518876de8fd170c6a8354daca273b6191
python3.12 -m venv .venv-dsh
.venv-dsh/bin/python -m pip install --require-hashes -r configs/dsh-requirements.lock
git clone https://github.com/google-research/harness2.git "vendor/harness2-$PIN"
git -C "vendor/harness2-$PIN" checkout --detach "$PIN"
export PYTHONPATH="$PWD/vendor/harness2-$PIN"
H="$WORK/restored/runtime/harness2"
RUN="$H/archive-representative-v1"
.venv-dsh/bin/python scripts/rsi/check_harness2_archive.py \
  --plan "$RUN/plan" --archive "$H/full-input/swegym-2438/contexts" \
  --out "$WORK/five-batch-check.json"
diff -r reports/rsi/harness2-archive-20261228/candidate "$RUN/flash-gateway/learned/frozen"
```

预期为 5 批、40 题、160 条轨迹，16 道题有成败对照，候选指纹为 `abbdb62eb78ca641`。五批目录通过相对链接引用 `archive-paired-v1`。全量 67 批的第 032 批有脱敏改动，重跑全量时请在单独副本中用 `$DATA/manifests/plan.sanitized.json` 替换该副本的 `plan.json`。保留原始清单用于核对五批实验。

## 6. 继续研究

下一项尚未完成的工作是固定 iter49 和推理预算，比较 DSH 原始指令与冻结候选。先审查候选中的临时目录及工具假设。若改动指令，另存新版本并重新记录指纹。归档未包含完整 SWE-Gym 沙箱、独立判分环境、私有任务记录或 OpenCode 依赖。需要先重建任务环境并核对模型服务，再使用 [评测入口](../scripts/rsi/harness2_archive.py)。用 `.venv-dsh/bin/python scripts/rsi/harness2_archive.py evaluate --help` 查看参数，`--plan` 和 `--learned` 分别指向上面的 `$RUN/plan` 和 `$RUN/flash-gateway/learned`。留出题组有 20 题，另有 334 道无历史记录的题目。结果应分别报告新增解决、退化与净变化。
