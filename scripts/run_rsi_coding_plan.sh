#!/usr/bin/env bash
set +x
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
umask 077
source scripts/env.sh
mkdir -p "$TMPDIR"
TMPDIR=$(mktemp -d "$TMPDIR/harness2.XXXXXXXX")
export TMPDIR TEMP="$TMPDIR" TMP="$TMPDIR" SQLITE_TMPDIR="$TMPDIR"
pin=6868817518876de8fd170c6a8354daca273b6191
upstream="$PWD/vendor/harness2-$pin"
plan=${RSI_ARCHIVE_PLAN:-runtime/harness2/archive-paired-v1}
model=${RSI_EDITOR_MODEL:-zhipuai-coding-plan/glm-5.3}
case "$model" in
    zhipuai-coding-plan/glm-5.3) default_out=runtime/harness2/archive-learn-v1 ;;
    zhipuai-coding-plan/glm-5.3-flash) default_out=runtime/harness2/archive-learn-flash-v1 ;;
    *) printf '仅支持已配置的 GLM-5.3 / GLM-5.3-Flash Coding Plan 模型。\n' >&2; exit 1 ;;
esac
out=${RSI_ARCHIVE_OUT:-$default_out}
key_dir="${HOME:?}/.config/code-agent"
key_file="$key_dir/bigmodel-coding-plan.key"
unset ZHIPU_API_KEY

fail() { printf '%s\n' "$1" >&2; exit 1; }
valid_key() { [[ ${ZHIPU_API_KEY-} =~ ^[[:alnum:]_-]+\.[[:alnum:]_-]+$ ]]; }
private_dir() { [[ -d "$key_dir" && ! -L "$key_dir" && -O "$key_dir" && $(stat -c %a -- "$key_dir") == 700 ]]; }

save_key() (
    [[ -t 0 ]] || fail '请在 SSH 终端运行 bash scripts/run_rsi_coding_plan.sh --save-key，一次即可。'
    umask 077
    mkdir -p -- "$key_dir"
    private_dir || fail '凭证目录必须属于当前用户、不是符号链接且权限为 700。'
    IFS= read -rs -p '粘贴新 BigModel Key（不回显），按 Enter：' ZHIPU_API_KEY || fail '输入已取消，原 Key 未变。'
    printf '\n' >&2
    valid_key || fail '输入不像 BigModel Key，原 Key 未变。'
    tmp_key=$(mktemp -- "$key_dir/.coding-plan.XXXXXXXX")
    trap 'rm -f -- "$tmp_key"' EXIT
    printf '%s\n' "$ZHIPU_API_KEY" > "$tmp_key"
    mv -fT -- "$tmp_key" "$key_file"
    printf 'Key 已保存到当前账户的私有文件。\n' >&2
)

load_key() {
    private_dir && [[ -f "$key_file" && ! -L "$key_file" && -O "$key_file" && $(stat -c %a -- "$key_file") == 600 ]] || fail '没有可用的私有凭证文件。请运行 bash scripts/run_rsi_coding_plan.sh --save-key。'
    IFS= read -r ZHIPU_API_KEY < "$key_file" && valid_key || fail '凭证格式有误，请用 --save-key 重新保存。'
}

usage() {
    cat <<'EOF'
Harness² / DSH（默认只显示帮助，不调用模型）
  --swe <参数>       上游 Propose–Probe–Compose + 反思；参数见 --swe --help
  --archive-learn    历史归档离线学习（独立模式，不执行上游题内搜索）
  --save-key         保存 Coding Plan Key
  --key-status       检查本地凭证
原生模式可加 --dry-run 只检查本地输入、打印任务顺序和预算。
RSI_EDITOR_MODEL 可选 zhipuai-coding-plan/glm-5.3-flash（默认 glm-5.3）。
归档模式可用 RSI_ARCHIVE_PLAN / RSI_ARCHIVE_OUT 指定独立清单和输出目录。
EOF
}
mode=${1:---help}
case "$mode" in
    --help|-h) usage; exit 0 ;;
    --save-key) [[ $# == 1 ]] || fail '此选项不接受额外参数'; save_key; exit 0 ;;
    --key-status) [[ $# == 1 ]] || fail '此选项不接受额外参数'; load_key; printf '已保存，文件权限和格式正确（未联网验证）。\n'; exit 0 ;;
    --swe) shift ;;
    --archive-learn) [[ $# == 1 ]] || fail '此选项不接受额外参数'; shift ;;
    *) usage; exit 1 ;;
esac

if [[ ! -x .venv-dsh/bin/python || ! -x "$upstream/dependencies/tools/node_modules/.bin/bun" || ! -f "$upstream/dependencies/opencode/packages/opencode/src/index.ts" ]]; then
    printf '缺少已安装的 Harness²/OpenCode 环境。\n' >&2
    exit 1
fi
export PYTHONPATH="$upstream${PYTHONPATH:+:$PYTHONPATH}"
if [[ "$mode" == --swe ]]; then
    for arg in "$@"; do
        if [[ "$arg" == --dry-run || "$arg" == --help || "$arg" == -h ]]; then
            exec .venv-dsh/bin/python scripts/rsi/harness2_swe.py --editor-model "$model" "$@"
        fi
    done
else
    [[ -r "$plan/plan.json" ]] || fail '缺少历史轨迹清单。'
    mkdir -p -- "$(dirname -- "$out")"
    exec 9>"$out.lock"
    flock -n 9 || fail '已有进程在运行这个归档任务。'
    if [[ -f "$out/frozen.json" ]]; then
        printf '已有冻结结果：%s/frozen.json；未发起模型调用。\n' "$out"
        exit 0
    fi
fi

if [[ ! -e "$key_file" && ! -L "$key_file" ]]; then save_key; fi
load_key
export ZHIPU_API_KEY
export OPENCODE_CONFIG_CONTENT="{\"enabled_providers\":[\"zhipuai-coding-plan\"],\"small_model\":\"$model\",\"provider\":{\"zhipuai-coding-plan\":{\"options\":{\"baseURL\":\"https://open.bigmodel.cn/api/coding/paas/v4\"}}}}"
if [[ "$mode" == --swe ]]; then
    exec .venv-dsh/bin/python scripts/rsi/harness2_swe.py --editor-model "$model" "$@"
fi
printf '开始 SWE-Gym 归档学习：%s；清单 %s；输出 %s。\n' "$model" "$plan" "$out"
exec .venv-dsh/bin/python scripts/rsi/harness2_archive.py learn --plan "$plan" --out "$out" --editor-model "$model"
