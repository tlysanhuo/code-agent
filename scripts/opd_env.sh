# Sourced by the OPD launcher and its optional supervisor after env.sh.
# The caller can supply a short scratch root on the same storage as the project.
umask 077
mkdir -p "$CODE_AGENT_ROOT/logs" "$CODE_AGENT_ROOT/runtime/agent-rl" "${OPD_TMP_ROOT:-$CODE_AGENT_ROOT/tmp}"
TMPDIR=$(mktemp -d "${OPD_TMP_ROOT:-$CODE_AGENT_ROOT/tmp}/opd.XXXXXXXX")
export TMPDIR TEMP="$TMPDIR" TMP="$TMPDIR"
export FLASHINFER_CACHE_DIR="$CODE_AGENT_ROOT/cache/flashinfer-opd"
export FLASHINFER_WORKSPACE_BASE="$FLASHINFER_CACHE_DIR"
mkdir -p "$FLASHINFER_CACHE_DIR"
export STUDENT_GPUS="${STUDENT_GPUS:-3,4,6}"
export TEACHER_GPU="${TEACHER_GPU:-7}"
export TEACHER_PORT="${TEACHER_PORT:-18077}"
export TEACHER_HF="${TEACHER_HF:-$CODE_AGENT_ROOT/models/Qwen3.5-27B/fc05daec18b0a78c049392ed2e771dde82bdf654}"
