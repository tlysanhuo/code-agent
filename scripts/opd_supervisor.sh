#!/usr/bin/env bash
# Optional foreground supervisor for a dedicated OPD allocation.
set -eu
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source scripts/env.sh
source scripts/env-train-gpu.sh
source scripts/opd_env.sh

SUP_LOG=runtime/agent-rl/opd-supervisor.log
LOCK_FILE=runtime/agent-rl/opd-supervisor.lock
LOG=logs/opd-stage3.log
MAX_RESTARTS=5
WINDOW=3600
HANG_STALE=2400   # trainer log silent this long -> alert only
declare -a STAMPS=()
LAST_STALE_ALERT=0

exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "[$(date -u '+%F %T')Z] refusing to start: another OPD supervisor holds $LOCK_FILE" >> "$SUP_LOG"
  exit 1
fi

log() { echo "[$(date -u '+%F %T')Z] $*" >> "$SUP_LOG"; }

student_gpus_free() {
  local mem
  mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$STUDENT_GPUS" 2>/dev/null) || return 1
  [ -z "$mem" ] && return 1
  awk -v ok=1 '{ if ($1 > 2000) ok=0 } END { exit !ok }' <<< "$mem"
}

trainer_pid=""
teacher_pid=""
stop_restart_teacher() {
  if [[ -n "$teacher_pid" ]] && kill -0 "$teacher_pid" 2>/dev/null; then
    kill -- "-$teacher_pid" 2>/dev/null || true
  fi
}
trap stop_restart_teacher EXIT
lineage_alive() {
  [[ -n "$trainer_pid" ]] && kill -0 "$trainer_pid" 2>/dev/null
}

teacher_healthy() {
  curl -fsS -m 3 "http://127.0.0.1:$TEACHER_PORT/health" >/dev/null 2>&1
}

restart_teacher() {
  if [[ -n "$teacher_pid" ]] && kill -0 "$teacher_pid" 2>/dev/null; then return 0; fi
  local mem
  mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$TEACHER_GPU" 2>/dev/null) || return 1
  if [[ ! "$mem" =~ ^[0-9]+$ ]] || (( mem > 2000 )); then return 0; fi
  log "teacher down — relaunching in place (GPU $TEACHER_GPU)"
  CUDA_VISIBLE_DEVICES="$TEACHER_GPU" SGLANG_WARMUP_TIMEOUT=3600 \
    setsid nohup .venv-train-rl/bin/python -m sglang.launch_server \
    --model-path "$TEACHER_HF" \
    --host 127.0.0.1 --port "$TEACHER_PORT" --mem-fraction-static 0.80 \
    --context-length 40960 --disable-cuda-graph --disable-radix-cache --chunked-prefill-size 2048 --watchdog-timeout 1800 \
    >> logs/opd-teacher-sglang.log 2>&1 < /dev/null 9>&- &
  teacher_pid=$!
}

log "OPD supervisor up (pid $$), student GPUs $STUDENT_GPUS, budget ${MAX_RESTARTS}/${WINDOW}s, save-interval 10"

while true; do
  sleep 60
  if ! teacher_healthy; then
    if ! lineage_alive; then
      :  # trainer down too — run script will manage teacher on relaunch
    else
      restart_teacher || log "Unable to check teacher GPU"
    fi
  fi
  if lineage_alive; then
    now=$(date +%s)
    mt=$(stat -c %Y "$LOG" 2>/dev/null || echo "$now")
    if [ $((now - mt)) -gt "$HANG_STALE" ] && [ $((now - LAST_STALE_ALERT)) -gt 600 ]; then
      log "ALERT: trainer log silent $((now - mt))s with lineage alive — possible hang (startup JIT rebuild? teacher scoring stall?)"
      LAST_STALE_ALERT=$now
    fi
  else
    if [[ -n "$trainer_pid" ]]; then
      if wait "$trainer_pid"; then
        log "Trainer finished successfully"
        exit 0
      fi
      trainer_pid=""
    fi
    now=$(date +%s)
    keep=()
    for t in ${STAMPS[@]+"${STAMPS[@]}"}; do
      [ -n "$t" ] && (( now - t < WINDOW )) && keep+=("$t")
    done
    STAMPS=(${keep[@]+"${keep[@]}"})
    if (( ${#STAMPS[@]} >= MAX_RESTARTS )); then
      log "HALT: ${#STAMPS[@]} restarts in ${WINDOW}s — manual check required"
      exit 1
    fi
    if student_gpus_free; then
      STAMPS+=("$now")
      log "trainer dead; GPUs free; relaunching (restart ${#STAMPS[@]}/$MAX_RESTARTS)"
      setsid nohup bash scripts/run_opd_stage3.sh > logs/opd-stage3.log 2>&1 < /dev/null 9>&- &
      trainer_pid=$!
    else
      log "trainer dead but GPUs $STUDENT_GPUS NOT free (orphan memory?) — waiting"
    fi
  fi
done
