#!/usr/bin/env bash
# Stage-3 OPD launch: on-policy distillation, student = RL'd 9B (iter_49),
# teacher = local Qwen3.5-27B via external sglang server. Follows the pinned
# upstream recipe vendor/slime/examples/on_policy_distillation/run-qwen3-8B-opd.sh
# (2026-09-29 rewrite after the DP3 crash-loop night; see runlog):
#   - teacher: sglang standalone on GPU 7, --rm-url points training at it
#     (megatron teacher mode is NOT usable: load_other_checkpoint loads teacher
#     INTO the student-shaped model — actor.py:640 — 27B cannot fit 9B shape)
#   - topology = official OPD shape on our 4 cards: actors 2xGPU (TP2 -> DP1,
#     batch 8x8=64 divides trivially; fp32 grad allreduce kept as upstream),
#     rollout engine on its own GPU (no --colocate; upstream OPD example does
#     not colocate). The earlier homebrew TP1/DP3+colocate died on
#     batch-divisibility assert and DDP fp32-buffer OOM (runlog 2026-09-29).
#   - prompt data = RL round1 band (103 tasks, env metadata per upstream
#     coding_agent_rl README schema: image/workdir/problem_statement); the
#     13k env-free smoke pool aborts 100% with missing_image_or_workdir.
#   - advantage: plain GRPO-style group baseline + OPD reverse-KL additive term
#     (--use-opd --opd-type sglang --opd-kl-coef), binary reward unchanged.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source scripts/env.sh
source scripts/env-train-gpu.sh
source scripts/opd_env.sh
if [[ -r configs/secrets/wandb.env ]]; then
  set -a; source configs/secrets/wandb.env; set +a
fi
export CUDA_VISIBLE_DEVICES="$STUDENT_GPUS"
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_DIR="$CODE_AGENT_ROOT/logs/wandb"
export NCCL_NVLS_ENABLE=0
export MASTER_ADDR=127.0.0.1
export no_proxy="127.0.0.1,localhost"
export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export SLIME_FORK_MERGE_MAX_RESPONSE_TOKENS=8192
export PYTHONPATH="$CODE_AGENT_ROOT:$CODE_AGENT_ROOT/vendor/slime${PYTHONPATH:+:$PYTHONPATH}"
# Keep the lazy instrumentation isolated from other Python commands.
if [[ ${OPD_METRICS:-0} == 1 ]]; then
  export PYTHONPATH="$CODE_AGENT_ROOT/scripts/opd_metrics_hook:$PYTHONPATH"
fi

# DSH rollout knobs — same as RL round1 (proven path)
export ADAPTER_PUBLIC_HOST="${ADAPTER_PUBLIC_HOST:-$(hostname -I | awk '{print $1}')}"
export ADAPTER_BIND_HOST="${ADAPTER_BIND_HOST:-0.0.0.0}"
export ADAPTER_PORT="${ADAPTER_PORT:-18001}"
export SWE_AGENT_TIME_BUDGET_SEC=1800
export SWE_EVAL_TIMEOUT_SEC=600
export SWE_BOOT_CONCURRENCY=8
export SWE_BOOT_RETRIES=2
export DSH_BLOCKER=1 DSH_C_UNFINISHED=0 DSH_C_FMT=0 DSH_GROUP_REPAIR=0

STUDENT_HF="${STUDENT_HF:-$CODE_AGENT_ROOT/models/dense-9B-sft/formal-2card/hf-iter500}"
STUDENT_RL="${STUDENT_RL:-$CODE_AGENT_ROOT/models/dense-9B-rl/round1-gspo/iter_0000049}"
REF_MODEL_PATH="${REF_MODEL_PATH:-$CODE_AGENT_ROOT/models/dense-9B-sft/formal-2card}"
PROMPT_DATA="${PROMPT_DATA:-$CODE_AGENT_ROOT/data/agent-rl/rl-round1-band-prompts.parquet}"
SAVE_DIR="${SAVE_DIR:-$CODE_AGENT_ROOT/models/dense-9B-opd/round1}"
SLIME="$CODE_AGENT_ROOT/vendor/slime"
for required in "$PROMPT_DATA" "$STUDENT_HF/config.json" "$TEACHER_HF/config.json" \
                "$REF_MODEL_PATH" "$SLIME/train.py" ".venv-train-rl/bin/ray"; do
  [[ -r "$required" ]] || { echo "Missing input: $required" >&2; exit 1; }
done
mkdir -p "$SAVE_DIR/rollout_dumps"

# auto-resume: first boot initialises from RL iter_49; later restarts resume
# the newest OPD checkpoint instead (supervisor relaunches after silent kills)
LOAD_ARGS=()
if [ -f "$SAVE_DIR/latest_checkpointed_iteration.txt" ]; then
  LOAD_ARGS=(--load "$SAVE_DIR" --no-load-optim --no-load-rng --finetune)
  echo "[$(date -u '+%H:%M:%S')] RESUME from OPD iter $(cat "$SAVE_DIR/latest_checkpointed_iteration.txt")"
else
  [[ -d "$STUDENT_RL" ]] || { echo "Missing Megatron checkpoint: $STUDENT_RL" >&2; exit 1; }
  LOAD_ARGS=(--load "$STUDENT_RL" --no-load-optim --no-load-rng --finetune)
  echo "[$(date -u '+%H:%M:%S')] INIT student from RL iter_49"
fi

RAY_PORT="${RAY_PORT:-24379}"
RAY_BIN="$CODE_AGENT_ROOT/.venv-train-rl/bin/ray"
# Ray uses Unix sockets. Use a short writable path on the data volume.
export RAY_TMPDIR="$TMPDIR/ray"
mkdir -p "$RAY_TMPDIR"

TEACHER_LOG="$CODE_AGENT_ROOT/logs/opd-teacher-sglang.log"
TEACHER_PID=""
# Clean up only the processes started by this invocation. Ray runs in
# foreground mode in its own process group, separate from other clusters.
RAY_PID=""
scoped_cleanup() {
  if [[ -n "$TEACHER_PID" ]]; then kill -- "-$TEACHER_PID" 2>/dev/null || true; fi
  if [[ -n "$RAY_PID" ]]; then kill -- "-$RAY_PID" 2>/dev/null || true; fi
}
trap scoped_cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

if curl -fsS -m 3 "http://127.0.0.1:$TEACHER_PORT/health" >/dev/null 2>&1; then
  echo "[$(date -u '+%H:%M:%S')] reusing teacher already serving on :$TEACHER_PORT"
else
  # SGLANG_WARMUP_TIMEOUT (default 600s) killed two teachers: the internal init
  # ping expires while first-use flashinfer JIT kernels compile under box load.
  CUDA_VISIBLE_DEVICES="$TEACHER_GPU" SGLANG_WARMUP_TIMEOUT=3600 setsid nohup .venv-train-rl/bin/python -m sglang.launch_server \
    --model-path "$TEACHER_HF" --host 127.0.0.1 --port "$TEACHER_PORT" \
    --mem-fraction-static 0.80 --context-length 40960 \
    --disable-cuda-graph --disable-radix-cache --chunked-prefill-size 2048 --watchdog-timeout 1800 \
    >> "$TEACHER_LOG" 2>&1 < /dev/null &
  TEACHER_PID=$!
  echo "[$(date -u '+%H:%M:%S')] teacher sglang launching on :$TEACHER_PORT (pid $TEACHER_PID, GPU $TEACHER_GPU, cuda-graph off, watchdog 1800s)"
  TEACHER_READY=0
  for _ in $(seq 1 90); do
    if curl -fsS -m 3 "http://127.0.0.1:$TEACHER_PORT/health" >/dev/null 2>&1; then
      echo "[$(date -u '+%H:%M:%S')] teacher up"; TEACHER_READY=1; break
    fi
    kill -0 "$TEACHER_PID" 2>/dev/null || { echo "FATAL: teacher died, see $TEACHER_LOG"; exit 1; }
    sleep 10
  done
  [ "$TEACHER_READY" = 1 ] || { echo "FATAL: teacher not healthy after 900s (CUDA-graph hang is the known failure — see runlog), aborting"; exit 1; }

  # Warm the teacher through the EXACT scoring path training will use
  # (return_logprob prefill): first call JIT-compiles the GDN Triton kernels,
  # which previously exceeded the 300s watchdog and killed the server.
  echo "[$(date -u '+%H:%M:%S')] teacher warmup (logprob scoring probe)..."
  for _ in $(seq 1 120); do
    WARM=$(curl -fsS -m 1700 -X POST "http://127.0.0.1:$TEACHER_PORT/generate" \
      -H 'Content-Type: application/json' \
      -d '{"text": "warmup", "sampling_params": {"max_new_tokens": 1}, "return_logprob": true}') || WARM=""
    if [[ "$WARM" == *'"meta_info"'* ]]; then
      echo "[$(date -u '+%H:%M:%S')] teacher warm and scoring-capable"; break
    fi
    kill -0 "$TEACHER_PID" 2>/dev/null || { echo "FATAL: teacher died during warmup"; exit 1; }
    sleep 10
  done
  [[ "$WARM" == *'"meta_info"'* ]] || { echo "Teacher scoring unavailable" >&2; exit 1; }
fi

setsid "$RAY_BIN" start --head --node-ip-address 127.0.0.1 --port "$RAY_PORT" \
  --num-gpus 3 --disable-usage-stats --block --temp-dir "$RAY_TMPDIR" > "$CODE_AGENT_ROOT/logs/opd-ray.log" 2>&1 &
RAY_PID=$!
export RAY_ADDRESS="127.0.0.1:$RAY_PORT"
for wait_step in {1..60}; do
  kill -0 "$RAY_PID" || { echo "Ray exited during startup" >&2; exit 1; }
  if "$RAY_BIN" status --address "$RAY_ADDRESS" >/dev/null 2>&1; then break; fi
  if (( wait_step == 60 )); then echo "Ray startup timed out" >&2; exit 1; fi
  sleep 2
done

source "$SLIME/scripts/models/qwen3.5-9B.sh"

CMD=(
  .venv-train-rl/bin/python "$SLIME/train.py"
  --actor-num-nodes 1 --actor-num-gpus-per-node 2
  --rollout-num-gpus 1 --rollout-num-gpus-per-engine 1
  "${MODEL_ARGS[@]}"

  --hf-checkpoint "$STUDENT_HF"
  "${LOAD_ARGS[@]}"
  --ref-load "$REF_MODEL_PATH"
  --save "$SAVE_DIR" --save-interval 10

  --custom-generate-function-path slime_dsh.generate.generate
  --rollout-sample-filter-path slime_dsh.dp_parity.sample_filter
  --custom-reward-post-process-path slime_dsh.opd_rm.reward_post_process
  --no-gradient-accumulation-fusion

  --use-opd --opd-type sglang --opd-kl-coef 1.0
  --rm-url "http://127.0.0.1:$TEACHER_PORT/generate"

  --prompt-data "$PROMPT_DATA" --input-key prompt --metadata-key metadata
  --num-rollout 60
  --rollout-batch-size 8 --n-samples-per-prompt 8
  --num-steps-per-rollout 1 --global-batch-size 64
  --rollout-max-context-len 32768 --rollout-max-response-len 8192
  --rollout-temperature 1.0
  --rollout-stop-token-ids 248046 248044
  --rollout-shuffle --balance-data
  --save-debug-rollout-data "$SAVE_DIR/rollout_dumps/rollout_{rollout_id}.pt"
  --micro-batch-size 1

  --advantage-estimator grpo --kl-loss-coef 0.0 --kl-loss-type low_var_kl --kl-coef 0.0 --entropy-coef 0.0
  --eps-clip 0.2 --eps-clip-high 0.28

  --optimizer adam --lr 1e-6 --lr-decay-style constant --min-lr 1e-6
  --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98
  --optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer

  --tensor-model-parallel-size 2 --sequence-parallel
  --pipeline-model-parallel-size 1
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
  --use-dynamic-batch-size --max-tokens-per-gpu 8192
  --log-probs-chunk-size 1024

  --sglang-mem-fraction-static 0.75
  --sglang-tool-call-parser qwen3_coder
  --sglang-reasoning-parser qwen3

  --use-wandb --wandb-project code-agent-dense-mainline
  --wandb-group stage3-opd-round1
  --attention-dropout 0.0 --hidden-dropout 0.0
  --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32
  --attention-backend flash
)

echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] stage-3 OPD (official topology): teacher GPU $TEACHER_GPU, student GPUs $STUDENT_GPUS, TP2/DP1"
printf ' %q' "${CMD[@]}"; echo
"${CMD[@]}"
