"""Agent-OPD reward post-process: attach teacher logprobs, keep task rewards.

Upstream wiring gap (2026-09-29, runlog): sglang_rollout only invokes the RM
hook when ``sample.reward is None``; the DSH agent path fills 0/1 sandbox
rewards at generate time, so the official OPD ``reward_func`` never fires and
``teacher_log_probs`` stays missing -> train-step ValueError at
loss.py:689 ("OPD with opd_type='sglang' requires teacher_log_probs").
The official ``post_process_rewards`` cannot be used either: it zeroes task
rewards (pure distillation). This hook runs unconditionally before train-data
conversion via ``--custom-reward-post-process-path``: it scores each finished
sample against the teacher (args.rm_url, return_logprob, max_new_tokens 0),
trims the logprobs to the response span exactly like the official path, and
then returns the default GRPO group-normalized task rewards so advantage
semantics stay identical to RL round1.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import requests
import torch


def _fetch_teacher_lp(args, sample):
    toks = list(sample.tokens or [])
    resp_len = int(sample.response_length or 0)
    if getattr(sample, "remove_sample", False) or len(toks) <= 1 or resp_len == 0:
        return None
    payload = {
        "input_ids": toks,
        "sampling_params": {
            "temperature": args.rollout_temperature,
            "max_new_tokens": 0,
            "skip_special_tokens": False,
        },
        "return_logprob": True,
        "logprob_start_len": max(0, len(toks) - resp_len),
    }
    # NOTE: score serially to bound teacher memory. The first version fired 8
    # concurrent 20-30k-token prefill scorings and OOM-killed the teacher
    # (mem-fraction 0.90) within 3s (2026-09-29 07:20:43, opd-teacher log).
    import time as _time

    for attempt in range(3):
        try:
            r = requests.post(args.rm_url, json=payload, timeout=300)
            r.raise_for_status()
            meta = r.json()["meta_info"]
            lp = torch.tensor(
                [it[0] for it in meta["input_token_logprobs"] if it[0] is not None],
                dtype=torch.float32,
            )
            return lp[-resp_len:] if lp.numel() > resp_len else lp
        except Exception as e:  # noqa: BLE001 - retry, then fail this sample loudly
            if attempt == 2:
                print(f"[opd_rm] teacher fetch failed after 3 tries "
                      f"({getattr(sample, 'session_id', '?')}): {type(e).__name__}: {e}",
                      flush=True)
                return None
            _time.sleep(5 * (attempt + 1))


def reward_post_process(args, samples):
    """``--custom-reward-post-process-path`` hook (runs after rollout, before
    train-data conversion). Returns ``(raw_rewards, rewards)`` like the
    upstream default: GRPO group normalization over the DSH task rewards."""
    if getattr(args, "use_opd", False) and getattr(args, "opd_type", "") == "sglang":
        with ThreadPoolExecutor(max_workers=1) as ex:
            tps = list(ex.map(lambda s: _fetch_teacher_lp(args, s), samples))
        ok = sum(1 for t in tps if t is not None)
        print(f"[opd_rm] teacher logprobs attached: {ok}/{len(samples)}", flush=True)
        for s, tp in zip(samples, tps):
            s.teacher_log_probs = tp

    raw_rewards = [sample.get_reward_value(args) for sample in samples]
    if (
        args.advantage_estimator
        in ["grpo", "gspo", "cispo", "reinforce_plus_plus_baseline"]
        and args.rewards_normalization
    ):
        rewards = torch.tensor(raw_rewards, dtype=torch.float)
        if rewards.shape[-1] == args.n_samples_per_prompt * args.rollout_batch_size:
            rewards = rewards.reshape(-1, args.n_samples_per_prompt)
        else:
            rewards = rewards.view(-1, rewards.shape[-1])
        mean = rewards.mean(dim=-1, keepdim=True)
        rewards = rewards - mean
        if (
            args.advantage_estimator in ["grpo", "gspo", "cispo"]
            and args.grpo_std_normalization
        ):
            std = rewards.std(dim=-1, keepdim=True)
            rewards = rewards / (std + 1e-6)
        return raw_rewards, rewards.flatten().tolist()
    return raw_rewards, raw_rewards
