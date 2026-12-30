"""OPD wandb metrics — runtime injection, vendor/ untouched (2026-09-28).

Upstream slime computes per-token reverse KL (student - teacher) and stores
it in rollout_data["opd_reverse_kl"] (loss.py, "for logging") but never ships
it to wandb. We wrap:

  - loss.apply_opd_kl_to_advantages  -> aggregate KL tensors into STATS
  - logging_utils.log                -> attach STATS as train/opd_* keys on
                                        the next train-step log call

Loading: OPD_METRICS=1 enables scripts/opd_metrics_hook/sitecustomize.py, which installs a lazy
meta_path hook that calls patch_module() the moment slime loads these
modules — no eager imports anywhere, safe for arbitrary subprocesses
(v1's eager import caused a recursive `pip show` storm; see runlog).
"""
from __future__ import annotations

STATS: dict[str, float] = {}
_loss_patched = False
_log_patched = False


def patch_module(fullname: str, module) -> None:
    """Called by sitecustomize's lazy hook right after slime loads a target."""
    try:
        if fullname == "slime.backends.megatron_utils.loss" and not _loss_patched:
            _install_loss_patch(module)
        elif fullname == "slime.observability.logging_utils" and not _log_patched:
            _install_log_patch(module)
    except Exception:
        pass


def _install_loss_patch(_loss) -> None:
    global _loss_patched
    import torch

    _orig_opd = _loss.apply_opd_kl_to_advantages

    def _wrapped_opd(args, rollout_data, advantages, student_log_probs):
        _orig_opd(args, rollout_data, advantages, student_log_probs)
        try:
            kls = rollout_data.get("opd_reverse_kl")
            if not kls:
                return
            flat = torch.cat([k.flatten() for k in kls]).float()
            t_flat = torch.cat(
                [t.flatten() for t in rollout_data["teacher_log_probs"]]
            ).float()
            s_flat = (
                torch.cat([s.flatten() for s in student_log_probs]).float()
                if student_log_probs
                else flat.new_tensor(float("nan"))
            )
            STATS.update(
                opd_reverse_kl_mean=flat.mean().item(),
                opd_reverse_kl_abs_mean=flat.abs().mean().item(),
                opd_reverse_kl_abs_p95=(
                    flat.abs().quantile(0.95).item()
                    if flat.numel() > 20
                    else float("nan")
                ),
                opd_teacher_lp_mean=t_flat.mean().item(),
                opd_student_lp_mean=s_flat.mean().item(),
                opd_kl_effect=getattr(args, "opd_kl_coef", 1.0)
                * flat.abs().mean().item(),
                opd_kl_tokens=float(flat.numel()),
            )
        except Exception:
            pass

    _loss.apply_opd_kl_to_advantages = _wrapped_opd
    _loss_patched = True


def _install_log_patch(logging_utils) -> None:
    global _log_patched
    _orig_log = logging_utils.log

    def _wrapped_log(args, log_dict, *a, **kw):
        try:
            if STATS and any(k.startswith("train/") for k in log_dict):
                for k, v in STATS.items():
                    if v == v:  # NaN guard
                        log_dict[f"train/{k}"] = v
                STATS.clear()
        except Exception:
            pass
        return _orig_log(args, log_dict, *a, **kw)

    logging_utils.log = _wrapped_log
    _log_patched = True
