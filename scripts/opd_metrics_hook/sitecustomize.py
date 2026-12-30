"""Opt-in lazy instrumentation for the OPD launcher (OPD_METRICS=1).

LAZY slime_dsh OPD-metrics hook (v2, 2026-09-28): v1 eagerly imported
slime/megatron/transformer_engine in EVERY subprocess inheriting the env —
transformer_engine's get_te_path spawns `pip show` via sys.executable, whose
child inherited the same env and re-imported TE, recursing for hours and
poisoning every flashinfer JIT ninja build. v2 installs a meta_path finder
that does ZERO heavy imports and patches slime's loss/logging modules only
when a real training process loads them.
"""
import importlib.abc
import importlib.util
import sys

_TARGETS = {
    "slime.backends.megatron_utils.loss",
    "slime.observability.logging_utils",
}
_patched = set()


def _patch_module(fullname):
    if fullname in _patched:
        return
    _patched.add(fullname)
    try:
        from slime_dsh import opd_metrics

        opd_metrics.patch_module(fullname, sys.modules.get(fullname))
    except Exception:
        pass


class _SlimeDshPatchFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in _TARGETS or fullname in _patched:
            return None
        # Temporarily step aside so importlib.util.find_spec doesn't
        # recurse into this finder for the same module.
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(fullname)
        except Exception:
            spec = None
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        loader = spec.loader
        orig_exec = loader.exec_module

        def _exec_and_patch(module, _name=fullname):
            orig_exec(module)
            _patch_module(_name)

        loader.exec_module = _exec_and_patch
        return spec


try:
    sys.meta_path.insert(0, _SlimeDshPatchFinder())
except Exception:
    pass
