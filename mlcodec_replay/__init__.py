"""Bit-exact optimizer steps for NumPy and PyTorch.

A step stores the gradient and corrections to a deterministic CPU prediction.
Use Replay.create() for an indexed history, run.async_writer() for bounded
background recording, run.what_if() to preview one update and run.explore()
to compare multiple real continuations from one step. TorchStepRecorder
and apply_state are optional PyTorch adapters. See docs/ for examples.

Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
__version__ = "1.4.2"

from ._backend import DecodeError
from ._base import load_base, restore, save_base
from ._explore import Candidate, Exploration, Optimization, Trial
from ._guard import GuardResult, TrainingGuard
from ._recompute import NotRepeatable
from ._recovery import Recovery
from ._retention import RollingWriter
from ._training import TrainingState
from ._history import Replay
from ._native import ADAPTIVE_KINDS, KINDS, _L, choose_kind, replay, scalars
from ._step import FORMAT, MAGIC, _parse, encode_step, load_step, save_step, step_info, step_stats
from ._torch import TorchStepRecorder, apply_state

__all__ = [
    "Replay", "RollingWriter", "TrainingGuard", "GuardResult", "TrainingState", "Recovery", "NotRepeatable", "Optimization", "Candidate", "Exploration", "Trial", "load_base", "restore", "save_base",
    "DecodeError", "KINDS", "ADAPTIVE_KINDS", "FORMAT", "MAGIC", "choose_kind", "replay", "scalars",
    "encode_step", "load_step", "save_step", "step_info", "step_stats", "TorchStepRecorder", "apply_state",
]
