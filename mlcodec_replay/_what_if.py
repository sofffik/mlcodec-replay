"""Read-only, single-step learning-rate experiments from verified Replay histories.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
import json
import math
import sys
from numbers import Real

import numpy as np

from ._backend import DecodeError
from ._metadata import annotation
from ._native import replay, scalars
from ._step import _decode_step


def _parameters(layout, settings, prev):
    # Codec groups may omit inactive parameters or split one optimizer group
    # by Adam counter. Match by name, never by the codec's group number.
    _, groups = json.loads(layout)
    options = json.loads(settings)
    if len(groups) != len(options):
        raise DecodeError("inconsistent optimizer group count")
    by_name = {}
    for (members, _), hp in zip(groups, options):
        for name, shape in members:
            if name in by_name or name not in prev or prev[name]["w"].size != math.prod(shape):
                raise DecodeError("inconsistent optimizer layout")
            by_name[name] = hp
    if by_name.keys() != prev.keys():
        raise DecodeError("incomplete optimizer layout")
    return by_name


def preview(store, branch, step, threads, layout, lr):
    if not isinstance(lr, Real) or isinstance(lr, bool) or not 0 <= lr <= sys.float_info.max:
        raise ValueError("lr must be a finite nonnegative number")
    lr = float(lr)
    with store.transaction() as db:
        _, target = store._target(db, branch, step)
        if step == target["base"]:
            raise ValueError("step %d is a full checkpoint without a recorded gradient" % step)
        _, parent = store._target(db, branch, step - 1)
        if target["parent"] != parent["node"] or target["base"] != parent["base"]:
            raise DecodeError("broken history at step %d" % step)
        _, prev, _ = store.read(db, branch, step - 1, threads)
        try:
            settings = annotation(db, target["node"]).update_settings or target["settings"]
            options = _parameters(layout, settings, prev)
        except (ValueError, TypeError, KeyError) as e:
            raise DecodeError("invalid optimizer metadata for step %d" % step) from e
        changes = {}

        def predict(kind, saved, tensor, before, gradient):
            name = tensor["name"]
            hp = options[name]
            count = int(before["step"][0]) + 1 if "step" in before else None
            first = bool(hp.get("momentum")) and "buf" not in before
            # An optimizer hook may have changed options during step(). Don't
            # silently simulate a different update from the one on disk.
            if not np.array_equal(scalars(kind, hp, count, first), saved):
                raise DecodeError("saved optimizer settings do not match the step recipe")
            if hp["lr"] != lr:
                with np.errstate(over="ignore", invalid="ignore"):
                    sc = scalars(kind, dict(hp, lr=lr), count, first)
                if not np.isfinite(sc).all():
                    raise ValueError("lr is outside the range of the step recipe")
                arrays = replay(kind, sc, before, gradient)
                changes[name] = {k: a.reshape(tensor["shape"]) for k, a in arrays.items()}

        try:
            actual = _decode_step(store._path(target["node"], False), prev, threads, predict)
        except (DecodeError, FileNotFoundError) as e:
            raise DecodeError("cannot preview step %d on %r: %s" % (step, branch, e)) from e
        # Validate all correction streams and the real endpoint before replacing
        # predicted parts. Counters and temporarily inactive buffers survive.
        store._checked(actual, step, target)
        for name, parts in changes.items():
            actual[name].update(parts)
        return actual
