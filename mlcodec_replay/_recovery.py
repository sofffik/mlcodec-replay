"""Verify a branch in order and resume without truncating its history.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
from typing import NamedTuple, Optional
from uuid import uuid4
import warnings

import numpy as np

from ._backend import DecodeError
from ._store import tip


class Recovery(NamedTuple):
    """Result of Replay.resume(). A healthy tip keeps its original branch."""
    source: str
    branch: str
    requested_step: int
    step: int
    reason: Optional[str]


def _check_finite(state, step):
    for name, parts in state.items():
        for key, array in parts.items():
            if not np.isfinite(array).all():
                raise DecodeError("non-finite %s/%s at step %d" % (name, key, step))


def _scan(run, db, branch):
    """Yield (step, usable entry, error) with at most one decode per object."""
    rows = db.execute("""SELECT h.step,h.node,n.id,n.parent,n.base,n.digest,n.settings
                        FROM history h LEFT JOIN nodes n ON h.node=n.id
                        WHERE h.branch=? ORDER BY h.step""", (branch,))
    expected = run._start
    previous = anchor = state = None
    for row in rows:
        step, node, base = row["step"], row["node"], row["base"]
        if type(step) is not int or step < expected:
            raise DecodeError("invalid history step %r on %r" % (step, branch))
        if step > expected:
            # One diagnostic for a gap of any size, even in a corrupt index.
            yield expected, None, "missing history from step %d through %d" % (expected, step - 1)
            previous = state = None
        is_base = step == base
        try:
            if row["id"] is None:
                raise DecodeError("missing node at step %d" % step)
            if (step == run._start or previous is not None) and row["parent"] != previous:
                raise DecodeError("broken parent at step %d" % step)
            if not is_base and (state is None or base != anchor):
                raise DecodeError("broken history before step %d" % step)
            if not isinstance(row["settings"], str):
                raise DecodeError("invalid optimizer settings at step %d" % step)
            state = run._store._decode(branch, (step, node, is_base), state, run._threads)
            entry = run._store._checked(state, step, row)
        except DecodeError as exc:
            # A delta may only use a verified predecessor. The next full
            # checkpoint is independent and can start another chain.
            state = None
            yield step, None, str(exc)
        else:
            try:
                # These checks affect resume, but not decoding the next delta.
                _check_finite(state, step)
                run._read_extra(db, node)
            except DecodeError as exc:
                yield step, None, str(exc)
            else:
                yield step, entry, None
        expected, previous, anchor = step + 1, row["id"], base


def _on_gpu(run, db, branch):
    """(step, node, reason or None) for every step, found on the GPU with the words of _scan(). None: use _scan()."""
    store = run._store
    if store.device is None or store.version < 3:
        return None
    rows = db.execute("""SELECT h.step,h.node,n.id,n.parent,n.base,n.digest,n.settings
                        FROM history h LEFT JOIN nodes n ON h.node=n.id
                        WHERE h.branch=? ORDER BY h.step""", (branch,)).fetchall()
    previous = anchor = None
    for expected, row in enumerate(rows, run._start):       # a damaged index is left to _scan()
        if (row["step"] != expected or row["id"] is None or not isinstance(row["settings"], str) or row["parent"] != previous
                or (row["base"] != expected and row["base"] != anchor)):
            return None
        previous, anchor = row["id"], row["base"]
    starts = [i for i, row in enumerate(rows) if row["step"] == row["base"]] + [len(rows)]
    reasons = []
    try:
        from ._gpu._reader import inspect
        for a, b in zip(starts, starts[1:]):
            part = rows[a:b]
            read = lambda i, state: store._decode(branch, (part[i]["step"], part[i]["node"], i == 0), state, run._threads)
            try:
                state = read(0, None)
            except DecodeError as exc:
                reasons += [str(exc)] + ["broken history before step %d" % row["step"] for row in part[1:]]
                continue
            reasons += inspect(state, [(row["step"], row["digest"], row["settings"]) for row in part],
                               [store._path(row["node"], False) for row in part[1:]], store.device, run._threads, read)
    except Exception as exc:                         # no video memory, for example
        warnings.warn("Replay: checking on the GPU failed (%s: %s). The CPU repeats it." % (type(exc).__name__, exc),
                      RuntimeWarning, stacklevel=4)
        return None
    for i, row in enumerate(rows):
        if reasons[i] is None:
            try:
                run._read_extra(db, row["node"])
            except DecodeError as exc:
                reasons[i] = str(exc)
    return [(row["step"], row["node"], reason) for row, reason in zip(rows, reasons)]


def inspect_history(run, branch=None):
    """Return diagnostics without moving the cursor or applying any tensors."""
    name = run.name if branch is None else branch
    with run._store.transaction() as db:
        tip(db, name)  # distinguish an unknown branch from an empty report
        found = _on_gpu(run, db, name)
        if found is not None:
            return [dict(step=step, valid=reason is None, reason=reason) for step, _, reason in found]
        return [dict(step=step, valid=entry is not None, reason=reason)
                for step, entry, reason in _scan(run, db, name)]


def recover(run):
    """Select the latest verified finite state, forking if the tip is unusable."""
    source = branch = run.name
    latest = reason = None
    with run._store.transaction(write=True) as db:
        requested, _ = tip(db, source)
        found = _on_gpu(run, db, source)
        if found is not None:
            good = [i for i, x in enumerate(found) if x[2] is None]
            last = good[-1] if good else -1
            reason = found[last + 1][2] if last + 1 < len(found) else None
            if good:
                latest = run._store.read(db, source, found[last][0], run._threads)
        for _, entry, error in _scan(run, db, source) if found is None else ():
            if entry is not None:
                latest, reason = entry, None
            elif reason is None:
                reason = error  # keep the first failure, before dependent errors
        if latest is None:
            raise DecodeError("no recoverable step on %r: %s" % (source, reason))
        step = latest[0][0]
        if step != requested:
            branch = "recovery-" + uuid4().hex[:12]
            # A dangling reference before a later healthy base would violate
            # foreign keys on a direct copy. Preserve such gaps in the fork.
            db.execute("""INSERT INTO history SELECT ?,h.step,h.node FROM history h
                          JOIN nodes n ON h.node=n.id WHERE h.branch=? AND h.step<=?""",
                       (branch, source, step))
        run._select(branch, latest, db=db)
    return Recovery(source, branch, requested, step, reason)
