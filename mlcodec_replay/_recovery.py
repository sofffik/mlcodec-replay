"""Verify a branch in order and resume without truncating its history.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
from typing import NamedTuple, Optional
from uuid import uuid4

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


def _healthy(run, db, branch):
    """The steps of a branch if the GPU finds every one of them valid, or None: then _scan() decides, on the CPU."""
    store = run._store
    if store.device is None or store.version < 3:
        return None
    rows = db.execute("""SELECT h.step,h.node,n.id,n.parent,n.base,n.digest,n.settings
                        FROM history h LEFT JOIN nodes n ON h.node=n.id
                        WHERE h.branch=? ORDER BY h.step""", (branch,)).fetchall()
    previous, anchor = None, None
    for expected, row in enumerate(rows, run._start):
        if row["step"] != expected or row["id"] is None or not isinstance(row["settings"], str):
            return None
        if row["parent"] != previous or (row["base"] != expected and row["base"] != anchor):
            return None
        previous, anchor = row["id"], row["base"]

    def chains():
        starts = [i for i, row in enumerate(rows) if row["step"] == row["base"]] + [len(rows)]
        for a, b in zip(starts, starts[1:]):
            yield (store._decode(branch, (rows[a]["step"], rows[a]["node"], True), None, run._threads),
                   [(row["step"], row["digest"], row["settings"]) for row in rows[a:b]],
                   [store._path(row["node"], False) for row in rows[a + 1:b]])
    try:
        from ._gpu._reader import verify
        for row in rows:
            run._read_extra(db, row["node"])
        return [row["step"] for row in rows] if verify(chains(), store.device, run._threads) else None
    except Exception:                                # damaged data, or no video memory: the CPU finds the reason
        return None


def inspect_history(run, branch=None):
    """Return diagnostics without moving the cursor or applying any tensors."""
    name = run.name if branch is None else branch
    with run._store.transaction() as db:
        tip(db, name)  # distinguish an unknown branch from an empty report
        steps = _healthy(run, db, name)
        if steps is not None:
            return [dict(step=step, valid=True, reason=None) for step in steps]
        return [dict(step=step, valid=entry is not None, reason=reason)
                for step, entry, reason in _scan(run, db, name)]


def recover(run):
    """Select the latest verified finite state, forking if the tip is unusable."""
    source = branch = run.name
    latest = reason = None
    with run._store.transaction(write=True) as db:
        requested, _ = tip(db, source)
        if _healthy(run, db, source) is not None:
            latest = run._store.read(db, source, None, run._threads)
        for _, entry, error in () if latest is not None else _scan(run, db, source):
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
