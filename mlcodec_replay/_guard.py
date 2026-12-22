"""Synchronous anomaly detection and bounded recovery for Replay training.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
from collections.abc import Mapping
import json
import math
from numbers import Real
from typing import NamedTuple, Optional
from uuid import uuid4

from ._metadata import has_table
from ._recovery import _check_finite
from ._store import check_number, copy_branch


class GuardResult(NamedTuple):
    """Only an accepted update consumes a training step."""
    accepted: bool
    step: int
    branch: str
    reason: Optional[str]


class _UnsafeUpdate(Exception):
    """Abort the optimizer transaction before publishing an invalid update."""


def events(run, db=None):
    """Read durable incidents across all branches, in insertion order."""
    if db is None:
        with run._store.transaction() as connection:
            return events(run, connection)
    if not has_table(db, "guard_events"):
        return []
    result = []
    for row in db.execute("""SELECT id,branch,step,attempted_step,source,reason,action,
                             learning_rates,weight_decays,recoveries FROM guard_events ORDER BY id"""):
        event = dict(row)
        for key in ("learning_rates", "weight_decays"):
            event[key] = json.loads(event[key])
        result.append(event)
    return result


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _gradient_issue(pairs, limit):
    import torch
    totals = {}
    for _, p in pairs:
        g = p.grad
        if g is None:
            continue
        if g.layout != torch.strided:
            raise ValueError("guard requires dense gradients")
        if limit is None:
            totals[g.device] = totals.get(g.device, True) & torch.isfinite(g.detach()).all()
        else:
            # FP64 accumulation avoids overflowing the norm of finite FP32 gradients.
            norm = torch.linalg.vector_norm(g.detach(), dtype=torch.float64)
            totals[g.device] = totals.get(g.device, 0.) + norm.square()
    if limit is None:
        return None if all(x.item() for x in totals.values()) else "nonfinite_gradient"
    norm = math.sqrt(sum(x.item() for x in totals.values()))
    if not math.isfinite(norm):
        return "nonfinite_gradient"
    if norm > limit:
        return "gradient_norm"


def _check_update(run):
    import torch
    opt = run._rec.opt
    valid = {}
    for group in opt.param_groups:
        for key in ("lr", "weight_decay", "momentum", "eps", "dampening"):
            if key in group and not _finite(group[key]):
                raise _UnsafeUpdate()
    for _, p in run._names:
        for x in (p, *opt.state.get(p, {}).values()):
            if torch.is_tensor(x):
                valid[x.device] = valid.get(x.device, True) & torch.isfinite(x.detach()).all()
            elif isinstance(x, Real) and not math.isfinite(x):
                raise _UnsafeUpdate()
    if run._training is not None:
        for buf in run._training.model.buffers():
            if buf.is_floating_point() or buf.is_complex():
                valid[buf.device] = valid.get(buf.device, True) & torch.isfinite(buf.detach()).all()
    if not all(x.item() for x in valid.values()):
        raise _UnsafeUpdate()


class TrainingGuard:
    """Inspect pre-update metrics and gradients. Fork instead of committing an unsafe update."""

    def __init__(self, run, *, loss="loss", validation="val_loss", spike_factor=4.0,
                 max_grad_norm=None, patience=None, min_delta=0.0, lr_factor=0.5,
                 min_lr=1e-8, weight_decay_factor=1.0, max_weight_decay=1.0, max_recoveries=3):
        run._require_idle()
        run._before_update()
        if not isinstance(loss, str) or not loss.strip() or (validation is not None and
                (not isinstance(validation, str) or not validation.strip() or validation == loss)):
            raise ValueError("loss and validation must be distinct metric names, or validation=None")
        if spike_factor is not None and (not _finite(spike_factor) or spike_factor <= 1):
            raise ValueError("spike_factor must exceed one or be None")
        if max_grad_norm is not None and (not _finite(max_grad_norm) or max_grad_norm <= 0):
            raise ValueError("max_grad_norm must be positive or None")
        if patience is not None and (type(patience) is not int or patience < 1):
            raise ValueError("patience must be a positive integer or None")
        if type(max_recoveries) is not int or max_recoveries < 0:
            raise ValueError("max_recoveries must be a nonnegative integer")
        if not _finite(min_delta) or min_delta < 0:
            raise ValueError("min_delta must be nonnegative")
        if not _finite(lr_factor) or not 0 < lr_factor < 1 or not _finite(min_lr) or min_lr < 0:
            raise ValueError("lr_factor must lie between 0 and 1 and min_lr must be nonnegative")
        if (not _finite(weight_decay_factor) or weight_decay_factor < 1
                or not _finite(max_weight_decay) or max_weight_decay < 0):
            raise ValueError("weight_decay_factor must be at least 1 and max_weight_decay nonnegative")
        self.run = run
        self.loss, self.validation = loss, validation
        self.spike_factor, self.max_grad_norm = spike_factor, max_grad_norm
        self.patience, self.min_delta = patience, min_delta
        self.lr_factor, self.min_lr = lr_factor, min_lr
        self.weight_decay_factor, self.max_weight_decay = weight_decay_factor, max_weight_decay
        self.max_recoveries = max_recoveries
        self._recoveries = 0
        self._stopped = False
        self._position = run.name, run._cursor
        self._best = self._previous = None
        self._stale = 0
        with run._store.transaction() as db:
            run._parent(db)
            cursor, state, _ = run._store.read(db, run.name, run.step, run._threads)
            _check_finite(state, run.step)
            run._read_extra(db, cursor[1])
            # A retry branch shares its anchor. Its lower learning rate is
            # stored on the incident until the first new update commits.
            if has_table(db, "guard_events"):
                row = db.execute("""SELECT step,anchor,recoveries,learning_rates,weight_decays
                    FROM guard_events WHERE branch=? AND action='fork' ORDER BY id DESC LIMIT 1""",
                                 (run.name,)).fetchone()
                if row is not None:
                    self._recoveries = row["recoveries"]
                    if cursor == (row["step"], row["anchor"]):
                        self._set_rates(json.loads(row["learning_rates"]), json.loads(row["weight_decays"]))

    def _set_rates(self, rates, decays):
        groups = self.run._rec.opt.param_groups
        if (len(groups) != len(rates) or len(groups) != len(decays)
                or any(not _finite(v) or v < 0 for v in rates + decays)):
            raise ValueError("invalid guard retry settings")
        for group, lr, decay in zip(groups, rates, decays):
            group.update(lr=lr, weight_decay=decay)

    def _reject(self, reason):
        run = self.run
        source, attempted = run.name, run.step + 1
        groups = run._rec.opt.param_groups
        current = [g["lr"] for g in groups]
        with run._store.transaction(write=True) as db:
            run._parent(db)
            step = run.step
            if self._best is not None:
                number, node = self._best[0]
                if db.execute("SELECT 1 FROM history WHERE branch=? AND step=? AND node=?",
                              (source, number, node)).fetchone():
                    step = number
            entry = run._store.read(db, source, step, run._threads)
            _check_finite(entry[1], step)
            saved = json.loads(entry[2])
            prior = [min(lr, group["lr"]) for lr, group in zip(current, saved)]
            rates = [min(lr, max(self.min_lr, lr * self.lr_factor)) for lr in prior]
            decays = [g.get("weight_decay", 0.) for g in groups]
            stop = self._recoveries >= self.max_recoveries or rates == prior
            if stop:
                # Leave the live handle at its committed tip and refuse further attempts.
                entry = run._store.read(db, source, run.step, run._threads)
                step, branch = run.step, source
                rates = current
            else:
                branch = "guard-" + uuid4().hex[:12]
                copy_branch(db, source, branch, step)
                if reason == "overfit":
                    decays = [max(d, min(self.max_weight_decay, d * self.weight_decay_factor))
                              for d in decays]
            db.execute("""CREATE TABLE IF NOT EXISTS guard_events(
                id INTEGER PRIMARY KEY, branch TEXT NOT NULL, step INTEGER NOT NULL,
                attempted_step INTEGER NOT NULL, source TEXT NOT NULL, reason TEXT NOT NULL,
                action TEXT NOT NULL, learning_rates TEXT NOT NULL, weight_decays TEXT NOT NULL,
                anchor INTEGER NOT NULL, recoveries INTEGER NOT NULL)""")
            db.execute("""INSERT INTO guard_events VALUES(NULL,?,?,?,?,?,?,?,?,?,?)""",
                       (branch, step, attempted, source, reason, "stop" if stop else "fork",
                        json.dumps(rates, allow_nan=False), json.dumps(decays, allow_nan=False),
                        entry[0][1], self._recoveries + int(not stop)))
            # If publication fails the handle still points at an existing branch.
            run._select(source, entry, db=db)
        self._set_rates(rates, decays)
        if stop:
            self._stopped = True
            raise RuntimeError("guard stopped after %s: recovery budget or learning-rate floor reached" % reason)
        run._name = branch
        self._position = branch, run._cursor
        self._recoveries += 1
        self._stale = 0
        if self._best is not None and self._best[0] != run._cursor:
            self._best = self._previous = None
        if self._best is not None:
            self._previous = self._best[2]
        return GuardResult(False, step, branch, reason)

    def train_until(self, end, train_step, *, after_step=None):
        """Run through an absolute step, re-requesting the right batch after a recovery."""
        if check_number(end) < self.run.step or not callable(train_step):
            raise ValueError("expected a future step and a callable train_step")
        if after_step is not None and not callable(after_step):
            raise TypeError("after_step must be callable")
        from ._explore import _forbid_step
        opt = self.run._rec.opt
        while self.run.step < end:
            self._check_position()
            opt.zero_grad(set_to_none=True)
            with opt.register_step_pre_hook(_forbid_step):
                metrics = train_step(self.run.step + 1)
            self.record(metrics=metrics, after_step=after_step)
        return self.run.step

    def _check_position(self):
        self.run._require_idle()
        if self._stopped:
            raise RuntimeError("guard stopped, inspect the history before restarting")
        if (self.run.name, self.run._cursor) != self._position:
            raise RuntimeError("history moved outside guard.record(), create a new guard")

    def record(self, *, metrics=None, after_step=None):
        """After backward, pass finite scalar metrics measured on the current weights."""
        run = self.run
        self._check_position()
        run._before_update()
        if after_step is not None and not callable(after_step):
            raise TypeError("after_step must be callable")
        if metrics is None:
            metrics = {}
        if not isinstance(metrics, Mapping) or any(
                not isinstance(k, str) or not k.strip() or not isinstance(v, Real) or isinstance(v, bool)
                for k, v in metrics.items()):
            raise ValueError("metrics must map nonempty names to scalar numbers")
        metrics = {k: float(v) for k, v in metrics.items()}
        if not all(math.isfinite(x) for x in metrics.values()):
            return self._reject("nonfinite_metric")
        problem = _gradient_issue(run._names, self.max_grad_norm)
        if problem:
            return self._reject(problem)
        loss = metrics.get(self.loss)
        if self.spike_factor and loss is not None and self._previous is not None:
            if loss - self._previous > max(abs(self._previous), 1e-12) * (self.spike_factor - 1):
                return self._reject("loss_spike")
        score = metrics.get(self.validation or self.loss)
        best, stale = self._best, self._stale
        if score is not None:
            if best is None or score < best[1] - self.min_delta or best[0] == run._cursor:
                best, stale = (run._cursor, score, loss), 0
            else:
                stale += 1
                if self.patience is not None and stale >= self.patience:
                    overfit = (score > best[1] + self.min_delta and loss is not None
                               and best[2] is not None and loss < best[2] - self.min_delta)
                    return self._reject("overfit" if overfit else "plateau")

        def checked():
            if after_step is not None:
                after_step()
            _check_update(run)

        try:
            run.record(metrics=metrics, after_step=checked)
        except _UnsafeUpdate:
            # Replay.record has already undone the optimizer and training state.
            return self._reject("nonfinite_state")
        self._position = run.name, run._cursor
        self._best, self._stale = best, stale
        if loss is not None:
            self._previous = loss
        return GuardResult(True, run.step, run.name, None)
