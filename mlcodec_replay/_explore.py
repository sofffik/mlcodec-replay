"""Compare real training continuations from one verified history entry.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
from collections import defaultdict
from collections.abc import Mapping
from contextlib import contextmanager
from copy import deepcopy
from itertools import islice, product
import json
import math
from numbers import Real
import random
from typing import NamedTuple, Tuple
from uuid import uuid4

import numpy as np

from ._bayes import BayesianOrder, MAX_EVALUATIONS, MAX_GRID
from ._store import check_number, copy_branch, tip
from ._torch import _same_state


class Trial(NamedTuple):
    """One recorded candidate, scored at the end of the horizon."""
    lr: float
    branch: str
    score: float


class Exploration(NamedTuple):
    """Candidates in input order, with the first best finite result selected."""
    trials: Tuple[Trial, ...]
    best: Trial

    @property
    def best_lr(self):
        """Learning rate of the winner."""
        return self.best.lr

    @property
    def best_branch(self):
        """Branch of the winner."""
        return self.best.branch

    @property
    def best_score(self):
        """Score of the winner."""
        return self.best.score


class Candidate(NamedTuple):
    """One set of optimizer settings and the validation score of its branch."""
    params: dict
    branch: str
    score: float

    @property
    def pruned(self):
        """Whether the trial was stopped early."""
        return False


class _PrunedCandidate(Candidate):
    # Keep the original tuple interface (params, branch, score).
    __slots__ = ()

    @property
    def pruned(self):
        return True


class Optimization(NamedTuple):
    """Trials in evaluation order. Only finite full-horizon scores can win."""
    trials: Tuple[Candidate, ...]
    best: Candidate

    @property
    def best_params(self):
        """Settings of the winner."""
        return self.best.params

    @property
    def best_branch(self):
        """Branch of the winner."""
        return self.best.branch

    @property
    def best_score(self):
        """Score of the winner."""
        return self.best.score


def _number(x, label):
    import torch
    if isinstance(x, (np.ndarray, torch.Tensor)) and x.ndim == 0:
        x = x.item()
    if isinstance(x, bool) or not isinstance(x, Real):
        raise ValueError("%s must be a real scalar" % label)
    try:
        return float(x)
    except OverflowError as exc:
        raise ValueError("%s is out of range" % label) from exc


def _setting(name, value):
    if name == "betas":
        if isinstance(value, (Mapping, bytes, bytearray, set, frozenset)):
            raise ValueError("betas must be ordered pairs")
        try:
            pair = tuple(_number(x, name) for x in islice(value, 3))
        except TypeError as exc:
            raise ValueError("betas must be pairs of numbers") from exc
        if len(pair) != 2 or not all(0 <= x < 1 for x in pair):
            raise ValueError("betas must be pairs with each value in [0, 1)")
        return pair
    x = _number(value, name)
    if not math.isfinite(x) or x < 0:
        raise ValueError("%s must be finite and nonnegative" % name)
    if name == "eps" and x == 0:
        raise ValueError("eps must be positive")
    return x


def _grid(optimizer, space, limit, label="max_trials"):
    """Bound each axis as it is consumed, even for an infinite generator."""
    if not isinstance(space, Mapping) or not space:
        raise ValueError("search_space must map parameter names to candidate values")
    allowed = {
        "Adam": {"lr", "betas", "eps"},
        "AdamW": {"lr", "betas", "eps", "weight_decay"},
        "SGD": {"lr", "momentum", "weight_decay"},
    }[optimizer]
    axes, size = {}, 1
    for name, values in space.items():
        if name not in allowed:
            raise ValueError("unsupported %s setting %r" % (optimizer, name))
        if isinstance(values, (Mapping, bytes, bytearray, str)):
            raise ValueError("%s requires an iterable of candidate values" % name)
        axis, seen = [], set()
        for value in values:
            if limit is not None and size * (len(axis) + 1) > limit:
                raise ValueError("search_space exceeds %s=%d" % (label, limit))
            value = _setting(name, value)
            if value in seen:
                raise ValueError("%s candidates must be distinct" % name)
            axis.append(value)
            seen.add(value)
        if not axis:
            raise ValueError("%s requires at least one candidate" % name)
        axes[name] = axis
        size *= len(axis)
    return [dict(zip(axes, values)) for values in product(*axes.values())]


def _random_state(devices):
    """Capture the default generators used by typical training callbacks."""
    import torch
    py, numpy, cpu = random.getstate(), np.random.get_state(), torch.get_rng_state()
    cuda = {d: torch.cuda.get_rng_state(d) for d in devices}

    def reset():
        random.setstate(py)
        np.random.set_state(numpy)
        torch.set_rng_state(cpu)
        for device, state in cuda.items():
            torch.cuda.set_rng_state(state, device)
    return reset


def _common_rng(devices):
    """Give every trial the same initial RNG state for this callback phase."""
    reset = None

    def begin():
        nonlocal reset
        if reset is None:
            reset = _random_state(devices)
        else:
            reset()
    return begin


@contextmanager
def _isolate(run):
    """Temporarily give each trial private optimizer state, retaining caller objects."""
    import torch
    opt = run._rec.opt
    groups, state = opt.param_groups, opt.state
    # The caller may have pending gradients and settings changed since the last
    # commit. Checking out its branch again would destroy that live state.
    live = [(p, p.detach().to("cpu", copy=True), p.grad) for _, p in run._names]

    def reset_optimizer():
        opt.param_groups = [dict(group, params=list(group["params"])) for group in groups]
        opt.state = defaultdict(dict)

    try:
        yield reset_optimizer
    finally:
        opt.param_groups, opt.state = groups, state
        with torch.no_grad():
            for p, value, grad in live:
                p.copy_(value)
                p.grad = grad


def _forbid_step(*args):
    raise RuntimeError("Replay owns optimizer.step(). Only compute gradients in train_step")


def _check_params(opt, params):
    for group in opt.param_groups:
        for key, value in params.items():
            if group.get(key) != value:
                label = "learning rate" if key == "lr" else key
                raise RuntimeError("callbacks must not change the candidate %s" % label)


def _evaluate(worker, params, evaluate, reset_eval):
    import torch
    opt = worker._rec.opt
    opt.zero_grad(set_to_none=True)
    settings = worker._before_update()
    reset_eval()
    with torch.no_grad(), opt.register_step_pre_hook(_forbid_step):
        score = _number(evaluate(), "evaluation score")
    # A score must describe the state checkout() can actually retrieve.
    worker._check_layout()
    _check_params(opt, params)
    with worker._store.transaction() as db:
        final = worker._cached_parent(worker._parent(db))
    if worker._before_update() != settings:
        raise RuntimeError("evaluate() changed optimizer group settings")
    if not _same_state(final, worker._rec._snapshot(copy=False)):
        raise RuntimeError("evaluate() changed weights or optimizer state")
    # A bounded validation metric (e.g. accuracy) can still be finite when
    # Adam's second moment has overflowed. Never adopt an unusable endpoint.
    if any(not np.isfinite(array).all() for parts in final.values() for array in parts.values()):
        score = float("nan")
    return score


class _MedianPruner:
    """Compare equal training budgets against previously completed trials."""

    def __init__(self, mode, margin):
        self.scores = defaultdict(list)
        self.mode = mode
        self.margin = margin

    def __call__(self, count, score):
        if not math.isfinite(score):
            return True
        values = sorted(self.scores[count])
        if not values:
            return False
        mid = len(values) // 2
        median = values[mid] if len(values) % 2 else 0.5 * values[mid - 1] + 0.5 * values[mid]
        worse = score - median if self.mode == "min" else median - score
        return worse > self.margin

    def observe(self, interim):
        for count, score in interim:
            self.scores[count].append(score)


def _train(worker, params, horizon, train_step, evaluate, batches, reset_eval,
           check_every, prune, reset_interim, devices):
    import torch
    opt = worker._rec.opt
    for group in opt.param_groups:
        group.update(params)
    interim = []
    for i in range(horizon):
        opt.zero_grad(set_to_none=True)
        number = worker.step + 1
        with torch.enable_grad(), opt.register_step_pre_hook(_forbid_step):
            if batches is None:
                metrics = train_step(number)
            else:
                metrics = train_step(number, deepcopy(batches[i]))
        _check_params(opt, params)
        if isinstance(metrics, Mapping):
            worker.record(metrics=metrics)
        else:
            worker.record()
        _check_params(opt, params)
        count = i + 1
        if check_every and count < horizon and count % check_every == 0:
            # Do not shift the next training batch, dropout sequence, module
            # modes, or tracked buffers simply by measuring an interim score.
            with _preserve_rng(devices), worker._trial_context():
                score = _evaluate(worker, params, evaluate, reset_interim)
            interim.append((count, score if math.isfinite(score) else None))
            if prune(count, score):
                return _PrunedCandidate(params, worker.name, float("nan")), interim
    score = _evaluate(worker, params, evaluate, reset_eval)
    return Candidate(params, worker.name, score), interim


def _publish(store, study, trials, endpoints, mode, start, horizon, strategy, details):
    """Publish a study together. Scores belong to immutable nodes, even after rollback."""
    with store.transaction(write=True) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS trials(
                      node INTEGER PRIMARY KEY REFERENCES nodes(id), study TEXT NOT NULL,
                      params TEXT NOT NULL, score REAL, mode TEXT NOT NULL, horizon INTEGER NOT NULL)""")
        if details is not None:
            db.execute("""CREATE TABLE IF NOT EXISTS trial_details(
                          node INTEGER PRIMARY KEY REFERENCES trials(node), strategy TEXT NOT NULL,
                          pruned INTEGER NOT NULL, target_horizon INTEGER NOT NULL, interim TEXT NOT NULL)""")
        for i, (trial, endpoint) in enumerate(zip(trials, endpoints)):
            if tip(db, trial.branch) != endpoint:
                raise RuntimeError("candidate branch changed before scoring completed")
            params = json.dumps(trial.params, allow_nan=False, separators=(",", ":"))
            score = trial.score if math.isfinite(trial.score) else None
            db.execute("INSERT INTO trials(node,study,params,score,mode,horizon) VALUES(?,?,?,?,?,?)",
                       (endpoint[1], study, params, score, mode, endpoint[0] - start))
            if details is not None:
                db.execute("INSERT INTO trial_details VALUES(?,?,?,?,?)",
                           (endpoint[1], strategy, int(trial.pruned), horizon,
                            json.dumps(details[i], allow_nan=False, separators=(",", ":"))))


@contextmanager
def _preserve_rng(devices):
    # Materializing the input batches may itself advance a sampler or generator.
    restore_rng = _random_state(devices)
    try:
        yield
    finally:
        restore_rng()


def _search(run, step, search_space, horizon, train_step, evaluate, mode, batches, limit,
            strategy="grid", seed=0, prune_every=None, prune_margin=0.0):
    if run._rec is None:
        raise RuntimeError("open the history with an optimizer to compare branches")
    run._before_update()
    check_number(step)
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    check_number(step + horizon)
    if strategy not in ("grid", "bayes"):
        raise ValueError("strategy must be 'grid' or 'bayes'")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if prune_every is not None and (type(prune_every) is not int or not 0 < prune_every < horizon):
        raise ValueError("prune_every must be a positive integer smaller than horizon")
    prune_margin = _number(prune_margin, "prune_margin")
    if not math.isfinite(prune_margin) or prune_margin < 0:
        raise ValueError("prune_margin must be finite and nonnegative")
    if prune_every is None and prune_margin:
        raise ValueError("prune_margin requires prune_every")
    if mode not in ("min", "max"):
        raise ValueError("mode must be 'min' or 'max'")
    if not callable(train_step) or not callable(evaluate):
        raise TypeError("train_step and evaluate must be callable")
    devices = {p.device for _, p in run._names if p.is_cuda}
    with _preserve_rng(devices), run._trial_context():
        optimizer = type(run._rec.opt).__name__
        order = None
        if strategy == "bayes":
            grid = _grid(optimizer, search_space, MAX_GRID, "Bayesian grid size")
            budget = min(len(grid), limit)
            if budget > MAX_EVALUATIONS:
                raise ValueError("Bayesian search supports at most %d evaluations" % MAX_EVALUATIONS)
            order = BayesianOrder(grid, mode, seed)
        else:
            grid = _grid(optimizer, search_space, limit)
            budget = len(grid)
        if batches is not None:
            # An iterator may repeatedly yield the same mutable buffer.
            batches = tuple(deepcopy(batch) for batch in islice(batches, horizon))
            if len(batches) != horizon:
                raise ValueError("batches must supply at least horizon items")

        operation = "explore" if limit is None else "optimize"
        study = "%s-%d-%s" % (operation, step, uuid4().hex[:12])
        names = [study + "-%d" % i + ("-lr%s" % p["lr"] if order is None and "lr" in p else "")
                 for i, p in enumerate(grid[:budget], 1)]
        # Read the shared prefix once. Pin all forks to the same node before
        # invoking user code. No training callback holds a SQLite transaction.
        with run._store.transaction(write=True) as db:
            anchor = run._store.read(db, run.name, step, run._threads)
            if step == run.step and anchor[0] != run._cursor:
                raise RuntimeError("the selected step was replaced: restore() first")
            run._read_extra(db, anchor[0][1])
            if any(p.get("momentum") == 0 for p in grid):
                if any(group.get("nesterov") for group in json.loads(anchor[2])):
                    raise ValueError("Nesterov requires positive momentum")
            for name in names:
                copy_branch(db, run.name, name, step)

        reset_train, reset_eval = _common_rng(devices), _common_rng(devices)
        reset_interim = _common_rng(devices)
        prune = _MedianPruner(mode, prune_margin)
        trials, endpoints, details = [], [], []
        with _isolate(run) as reset_optimizer:
            for i, name in enumerate(names):
                params = order.pick(trials) if order is not None else grid[i]
                reset_optimizer()
                worker = run._trial_worker(name, anchor)
                reset_train()
                trial, interim = _train(worker, params, horizon, train_step, evaluate, batches, reset_eval,
                                        prune_every, prune, reset_interim, devices)
                if math.isfinite(trial.score):
                    prune.observe(interim)
                trials.append(trial)
                details.append(interim)
                endpoints.append(worker._cursor)
                del worker
    _publish(run._store, study, trials, endpoints, mode, step, horizon, strategy,
             details if order is not None or prune_every else None)
    valid = [t for t in trials if math.isfinite(t.score)]
    if not valid:
        raise ValueError("no finite evaluation scores in the recorded branches")
    choose = min if mode == "min" else max
    return Optimization(tuple(trials), choose(valid, key=lambda t: t.score))


def optimize(run, step, search_space, horizon, train_step, evaluate, mode, batches, max_trials,
             *, strategy="grid", seed=0, prune_every=None, prune_margin=0.0):
    if type(max_trials) is not int or max_trials < 1:
        raise ValueError("max_trials must be a positive integer")
    return _search(run, step, search_space, horizon, train_step, evaluate, mode, batches, max_trials,
                   strategy, seed, prune_every, prune_margin)


def explore(run, step, learning_rates, horizon, train_step, evaluate, mode, batches):
    result = _search(run, step, {"lr": learning_rates}, horizon, train_step, evaluate, mode, batches, None)
    trials = tuple(Trial(t.params["lr"], t.branch, t.score) for t in result.trials)
    return Exploration(trials, next(t for t in trials if t.branch == result.best_branch))
