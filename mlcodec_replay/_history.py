"""Persistent, branchable optimizer history for MLCodec Replay.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
import json
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Callable, NamedTuple, Optional
from uuid import uuid4

from ._async import AsyncWriter
from ._backend import DecodeError
from ._diff import diff_states
from ._explore import explore, optimize
from ._metadata import annotation, has_table, prepare_metrics, save_annotation
from ._recovery import inspect_history, recover
from ._training import TrainingState
from ._step import _encode_parts
from ._storage import storage, restore_many
from ._store import Store, check_number, copy_branch, tip
from ._torch import TorchStepRecorder, _same_state, apply_state
from ._what_if import preview


_VERSIONS = {"adaptive": 3, "adaptive2": 2}  # any other level writes version 1


class _Update(NamedTuple):
    state: dict
    settings: str
    encode: Callable
    training: Optional[bytes]
    metrics: Optional[str]
    update_settings: Optional[str]


class _RecordTimer:
    """Consecutive intervals on the caller's clock. No extra CUDA barriers."""
    def __init__(self):
        self.ms = {"encode": 0.0}
        self.since = perf_counter()

    def mark(self, name):
        now = perf_counter()
        self.ms[name] = self.ms.get(name, 0.0) + (now - self.since) * 1000
        self.since = now


def _layout(rec):
    """Keep the original shapes since the codec stores flattened parameters."""
    groups = []
    for group, names in zip(rec.opt.param_groups, rec.names):
        params = [(name, list(p.shape)) for name, p in zip(names, group["params"])]
        modes = {k: group.get(k) for k in ("foreach", "fused", "capturable", "amsgrad",
                                          "maximize", "differentiable", "decoupled_weight_decay")}
        # Before torch exposed this flag, the optimizer class determined it.
        if modes["decoupled_weight_decay"] == (type(rec.opt).__name__ == "AdamW"):
            modes["decoupled_weight_decay"] = None
        groups.append((params, modes))
    return json.dumps([type(rec.opt).__name__, groups], separators=(",", ":"))


def _settings(rec):
    keys = ("lr", "betas", "eps", "weight_decay", "momentum", "dampening", "nesterov")
    groups = [{k: g[k] for k in keys if k in g} for g in rec.opt.param_groups]
    if type(rec.opt).__name__ == "Adam" and any(g["weight_decay"] != 0 for g in groups):
        raise ValueError("Replay supports Adam only with zero weight decay")
    try:
        return json.dumps(groups, allow_nan=False, separators=(",", ":"))
    except (ValueError, TypeError) as e:
        raise ValueError("Replay needs finite, numeric optimizer settings (use a scalar learning rate)") from e


class Replay:
    """Create a history with Replay.create(), or reopen one with Replay.open().

    After backward(), call record() in place of optimizer.step(). A restore
    moves the live optimizer but never truncates history. Branch to train from
    an earlier step, or roll back to retain the old tip under a backup name.
    """

    def __init__(self, path, optimizer, names, level, threads, training=None):
        if training is not None:
            if not isinstance(training, TrainingState) or optimizer is None:
                raise ValueError("training requires a TrainingState and a live optimizer")
            if getattr(training.scheduler, "optimizer", optimizer) is not optimizer:
                raise ValueError("scheduler must use this optimizer")
            params = {id(p) for p in training.model.parameters()}
            if any(id(p) not in params for group in optimizer.param_groups for p in group["params"]):
                raise ValueError("optimizer parameters must belong to the tracked model")
        self._tracks_training = training is not None
        self._training = training
        self._training_blob = None
        self.recovery = None
        self._store = Store(path, version=_VERSIONS.get(level, 1))
        self.last_record_ms = None
        self._writer_lock = Lock()
        self._cache = None
        self._threads = threads
        self._rec = None
        if optimizer is not None:
            self._rec = TorchStepRecorder(optimizer, names, level, threads)
            self._names = [(name, p) for g, group_names in zip(optimizer.param_groups, self._rec.names)
                           for name, p in zip(group_names, g["params"])]
            devices = {p.device for _, p in self._names}
            if len(devices) == 1 and next(iter(devices)).type == "cuda":
                self._store.device = next(iter(devices))
        elif names is not None:
            raise ValueError("names require an optimizer")

    @classmethod
    def create(cls, path, optimizer, names=None, *, start_step=0, checkpoint_interval=100,
               level="balanced", threads=None, training=None, adaptive=False, max_chain_bytes=None):
        """Save the initial state on main in a new or empty directory.

        - names: model.named_parameters(). Without it the parameters are called p<group>.<index>.
        - start_step: the number of the present state. It does not change the counters of the optimizer.
        - checkpoint_interval: write a full state every so many steps. Zero writes only the first one.
        - level: "balanced" writes version 1, which older releases read. "adaptive" is the most compact form and the one
          for gpu_writer(). It writes version 3, which needs Replay 1.4 or newer.
        - threads: for coding on the CPU. The default is one for each processor.
        - training: a TrainingState, to continue after a crash with the same batches and random numbers.
        - adaptive: store full states and training state more compactly. It works with every level.
        - max_chain_bytes: also write a full state when the steps after the last one take more bytes than this.
        """
        if optimizer is None:
            raise ValueError("creating a history requires an optimizer")
        self = cls(path, optimizer, names, level, threads, training)
        if type(adaptive) is not bool:
            raise TypeError("adaptive must be a boolean")
        if max_chain_bytes is not None and not check_number(max_chain_bytes):
            raise ValueError("max_chain_bytes must be positive")
        self._store.adaptive = adaptive
        self._store.max_chain_bytes = max_chain_bytes
        self._start = check_number(start_step)
        self._interval = check_number(checkpoint_interval)
        self._layout = _layout(self._rec)
        self._name = "main"
        state, settings = self._rec.state(), _settings(self._rec)
        if training is not None:
            self._training_blob = training.capture()
        node, digest = self._store.initialize(
            start_step, checkpoint_interval, self._layout, state, settings, self._training_blob)
        self._cursor = (start_step, node)
        self._cache = (self._cursor, digest, settings, state)
        return self

    @classmethod
    def open(cls, path, optimizer=None, names=None, *, branch="main", level=None, threads=None, training=None,
             train_step=None):
        """Open a branch at its latest step. With an optimizer, load this state into it.

        Without an optimizer the handle only reads, and PyTorch is not needed. Pass the same names and a matching
        TrainingState as at creation. Leave out level to keep the recorded form.
        train_step is for a history with steps without gradient, see recompute().
        """
        if train_step is None:
            return cls._load(path, optimizer, names, branch, level, threads, training, False)
        if optimizer is None:
            raise ValueError("train_step needs an optimizer")
        self = cls._load(path, optimizer, names, branch, level, threads, training, None)
        self.recompute(train_step=train_step)
        return self

    @classmethod
    def resume(cls, path, optimizer=None, names=None, *, branch="main", level=None, threads=None, training=None):
        """Check every step of the branch, and continue from the latest usable one.

        If the tip is damaged or not finite, this makes a new branch and leaves the old one as it is. The attribute
        recovery holds the result, a Recovery. The arguments are those of open().
        """
        return cls._load(path, optimizer, names, branch, level, threads, training, True)

    @classmethod
    def _load(cls, path, optimizer, names, branch, level, threads, training, resume):
        # Resolve the format before constructing the recorder. It chooses its
        # optimizer recipes at initialization and names may be a one-shot iterator.
        store = Store(path)
        with store.transaction() as db:
            config = db.execute("SELECT version,start,interval,layout FROM config").fetchone()
            if config is None or config["version"] not in (1, 2, 3):
                raise DecodeError("unsupported Replay history version")
            version = config["version"]
            if level is None:
                level = "adaptive" if version >= 2 else "balanced"
            elif (level == "adaptive") != (version >= 2):
                raise ValueError("level=%r is incompatible with Replay history v%d. "
                                 "Omit level to keep the recorded format." % (level, version))
            if version == 2:
                level = "adaptive2"  # keep a history of Replay 1.3 readable by that version
            self = cls(store.root, optimizer, names, level, threads, training)
            _, self._start, self._interval, self._layout = config
            self._store.load_policy(db)
            if has_table(db, "training_config"):
                version = db.execute("SELECT version FROM training_config").fetchone()
                if version is None or version[0] not in (1, 2):
                    raise DecodeError("unsupported Replay training context version")
                self._tracks_training = True
            self._name = branch
            self._cursor = tip(db, branch)
            if self._rec is not None:
                self._check_layout()
                if resume is False:
                    self._select(branch, self._store.read(db, branch, None, threads), db=db)
        if resume:
            self.recovery = recover(self)
        return self

    def verify(self, branch=None):
        """Check every step of a branch without changing the cursor.

        Return a list with one dict for each step: step, valid, and reason, which is None for a good step. A step with
        NaN or infinity in its state is reported too.
        """
        self._require_idle()
        return inspect_history(self, branch)

    def metrics(self, step=None):
        """Retrieve scalar metrics for a recorded step (default cursor)."""
        with self._store.transaction() as db:
            _, row = self._store._target(db, self.name, self.step if step is None else step)
            return json.loads(annotation(db, row["node"]).metrics or "{}")

    def log_metrics(self, metrics):
        """Merge late scalar observations into the current tip, including its shared aliases."""
        self._require_idle()
        values = prepare_metrics(metrics, None)
        if values is None:
            raise TypeError("metrics must be a mapping")
        with self._store.transaction(write=True) as db:
            self._parent(db)
            node = self._cursor[1]
            old = annotation(db, node)
            merged = json.loads(old.metrics or "{}")
            merged.update(json.loads(values))
            self._read_extra(db, node)
            if has_table(db, "annotations"):
                db.execute("DELETE FROM annotations WHERE node=?", (node,))
            save_annotation(db, node, prepare_metrics(merged, None), old.training, old.update_settings)

    def guard(self, **options):
        """Return a TrainingGuard, which refuses bad updates and goes back to a good step. The options are listed there."""
        from ._guard import TrainingGuard
        return TrainingGuard(self, **options)

    def events(self):
        """List recorded training incidents on all branches."""
        from ._guard import events
        return events(self)

    def storage(self):
        """Report actual disk usage, deduplication, and full-state byte counts."""
        return storage(self)

    def restore_many(self, steps, *, branch=None, workers=2):
        """Read a dict of independent NumPy snapshots without moving the cursor."""
        self._require_idle()
        return restore_many(self, steps, branch=branch, workers=workers)

    def compact(self, destination, *, keep_last=None, max_bytes=None, branch=None):
        """Copy a bounded suffix to a new history without changing the source."""
        from ._retention import compact
        return compact(self, destination, keep_last=keep_last, max_bytes=max_bytes, branch=branch)

    def rolling_writer(self, destination, *, keep_last=None, max_bytes=None):
        """Start an independent continuation with explicit retention limits."""
        from ._retention import RollingWriter
        return RollingWriter(self, destination, keep_last=keep_last, max_bytes=max_bytes)

    def dashboard(self, path, *, verify=False):
        """Write a standalone interactive HTML report containing no model tensors."""
        from ._dashboard import render
        page = render(self, verify=verify)
        path = Path(path)
        with path.open("x", encoding="utf-8") as f:
            f.write(page)
        return path

    @property
    def compression_level(self):
        """Active writer level, or the default for this format on an unbound reader."""
        if self._store.version >= 2:
            return "adaptive"
        return "balanced" if self._rec is None else self._rec.level

    @property
    def name(self):
        """Active branch name."""
        return self._name

    @property
    def step(self):
        """Currently selected step, which may precede the branch tip."""
        return self._cursor[0]

    @property
    def head(self):
        """Latest committed step on this branch."""
        with self._store.transaction() as db:
            return tip(db, self.name)[0]

    def branches(self):
        """Map each branch name, including rollback backups, to its latest step."""
        with self._store.transaction() as db:
            return dict(db.execute("SELECT branch,max(step) FROM history GROUP BY branch"))

    def _check_layout(self):
        rec = self._rec
        if rec._layout() != rec._params or _layout(rec) != self._layout:
            raise ValueError("optimizer, parameter groups, names, shapes or modes differ from this history")

    def _apply(self, state, settings):
        rec = self._rec
        self._check_layout()
        groups = json.loads(settings)
        if len(groups) != len(rec.opt.param_groups):
            raise DecodeError("inconsistent optimizer group count")
        for saved in groups:
            if "betas" in saved:
                saved["betas"] = tuple(saved["betas"])
        # Restore group options as well, including when a failed step changed them.
        previous = [dict(g) for g in rec.opt.param_groups]
        try:
            for group, saved in zip(rec.opt.param_groups, groups):
                group.update(saved)
            apply_state(rec.opt, state, self._names)
        except BaseException:
            for group, original in zip(rec.opt.param_groups, previous):
                group.clear()
                group.update(original)
            raise
        rec.opt.zero_grad(set_to_none=True)

    def _read_extra(self, db, node):
        blob = annotation(db, node).training
        if self._tracks_training and blob is None:
            raise DecodeError("missing TrainingState at node %s" % node)
        return blob

    def _undo(self, state, settings, blob):
        self._apply(state, settings)
        if self._training is not None:
            self._training.restore(blob)

    def _select(self, name, entry, *, db=None):
        cursor, state, settings = entry
        if db is None and self._rec is not None:
            with self._store.transaction() as connection:
                return self._select(name, entry, db=connection)
        if self._rec is not None:
            blob = self._read_extra(db, cursor[1])
            if self._training is None:
                self._apply(state, settings)
            else:
                old, options = self._rec.state(), _settings(self._rec)
                grads = [p.grad for _, p in self._names]
                self._apply(state, settings)
                try:
                    self._training.restore(blob)
                except BaseException:
                    self._apply(old, options)
                    for (_, p), grad in zip(self._names, grads):
                        p.grad = grad
                    raise
            self._training_blob = blob
        # The returned arrays belong to the caller and may be edited freely.
        self._cache = None
        self._name, self._cursor = name, cursor
        return state

    def _require_idle(self):
        if self._writer_lock.locked():
            raise RuntimeError("wait for explore() or async_writer() to finish before using this handle")

    def _before_update(self):
        if self._rec is None:
            raise RuntimeError("open the history with an optimizer to record updates")
        if self._training is None and self._tracks_training:
            raise RuntimeError("reopen with training=TrainingState(...) to continue this history")
        self._check_layout()
        return _settings(self._rec)

    def _parent(self, db):
        if tip(db, self.name) != self._cursor:
            raise RuntimeError("not at the current tip: restore(), branch() or rollback() first")
        return db.execute("SELECT base,digest,settings FROM nodes WHERE id=?", (self._cursor[1],)).fetchone()

    def _cached_parent(self, row):
        """Only reuse private snapshots tied to this exact committed index entry."""
        if self._cache is None:
            return None
        cursor, digest, settings, state = self._cache
        if (cursor, digest, settings) != (self._cursor, row["digest"], row["settings"]):
            raise DecodeError("the recorded parent changed: restore() before recording")
        return state

    def _capture_update(self, previous, number, settings, digest, timer=None):
        # A borrowed CPU view must never reach the optimizer update. The private
        # snapshot doubles as the rollback copy and the encoder's reference.
        live, grads, meta = self._rec._capture(full=True, borrow=previous is not None)
        if timer:
            timer.mark("capture")
        if not grads:
            raise RuntimeError("record() needs gradients: call backward() first")
        if previous is None:
            matches = self._store.fingerprint(live, number, settings, self._threads) == digest
            previous = live
        else:
            matches = _same_state(previous, live)
        if not matches:
            raise RuntimeError("unrecorded tensor changes: restore() before recording")
        if timer:
            timer.mark("verify")
        return previous, grads, meta

    def _advance(self, prev, grads, meta, timer=None, *, metrics=None, after_step=None):
        """Run on the trainer. The returned encoder closes over CPU snapshots only."""
        rec = self._rec
        used = _settings(rec) if after_step is not None else None
        rec.opt.step()
        if after_step is not None:
            after_step()
        return self._finish_update(prev, grads, meta, timer, metrics=metrics, used=used)

    def _finish_update(self, prev, grads, meta, timer=None, *, metrics=None, used=None):
        """Capture a completed update, including one performed by a trainer hook."""
        rec = self._rec
        new = rec.state()
        blob = self._training.capture() if self._training is not None else None
        if timer:
            timer.mark("update_snapshot")
        groups = rec._groups(prev, grads, meta, new)
        # A hook modifying inactive parameters cannot be encoded by a gradient-only step.
        if any(not _same_state({k: prev[k]}, {k: new[k]}) for k in prev if k not in grads):
            raise RuntimeError("an optimizer hook changed a parameter without a gradient")
        encode = partial(_encode_parts, rec.kind, groups, prev, grads, new,
                         rec.level, rec.threads, self._store.adaptive)
        return _Update(new, _settings(rec), encode, blob, metrics, used)

    def _checkpoint(self, number):
        return self._interval > 0 and (number - self._start) % self._interval == 0

    def _append(self, db, base, number, new, settings, encode, training, metrics, update_settings,
                timer=None, prepared=None, sync_directory=True):
        def encode_delta():
            if timer:
                timer.mark("checksum_outside_encode")
            payload = encode()
            if timer:
                timer.mark("encode")
            return payload

        if self._checkpoint(number):
            base = number
        if timer:
            timer.mark("prepare")
        node, digest = self._store.append(db, self.name, number, self._cursor[1], base, new, settings,
                                          encode_delta, self._threads, timer, prepared, sync_directory=sync_directory)
        save_annotation(db, node, metrics, training, update_settings)
        return node, digest

    def grouped_writer(self):
        """Commit a short synchronous block of updates in one SQLite transaction."""
        from ._group import grouped_writer
        return grouped_writer(self)

    @contextmanager
    def async_writer(self, *, max_pending=2, commit_every=1):
        """Yield a bounded, ordered background writer and drain it before exit.

        Call writer.record() in place of optimizer.step(). Its return value is
        the live step. Use writer.flush() for a durability barrier. While the
        context is active, this handle's step tracks completed commits.
        With commit_every > 1, publish entire groups atomically. flush()
        and context exit commit a final partial group. At most max_pending
        accepted steps can be lost on process exit.
        """
        if type(max_pending) is not int or max_pending < 1:
            raise ValueError("max_pending must be a positive integer")
        if type(commit_every) is not int or not 1 <= commit_every <= max_pending:
            raise ValueError("commit_every must be an integer between 1 and max_pending")
        if not self._writer_lock.acquire(blocking=False):
            raise RuntimeError("an async_writer or explore operation is already active on this history")
        try:
            self._before_update()
            with self._store.transaction() as db:
                parent = self._parent(db)
            self.last_record_ms = None
            writer = AsyncWriter(self, max_pending, parent, commit_every)
            self._cache = None
            try:
                yield writer
            finally:
                writer._close()
        finally:
            self._writer_lock.release()

    @contextmanager
    def gpu_writer(self, *, max_pending=2, gradient=True):
        """Yield a background writer that codes the gradients on the GPU and drain it before exit.

        For AdamW(fused=True) with all parameters on one CUDA device, and a history of level="adaptive". Use
        writer.record() in place of optimizer.step(). In a settled run little more than the coded gradient is copied
        to the host, except at periodic checkpoints. The steps are ordinary ones: any CPU restores them.
        Every update is compared with the recorded recipe by 64-bit checksums. A step that differs is stored as a full
        state, copied at the next call. So change parameters only in after_step.
        The first step of a new optimizer, and a PyTorch version with another recipe, use the CPU path.
        At most max_pending accepted steps can be lost on process exit. After an error the optimizer returns to the
        last stored step.

        gradient=False, here or in one record() call, stores a step without its gradient: only checksums of the new state, a few
        kilobytes. restore() cannot return to such a step, but recompute() can: it trains it again and checks that every
        bit agrees. This suits training that repeats exactly. Use checkpoint_interval to limit the way back.
        """
        from ._gpu import GpuWriter
        if type(max_pending) is not int or max_pending < 1:
            raise ValueError("max_pending must be a positive integer")
        if not self._writer_lock.acquire(blocking=False):
            raise RuntimeError("another writer or explore operation is already active on this history")
        try:
            self._before_update()
            with self._store.transaction() as db:
                parent = self._parent(db)
            self.last_record_ms = self._cache = None
            writer = GpuWriter(self, max_pending, parent, gradient)
            try:
                yield writer
            finally:
                writer._close()
        finally:
            self._writer_lock.release()

    def record(self, *, profile=False, metrics=None, after_step=None):
        """Run exactly one optimizer update, commit it, and return its step number.

        Refuse stale writers and unrecorded changes before updating the optimizer.
        If the update or publication fails, restore the pre-step tensors.
        Supply scalar metrics and an optional zero-argument after_step hook
        (e.g. scheduler.step), run before capturing the new training state.
        With profile=True, expose wall-clock phases in last_record_ms on success.
        Any new attempt clears the previous timing report.
        """
        self._require_idle()
        self.last_record_ms = None
        metrics = prepare_metrics(metrics, after_step)
        return self._record(_RecordTimer() if profile else None, metrics, after_step)

    def _record(self, timer, metrics, after_step):
        settings = self._before_update()
        number = check_number(self.step + 1)
        updated = False
        try:
            with self._store.transaction(write=True) as db:
                row = self._parent(db)
                if timer:
                    timer.mark("preflight")
                prev, grads, meta = self._capture_update(
                    self._cached_parent(row), self.step, row["settings"], row["digest"], timer)
                updated = True
                update = self._advance(prev, grads, meta, timer, metrics=metrics, after_step=after_step)
                node, digest = self._append(db, row["base"], number, *update, timer=timer)
        except BaseException:
            if updated:
                self._undo(prev, settings, self._training_blob)
            raise
        self._training_blob = update.training
        self._cursor = (number, node)
        self._cache = (self._cursor, digest, update.settings, update.state)
        if timer:
            timer.mark("commit")
            self.last_record_ms = dict(timer.ms, total=sum(timer.ms.values()))
        return number

    def restore(self, step=None, *, device=None):
        """Select a step (default tip), apply it if bound, and return its NumPy state.

        device: "cuda" lets the GPU apply the recorded steps, "cpu" the CPU. The result is the same. The default is the GPU
        if the parameters of a bound optimizer are there. If the state does not fit into the free video memory, it goes through the GPU in slices.
        """
        self._require_idle()
        usual = self._store.device
        if device is not None:
            kind = "cuda" if type(device) is int else str(device).split(":")[0]
            if kind not in ("cuda", "cpu"):
                raise ValueError("device must be a CUDA device or \"cpu\", not %r" % (device,))
            self._store.device = device if kind == "cuda" else None
        try:
            with self._store.transaction() as db:
                entry = self._store.read(db, self.name, step, self._threads)
        finally:
            self._store.device = usual
        return self._select(self.name, entry)

    def recompute(self, step=None, *, train_step):
        """Return to a step (default tip) that was recorded without its gradient, by training again. Return its number.

        Starts from the nearest state on the way that restore() can read. train_step(number) computes the gradients of that
        absolute step, exactly as in training. Replay owns zero_grad and optimizer.step, sets the recorded optimizer
        settings and a TrainingState, and compares the checksums of all tensors after every step. If the training does not
        repeat exactly, it returns to the last stored state and raises NotRepeatable with the step and the tensors.
        """
        from ._recompute import recompute
        self._require_idle()
        return recompute(self, step, train_step)

    @contextmanager
    def _trial_context(self):
        if self._training is None:
            yield
            return
        original = self._training.capture()
        try:
            yield
        finally:
            self._training.restore(original)

    def _trial_worker(self, name, anchor):
        worker = type(self)(self._store.root, self._rec.opt, self._names, self._rec.level,
                            self._threads, training=self._training)
        worker._layout, worker._start, worker._interval = self._layout, self._start, self._interval
        worker._store.adaptive = self._store.adaptive
        worker._store.max_chain_bytes = self._store.max_chain_bytes
        worker._select(name, anchor)
        return worker

    def optimize(self, step, *, search_space, horizon, train_step, evaluate,
                 mode="min", batches=None, max_trials=32, adopt=False, strategy="grid",
                 seed=0, prune_every=None, prune_margin=0.0):
        """Run grid or Bayesian trials. Optionally prune weak runs and adopt the winner."""
        if type(adopt) is not bool:
            raise ValueError("adopt must be a boolean")
        if not self._writer_lock.acquire(blocking=False):
            raise RuntimeError("an async_writer or explore operation is already active on this history")
        try:
            result = optimize(self, step, search_space, horizon, train_step, evaluate,
                              mode, batches, max_trials, strategy=strategy, seed=seed,
                              prune_every=prune_every, prune_margin=prune_margin)
            if adopt:
                name = result.best_branch
                with self._store.transaction() as db:
                    entry = self._store.read(db, name, None, self._threads)
                    if (entry[0][0] != step + horizon or not db.execute(
                            "SELECT 1 FROM trials WHERE node=? AND score=?",
                            (entry[0][1], result.best_score)).fetchone()):
                        raise RuntimeError("the selected trial changed before adoption")
                    self._select(name, entry, db=db)
        finally:
            self._writer_lock.release()
        return result

    def explore(self, step, *, learning_rates, horizon, train_step, evaluate,
                mode="min", batches=None):
        """Train one persistent branch per learning rate from a recorded step.

        train_step(number) computes gradients for the next absolute step.
        With batches, train_step(number, batch) receives a fresh copy of the
        same item for each rate. Replay owns zero_grad, optimizer.step and
        recording. evaluate() returns a final scalar under torch.no_grad().
        Use checkout(result.best_branch) to adopt a winning continuation.
        """
        if not self._writer_lock.acquire(blocking=False):
            raise RuntimeError("an async_writer or explore operation is already active on this history")
        try:
            return explore(self, step, learning_rates, horizon, train_step, evaluate, mode, batches)
        finally:
            self._writer_lock.release()

    def what_if(self, step, *, lr):
        """Preview one recorded update at a common learning rate as a NumPy state.

        Reuses the stored gradient without changing the cursor, optimizer or files.
        Changed groups use the CPU recipe without the original corrections. Full
        checkpoints have no gradient and cannot be previewed.
        """
        self._require_idle()
        return preview(self._store, self.name, check_number(step), self._threads, self._layout, lr)

    def diff(self, first, second, *, other_branch=None):
        """Compare two recorded states without touching the live optimizer or cursor.

        Return a dict: parameters, changed (both count weights only), and tensors[name][part] with status, total, changed,
        max_abs and mean_abs. The parts are w, m, v and step for Adam, w and buf for SGD. Bits are compared, not values.
        other_branch: the branch of the second step.
        """
        self._require_idle()
        with self._store.transaction() as db:
            branch = self.name if other_branch is None else other_branch
            a, b = self._store.read_pair(db, self.name, check_number(first),
                                         branch, check_number(second), self._threads)
        return diff_states(a, b)

    def checkout(self, name):
        """Switch to an existing branch at its latest step."""
        self._require_idle()
        with self._store.transaction() as db:
            entry = self._store.read(db, name, None, self._threads)
        return self._select(name, entry)

    def branch(self, step=None, name=None):
        """Create and select a branch at step (default cursor). Return its name."""
        self._require_idle()
        if name is None:
            name = "branch-" + uuid4().hex[:12]
        if self._rec is not None:
            self._check_layout()
        with self._store.transaction(write=True) as db:
            entry = self._store.read(db, self.name, self.step if step is None else step, self._threads)
            if step is None and entry[0] != self._cursor:
                raise RuntimeError("the selected step has been replaced: restore() first")
            copy_branch(db, self.name, name, entry[0][0])
            self._select(name, entry, db=db)
        return name

    def rollback(self, step=None):
        """Move this branch back to step, or back one update. Return the old tip's backup branch."""
        self._require_idle()
        if self._rec is not None:
            self._check_layout()
        with self._store.transaction(write=True) as db:
            head, node = tip(db, self.name)
            if (head, node) != self._cursor:
                raise RuntimeError("restore the current tip before rolling back")
            target = head - 1 if step is None else check_number(step)
            if not self._start <= target < head:
                raise ValueError("rollback needs an earlier recorded step")
            entry = self._store.read(db, self.name, target, self._threads)
            backup = "backup-%d-%s" % (head, uuid4().hex[:12])
            copy_branch(db, self.name, backup, head)
            db.execute("DELETE FROM history WHERE branch=? AND step>?", (self.name, target))
            self._select(self.name, entry, db=db)
        return backup
