"""Optional framework callbacks and explicit metric destinations for Replay.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
from collections.abc import Mapping
import html
import json
import math
from numbers import Real

from ._history import Replay
from ._metadata import annotation, prepare_metrics
from ._store import check_number, tip


def _series(run, branch, start, stop):
    """Read a consistent selection. Release the read lock before calling any SDK."""
    if start is not None:
        check_number(start)
    if stop is not None:
        check_number(stop)
    if start is not None and stop is not None and start > stop:
        raise ValueError("start must be at most stop")
    with run._store.transaction() as db:
        last, _ = tip(db, branch)
        rows = db.execute("""SELECT step,node FROM history WHERE branch=?
                             AND step BETWEEN ? AND ? ORDER BY step""",
                          (branch, start or 0, last if stop is None else stop))
        result = []
        for step, node in rows:
            metrics = annotation(db, node).metrics
            if metrics and metrics != "{}":
                result.append((step, json.loads(metrics)))
    return result


def export_metrics(run, *, tensorboard=None, mlflow=None, wandb=None, branch=None,
                   start=None, stop=None, prefix=""):
    """Send an inclusive range to caller-provided clients. Return the number of steps sent.

    Pass a TensorBoard SummaryWriter, the MLflow module inside an active run,
    and/or a W&B Run. This function never starts a tracker, signs in or uploads
    weights. Use a fresh W&B run for each branch to keep steps increasing.
    """
    if tensorboard is None and mlflow is None and wandb is None:
        raise ValueError("supply at least one metric destination")
    if not isinstance(prefix, str):
        raise TypeError("prefix must be a string")
    if mlflow is not None and mlflow.active_run() is None:
        raise RuntimeError("start an MLflow run before exporting metrics")
    series = _series(run, run.name if branch is None else branch, start, stop)
    if wandb is not None and series and getattr(wandb, "step", 0) > series[0][0]:
        raise ValueError("W&B step already passed the requested range, use a fresh run")
    for step, metrics in series:
        values = {prefix + name: value for name, value in metrics.items()}
        if tensorboard is not None:
            for name, value in values.items():
                tensorboard.add_scalar(name, value, global_step=step)
        if mlflow is not None:
            mlflow.log_metrics(values, step=step)
        if wandb is not None:
            wandb.log(values, step=step, commit=True)
    return len(series)


def notebook(run, *, verify=False, height=900):
    """Return a sandboxed, self-contained IPython display object."""
    if type(height) is not int or height < 1:
        raise ValueError("height must be a positive integer")
    from IPython.display import HTML
    from ._dashboard import render
    page = html.escape(render(run, verify=verify), quote=True)
    return HTML('<div style="width:100%"><iframe title="MLCodec Replay" sandbox="allow-scripts" '
                f'style="width:100%;border:0" height="{height}" srcdoc="{page}"></iframe></div>')


def _scalars(values):
    # Trainer logs may include strings, histograms, nested results and batches.
    metrics = {}
    for key, value in (values or {}).items():
        if not isinstance(key, str) or not key.strip():
            continue
        if getattr(value, "ndim", None) == 0 and callable(getattr(value, "item", None)):
            value = value.item()
        if isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value):
            metrics[key] = float(value)
    return metrics


class _Observer:
    """Observe one real optimizer update, then publish at the framework's end-of-step hook."""

    def __init__(self, target, options):
        super().__init__()
        self.run = target if isinstance(target, Replay) else None
        if self.run is not None and options:
            raise ValueError("creation options require a new history path")
        self._target, self._options = target, options
        self._hook = self._pending = self._last_commit = None

    def _begin(self, model, optimizer, step, world_size):
        if world_size != 1:
            raise ValueError("Replay trainer callbacks require a single process")
        if self._hook is not None:
            raise RuntimeError("callback is already active")
        # Accelerate may pass its AcceleratedOptimizer rather than the wrapped optimizer.
        optimizer = getattr(optimizer, "optimizer", optimizer)
        if optimizer is None:
            raise ValueError("trainer must have an optimizer")
        if self.run is None:
            self.run = Replay.create(self._target, optimizer, model.named_parameters(),
                                     start_step=step, **self._options)
        run = self.run
        run._require_idle()
        if run._rec is None or optimizer is not run._rec.opt:
            raise ValueError("bind Replay to the same optimizer as the trainer")
        if step != run.step or run.step != run.head:
            raise ValueError("trainer global_step must match the current Replay tip")
        run._before_update()
        self._last_commit = None
        self._hook = optimizer.register_step_pre_hook(self._before_step)

    def _before_step(self, optimizer, args, kwargs):
        if self._pending is not None:
            raise RuntimeError("multiple optimizer updates in one trainer step")
        # Lightning's automatic optimization can run backward and clipping
        # inside the optimizer closure. Read those gradients only afterwards.
        closure = kwargs.get("closure", args[1] if len(args) > 1 else None)
        if closure is None:
            self._capture()
            return

        def observed(*a, **kw):
            result = closure(*a, **kw)
            self._capture()
            return result

        if "closure" in kwargs:
            return args, dict(kwargs, closure=observed)
        return (args[0], observed, *args[2:]), kwargs

    def _capture(self):
        run = self.run
        if not run._writer_lock.acquire(blocking=False):
            raise RuntimeError("another operation is active on this history")
        try:
            settings = run._before_update()
            with run._store.transaction() as db:
                parent = run._parent(db)
                state = run._capture_update(run._cached_parent(parent), run.step,
                                            parent["settings"], parent["digest"])
            self._pending = (state, settings, parent["digest"])
        except BaseException:
            run._writer_lock.release()
            raise

    def _commit(self, number, metrics=None):
        run = self.run
        if self._pending is None:
            if number == run.step:
                return  # gradient accumulation without optimizer.step()
            raise RuntimeError("trainer advanced without an observed optimizer update")
        (prev, gradients, meta), settings, digest = self._pending
        try:
            if check_number(number) != run.step + 1:
                raise RuntimeError("trainer global_step did not increase by one")
            recorded = prepare_metrics(_scalars(metrics), None) if metrics else None
            update = run._finish_update(prev, gradients, meta, metrics=recorded, used=settings)
            with run._store.transaction(write=True) as db:
                parent = run._parent(db)
                if parent["digest"] != digest:
                    raise RuntimeError("the recorded parent changed during the optimizer update")
                node, digest = run._append(db, parent["base"], number, *update)
        except BaseException:
            self.close()
            raise
        run._training_blob = update.training
        run._cursor = (number, node)
        run._cache = (run._cursor, digest, update.settings, update.state)
        self._last_commit = run._cursor
        self._pending = None
        run._writer_lock.release()

    def close(self):
        """Remove the optimizer hook. Rewind an unfinished update after an exception."""
        if self._hook is not None:
            self._hook.remove()
            self._hook = None
        if self._pending is not None:
            (prev, _, _), settings, _ = self._pending
            self._pending = None
            try:
                self.run._undo(prev, settings, self.run._training_blob)
            finally:
                self.run._writer_lock.release()


def transformers_callback(run_or_path, **create_options):
    """Return a Hugging Face TrainerCallback that observes a single FP32 optimizer."""
    from transformers import TrainerCallback

    class ReplayTrainerCallback(_Observer, TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            self._begin(kwargs["model"], kwargs["optimizer"], state.global_step, args.world_size)

        def on_step_end(self, args, state, control, **kwargs):
            self._commit(state.global_step)

        def on_log(self, args, state, control, logs=None, **kwargs):
            if (self._hook is not None and self._pending is None
                    and self._last_commit == self.run._cursor and self.run.step == state.global_step):
                metrics = _scalars(logs)
                if metrics:
                    self.run.log_metrics(metrics)

        def on_train_end(self, args, state, control, **kwargs):
            self.close()

    return ReplayTrainerCallback(run_or_path, create_options)


def lightning_callback(run_or_path, **create_options):
    """Return a Lightning Callback for one automatically optimized FP32 model."""
    try:
        from lightning.pytorch.callbacks import Callback
    except ModuleNotFoundError as exc:
        if exc.name != "lightning":
            raise
        from pytorch_lightning.callbacks import Callback

    class ReplayLightningCallback(_Observer, Callback):
        def on_train_start(self, trainer, pl_module):
            if len(trainer.optimizers) != 1 or not pl_module.automatic_optimization:
                raise ValueError("use Lightning automatic optimization with a single optimizer")
            self._begin(pl_module, trainer.optimizers[0], trainer.global_step, trainer.world_size)

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            values = outputs if isinstance(outputs, Mapping) else {"loss": outputs}
            self._commit(trainer.global_step, values)

        def on_train_end(self, trainer, pl_module):
            self.close()

        def on_exception(self, trainer, pl_module, exception):
            self.close()

    return ReplayLightningCallback(run_or_path, create_options)
