# Integrations

The adapters import each framework only when requested. Install the framework
you use in the same Python environment as Replay. The core package has no
dependency on a trainer, a hosted tracker or a notebook server.

## Hugging Face Transformers

Pass the callback to a PyTorch Trainer with a supported optimizer, such as
AdamW. Start with a new or empty history directory.

```python
from mlcodec_replay import integrations

callback = integrations.transformers_callback("trainer-history", checkpoint_interval=50)
trainer.add_callback(callback)
try:
    trainer.train()
finally:
    callback.close()

print(callback.run.head, callback.run.metrics())
```

The callback records the actual optimizer update and commits the result
at `on_step_end`. Finite scalar entries from `on_log` are merged into the
matching current step. The trainer controls logging frequency. A loss
averaged across multiple updates remains an average.

## PyTorch Lightning

```python
from lightning.pytorch import Trainer
from mlcodec_replay import integrations

callback = integrations.lightning_callback("lightning-history")
trainer = Trainer(callbacks=[callback], devices=1, precision="32-true", logger=False)
try:
    trainer.fit(model, train_dataloaders=loader)
finally:
    callback.close()
```

Use automatic optimization with one optimizer. If the optimizer receives a
closure, Replay captures gradients after the closure finishes backward and
clipping. On a batch that advances the optimizer, the callback records finite
scalar entries returned by the training step, including the normalized
`loss` if supplied. A batch without an optimizer step creates no entry.
For other observations, use `run.log_metrics({"validation_mse": value})`
on the current tip. This updates the same node on all branches that share it.

### Trainer boundaries

- Use one process, dense FP32 parameters and an ordinary PyTorch AdamW, SGD
  or zero-weight-decay Adam. Sharded, skipped, mixed-precision and multiple
  updates per callback step are outside the supported contract.
- The trainer owns `optimizer.step()`. Do not call `run.record()`, start an
  async writer, change branches or run a search while the callback is attached.
  `close()` detaches the hook and undoes any captured, unfinished update.
  A write failure is raised to the caller. Stop that trainer and restart from
  the last valid step. Its own loop counters may have already advanced.
- The history starts at the trainer's current global step. Pass additional
  `Replay.create` options, such as `training=TrainingState(model)`, when
  creating a new history. The default tracks the optimizer and its parameters.
  Reopening an existing history requires supplying an already bound Replay
  handle using the same optimizer, parameters and step as the trainer.
  Replay does not reconstruct the framework's data loaders, callbacks,
  trainer checkpoints or events outside the captured update.
- The adapter tests use real PyTorch optimizers and simulated framework
  callback events. Verify a short training run against your framework version
  before starting a large experiment.

## TensorBoard, MLflow and Weights & Biases

Export a range of committed observations from one branch without changing
the training cursor. The step bounds are inclusive. Empty steps are skipped.
The return value is the number of steps exported, regardless of the number
of destination clients.

```python
from torch.utils.tensorboard import SummaryWriter
from mlcodec_replay import Replay, integrations

run = Replay.open("trainer-history")
with SummaryWriter("runs/replay-main") as writer:
    count = integrations.export_metrics(run, branch="main", start=0, stop=100,
                                        tensorboard=writer, prefix="train/")
print(count)
```

Pass the MLflow module inside an active run, or a fresh W&B run.
The following examples write locally.

```python
from pathlib import Path
import mlflow
import wandb

mlflow.set_tracking_uri("sqlite:///" + (Path.cwd() / "replay-tracking.db").as_posix())
with mlflow.start_run():
    integrations.export_metrics(run, mlflow=mlflow)

with wandb.init(project="replay", mode="offline") as experiment:
    integrations.export_metrics(run, wandb=experiment)
```

Only metric names, values and step numbers reach the supplied clients.
Replay does not start a tracking session or log in. The clients decide where
data goes, including any configured remote services. Use a separate W&B
run per branch so that steps stay increasing. Choose metric names supported
by each tracker. Client exceptions propagate and earlier writes may persist.

## Jupyter and Colab

```python
from IPython.display import display
from mlcodec_replay import Replay, integrations

run = Replay.open("trainer-history")
display(integrations.notebook(run, verify=True, height=900))
```

The output embeds a read-only dashboard inside a sandboxed iframe. The
notebook must support scripted HTML output. The report includes metric
values and branch names. If your viewer blocks scripts, export the same
report with `run.dashboard("inspection.html", verify=True)` and open the
new file in a browser.

---

Previous: [Settings search](search.md) · [All pages](README.md) · Next: [Distributed training](distributed.md)
