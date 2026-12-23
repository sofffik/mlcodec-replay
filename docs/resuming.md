# Resuming

Create the history with `training=TrainingState(...)` to capture the state
that determines the **next** batch and forward pass. Rebuild the same model,
optimizer and components in the new process, then pass them to `Replay.resume`.
The example below simulates a restart by constructing fresh objects twice.

```python
import torch
from mlcodec_replay import Replay, TrainingState

def train_until(open_history, end):
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 8), torch.nn.BatchNorm1d(8),
        torch.nn.Dropout(0.2), torch.nn.Linear(8, 1),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.StepLR(opt, step_size=3, gamma=0.8)
    data = torch.Generator().manual_seed(42)
    training = TrainingState(model, scheduler=schedule, generators={"data": data})
    run = open_history("restart-run", opt, model.named_parameters(), training=training)
    for _ in range(run.step + 1, end + 1):
        opt.zero_grad(set_to_none=True)
        batch = torch.randn(16, 4, generator=data)
        loss = (model(batch) - batch[:, :1]).square().mean()
        loss.backward()
        run.record(metrics={"loss": loss.item()}, after_step=schedule.step)
    return run

torch.manual_seed(7)
train_until(Replay.create, 5)          # first process, new directory
run = train_until(Replay.resume, 10)   # run only this call after a restart
print(run.recovery, run.name, run.step)
print(run.metrics(step=6))
```

In this example `record` runs the optimizer once, calls the supplied
`after_step()` and captures the updated training state. Pass the scheduler
method itself. Calling it again would advance the schedule twice.
The saved loss in this example is the **pre-update** loss for that batch.
Metric names must be nonempty strings and values finite real scalars. Use
`.item()` for a scalar tensor. `run.metrics()` returns the selected step's
values as floats, or an empty dictionary for a step without metrics.

## What comes back

| State | How to record it |
| --- | --- |
| Weights, Adam moments and counters or SGD momentum, optimizer group settings | Supply the live optimizer and consistent parameter names. |
| Module training flags, registered buffers, Python and NumPy global RNGs, default Torch CPU RNG and CUDA RNGs on model devices | Bind `TrainingState(model)` from the initial step. |
| Scheduler and data position | Pass `scheduler=` and a stateful `sampler=` with `state_dict()` and `load_state_dict()`. The sampler must track the next batch to consume. |
| Extra Torch random generators | Pass the same names and devices via `generators={"data": generator}` on both calls. |

Use a scheduler bound to the same optimizer. State dictionaries can contain
supported scalars, lists, tuples, mappings, numeric NumPy arrays and dense
tensors. Component loaders receive tensors on CPU. Each step stores a
separate snapshot of this additional state, so large buffers or sampler
permutations can increase storage substantially.

Keep your model code, dataset, input ordering and software environment
available. If the optimizer owns only part of the model, load the same
frozen parameters separately. Replay cannot infer a data loader's prefetched batches, worker
state, external services, custom NumPy generators or gradient scaler state.
Supply a matching `training=` context to continue writing a history created
with one. An optimizer-only history cannot recover missing training state retroactively.
Bitwise equality of future updates also depends on deterministic kernels.

## How recovery selects a step

`run.verify(branch="main")` returns diagnostics with `step`, `valid` and
`reason` without applying tensors or moving the cursor. `Replay.resume()`
scans the requested branch, checks the chain and checksums, and selects the
latest usable state with finite weights and optimizer tensors. A damaged
delta breaks the chain until an independent full checkpoint. An earlier
error can therefore coexist with a usable tip.

- A healthy tip keeps the original branch. If the tip is unusable, Replay
  starts a `recovery-…` branch at the latest verified step and preserves the
  source for investigation. Pass `branch=` on later resumes to continue that fork.
- `run.recovery` reports `source`, `branch`, `requested_step`, `step` and
  `reason`. If no step is usable, `resume` raises `DecodeError`. An incompatible
  optimizer or training context must be corrected before continuing.
- Recovery runs when your application calls `resume`. A job scheduler or
  process supervisor must relaunch a stopped trainer. A high validation loss
  alone does not trigger recovery in `resume`. Use [a training guard](guard.md)
  for automatic retry policies during training or `rollback()` for a manual decision.

---

Previous: [Restoring, comparing and branching](restoring.md) · [All pages](README.md) · Next: [Dashboard](dashboard.md)
