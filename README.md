# MLCodec Replay 1.4.0

Replay remembers every step of training a neural network, so that you can go back to any of them and get exactly the same
model: every weight and all of the optimizer's memory, down to the last bit.

A full copy of a model with its optimizer takes 12 bytes per parameter. Replay stores only what changed the model, the
gradient, in compressed form: about 0.9 bytes per parameter for BF16 training and 2.4 for FP32. To go back, it repeats the optimizer's
arithmetic from the last full copy and checks the result. Nothing is rounded or left out.

**Use it when a step cannot be computed again**: the data stream is gone, the kernels are not repeatable, or the reader has
no GPU, no model code or no data. **If your training is bitwise repeatable, a snapshot every 10 to 70 steps plus
recomputation is cheaper** in storage, added time and time to return. [Full cost](docs/COST.md) has the table.

| When you need to… | Start here |
| --- | --- |
| Find the update where loss spiked | [Inspect the metric history](#open-the-local-dashboard) and compare adjacent steps with `diff()`. |
| Continue after a process stops | [Record training state](#resume-after-an-interruption) and call `Replay.resume()` in the replacement process. |
| Undo a bad update while keeping it for debugging | [Roll back or branch](#record-and-revisit-training) from a saved step. |
| Test a different learning rate on one gradient | [Preview the update](#try-another-learning-rate-without-a-second-backward-pass) with `what_if()`. |
| Choose optimizer settings on a validation set | [Run a grid search](#compare-training-branches) from the same saved step and select a winning branch. |

## The compact level and recording from the GPU

`level="adaptive"` is the compact form and the only one that can be written from the GPU.

```python
run = Replay.create("run", opt, model.named_parameters(), level="adaptive")   # opt = AdamW(..., fused=True)
with run.gpu_writer() as writer:
    for batch in batches:
        loss(batch).backward()
        writer.record()            # in place of opt.step()
```

The GPU codes the gradient and checks by 64-bit checksums that the recorded recipe gives the same state as PyTorch did. In a
settled run little more than the coded gradient is copied to the host. The second step also copies samples of the gradient,
and clipping needs a small sample in every step. The files are ordinary steps that any CPU restores. The first step of a new optimizer
takes the slower CPU path. If your PyTorch version computes AdamW in a way Replay does not know, the affected steps are
stored as full states, and after two of them the writer warns and continues on the CPU path. `gpu_writer()` needs all
parameters on one CUDA device. Up to `max_pending` accepted steps are lost if the process dies.

### Going back

`run.restore(step)` starts at the nearest full state and applies the recorded steps. If the parameters of the optimizer are on a
CUDA device, the GPU decodes and applies them, and so it does for `verify()` and `resume()`. This needs video memory for a second copy of
weights and moments. A reader without an optimizer can ask for it with `restore(step, device="cuda")`, and `device="cpu"` turns
it off. Both ways give the same bits and the same messages about damaged files: the GPU finds the first step it cannot
confirm, and the CPU applies this one step to name the reason. Without enough video memory the CPU does all of it, with a warning.

### Steps without gradient, for training that repeats exactly

If the same batch on the same machine gives the same bits again, the gradient need not be stored:

```python
run = Replay.create("run", opt, names, level="adaptive", checkpoint_interval=20, training=TrainingState(model))
with run.gpu_writer(gradient=False) as writer:
    for number, batch in enumerate(batches, 1):
        loss(batch).backward()
        writer.record()                                      # checksums only, some kilobytes

run.recompute(35, train_step=lambda number: loss(batches[number - 1]).backward())
```

`recompute()` starts from the last full state, trains again and compares the checksums of all tensors after every step. If a
step gives other bits, it raises `NotRepeatable` with the step and the names of the tensors, and the optimizer returns to that
full state. So try `recompute()` after the first few steps. If it fails, record with gradients. `record(gradient=True)`
keeps the gradient of single steps, and `restore()` works up to the first step without one. To reopen such a
history with an optimizer, pass the same `train_step` to `Replay.open()`.

A new `level="adaptive"` history needs Replay 1.4 or newer. Histories of all earlier versions can be read and continued.
The default `level="balanced"` keeps the format of 1.0.

The compact level uses three properties of real gradients, without loss: the scale changes from row to row, many rows are
nearly multiples of a few common vectors (the output table of a language model), and gradient clipping multiplies every value
by one factor.

### Recording options from 1.2

The balanced profile reduces CPU work on large FP32 corrections at a small
potential cost in storage. Keep `level=1` on creation and reopen to use the
1.1 policy on v1 histories.

The optional [background group writer](docs/STORAGE.md#background-groups)
combines several updates in one SQLite commit. Set `commit_every` only
when you can replay uncommitted batches. Synchronous `record()` and
per-step background publication remain available.

See [the 1.2 recording measurements and tradeoffs](checks/README.md#recording-performance-in-12)
for side-by-side CPU timings, disk usage and crash recovery.

## Local walkthrough and guides

[Run the local notebook](examples/Replay_Local.ipynb) after installing the package,
PyTorch and Jupyter. The Russian walkthrough injects a bad update, automatically
retries it, trains a Bayesian study and exports a ten-state suffix. It needs
no remote runtime or data service.

| Task | Guide |
| --- | --- |
| Inspect an incident, compare curves and see which layers changed | [Replay Studio](docs/STUDIO.md) |
| Automatically catch and retry a bad step, reduce LR or adjust weight decay | [Training guard](docs/GUARD.md) |
| Compare a bounded Bayesian search with an exhaustive grid and stop weak trials | [Search](docs/SEARCH.md) |
| Tune compression, checkpoint size and grouped writes, or read multiple snapshots | [Storage](docs/STORAGE.md) |
| Export a branch suffix or limit a rolling history | [Retention](docs/RETENTION.md) |
| Use Transformers, Lightning, TensorBoard, MLflow, W&B or Jupyter | [Integrations](docs/INTEGRATIONS.md) |
| Coordinate recovery across CPU data-parallel workers | [Distributed Replay](docs/DISTRIBUTED.md) |

### Inspect a real classification run

[Replay the handwritten digits experiment and run the validation suite](checks/README.md).
The report shows how the predicted digit changes at each saved step. The
example retries a rejected gradient, compares five learning rates from
one checkpoint and verifies the selected model on a held-out test set.
It runs locally with scikit-learn's bundled data.

### Earlier notebook

[Open Replay Studio in Google Colab](https://colab.research.google.com/github/sofffik/mlcodec/blob/feature/standalone-replay/replay/Replay_Studio.ipynb)
or [read the notebook](examples/Replay_Studio.ipynb). It installs a pinned
1.0.0 revision, compares six branches on CPU and exports a standalone report
and a ZIP with the example history. A separate recovery check uses CUDA when
available and CPU otherwise. The walkthrough is in Russian.

## Install

From the root of this repository, run

```bash
python -m pip install .
```

The standalone distribution is `mlcodec-replay`. Import it as `mlcodec_replay`.
It needs NumPy and builds just two native libraries, `fdl4` and `mlreplay`.
Building from source requires a C compiler (Clang or GCC, or Zig on Windows).
The x86-64 build requires FMA. For the PyTorch adapter use your existing PyTorch
installation or install with `python -m pip install ".[torch]"`.

The full package exposes the same API through `from mlcodec import replay`.
With that installation, use `python -m mlcodec.replay` wherever the examples
invoke `mlcodec-replay`. Both installations support `MLRSTEP1` and `MLRSTEP2`.
After updating a source checkout, rebuild its native libraries or reinstall
the standalone package to pick up the new CPU routines.
To make a self-contained source distribution for use outside the checkout, run
`python -m build --sdist` with the Python `build` package installed.

## Open the local dashboard

With PyTorch installed, give the CPU demo a new or empty history directory.
It trains a small regression model on synthetic electricity demand, rebuilds
the model at step 23 and checks its restored parameters, BatchNorm buffers
and Torch CPU random state. It continues to step 40, compares six AdamW
configurations from step 32 and checks the winning branch at step 52.

```bash
mlcodec-replay demo demo-history --output studio.html
```

For the same demo with adaptive compression, run
`mlcodec-replay demo adaptive-history --level adaptive -o adaptive.html`.

For the 1.1 scenario, use a second new directory. This experiment injects one
infinite gradient on a separate branch, retries with a lower learning rate,
then samples six configurations from twelve using Bayesian search. Intermediate
scores can stop weak candidates before they reach the target horizon.

```bash
mlcodec-replay demo advanced-history --advanced -o advanced.html
mlcodec-replay ui advanced-history --open
```

Open `studio.html` or `advanced.html` directly in a browser. The self-contained report works
offline. Browse metrics, compare trial scores and inspect checkpoint sizes
at export time. The report includes branch names and omits model tensors.
To inspect a growing run or create a branch from the browser, start the
local interface.

```bash
mlcodec-replay ui demo-history --port 0 --open
```

The server chooses a free port on `127.0.0.1`. Keep the printed URL private.
Anyone with access to it can inspect this history, compare steps, export
tensors, create branches and recover a damaged tip on a new branch. These operations leave the trainer's selected
step alone. Stop the server with Ctrl+C. Training and optimizer searches run
in your Python process.

### Inspect, recover and export from the command line

```bash
mlcodec-replay verify demo-history --branch main
mlcodec-replay dashboard demo-history --output checked.html --verify --branch main
mlcodec-replay restore demo-history --branch main --step 32 --output state.npz
mlcodec-replay recover demo-history --branch main
```

- `verify` checks a branch without changing it. It prints JSON and exits
  with code 1 if any check fails. `dashboard --verify` includes
  verification in a fresh HTML report. Use a new filename for each export.
- `restore` exports a NumPy base for a specific step. Read it with
  `mlcodec_replay.load_base("state.npz")`. The archive contains optimizer
  tensors and weights. Keep the history directory for branches, group
  settings, metrics and optional training state.
- `recover` selects the latest usable step and can **create a recovery branch**.
  Use the reported branch name when restarting your trainer.

Only the `demo` command requires PyTorch. From Python you can inspect an
existing run without binding a model.

```python
from mlcodec_replay import Replay

reader = Replay.open("demo-history", branch="main")
print(reader.metrics(step=32))
print([row for row in reader.verify() if not row["valid"]])
reader.dashboard("inspection.html", verify=True)
```

## Resume after an interruption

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

### What comes back on restart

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

### How recovery selects a step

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
  alone does not trigger recovery in `resume`. Use [a training guard](docs/GUARD.md)
  for automatic retry policies during training or `rollback()` for a manual decision.

## Try a branch and a rollback

With PyTorch installed, run `python -m mlcodec_replay.demo`. It trains a small CPU model,
reopens the history, changes the learning rate on a branch, rolls back and checks that the
original update is reproduced bit for bit. To keep a longer run for inspection, use

```bash
python -m mlcodec_replay.demo --steps 15001 --path demo-run
```

## Record and revisit training

`Replay.record()` calls `optimizer.step()` exactly once. Use it in place of that call,
after backward and any gradient clipping. The following example uses the same final
batch to isolate the effect of a change in the learning rate.

```python
import torch
from mlcodec_replay import Replay

torch.manual_seed(7)
model = torch.nn.Linear(8, 2)
opt = torch.optim.AdamW(model.parameters(), lr=0.001)
run = Replay.create("experiment", opt, model.named_parameters())

def train(batch):
    opt.zero_grad(set_to_none=True)
    model(batch).square().mean().backward()
    return run.record()

for _ in range(3):
    batch = torch.randn(16, 8)
    train(batch)

print(run.diff(2, 3)["tensors"]["weight"]["w"])
state = run.restore(step=2)
run.branch(step=2, name="slower")
opt.param_groups[0]["lr"] = 0.0001
train(batch)
print(run.diff(3, 3, other_branch="main")["changed"])

backup = run.rollback()      # back to step 2, including its learning rate
train(batch)                 # repeat the original step 3
assert run.diff(3, 3, other_branch="main")["changed"] == 0
print(run.branches())        # main, slower and the saved alternative
run.checkout(backup)         # return to the alternative update
```

Reopen a saved history with `Replay.open("experiment", opt, model.named_parameters(), branch="main")`.
This immediately loads the branch tip into the supplied optimizer. For inspection without
PyTorch, `Replay.open("experiment")` returns a handle that can restore NumPy states or
compare steps without modifying a live model.

| Operation | Result |
| --- | --- |
| `run.record()` | Update once and return the committed step number. Requires gradients and the current branch tip. |
| `run.restore(step=15000)` | Load the selected state. With a live optimizer, replace its parameters, moments, counters and saved group settings, then clear gradients. Omit the step to return to the tip. |
| `run.diff(15000, 15001)` | Count changed weights and report each tensor's changes. Pass `other_branch=` to read the second step from another branch. Does not move the cursor. |
| `run.what_if(step=15001, lr=0.006)` | Preview one recorded gradient update at another learning rate. Return a NumPy state without moving the cursor or writing a branch. |
| `run.optimize(step=15000, search_space=grid, horizon=20, train_step=train, evaluate=score)` | Score each combination on a separate branch. Pass `adopt=True` to switch to the winner. |
| `run.explore(step=15000, learning_rates=rates, horizon=100, train_step=train, evaluate=score)` | Train each candidate for 100 new updates, score it and return the best branch name and all trials. |
| `run.branch(step=15000, name="trial")` | Create and switch to a branch. Defaults to the selected step and a generated name. Returns the name. |
| `run.rollback()` | Move back one update from the branch tip, or pass an earlier `step=`. Returns a backup branch name for the complete former history. |

`run.step` is the selected position, `run.head` is the latest recorded step on `run.name`.
After restoring an older step, branch there to continue, or use `run.restore()` to go back to
the tip. A stale writer or an update outside Replay is rejected before recording.

Diff totals count just weights. Within `report["tensors"][name]`, each part reports
`status`, `total`, `changed`, `max_abs` and `mean_abs`. Counts compare bits, including NaN
payloads and signed zeros. Magnitudes use only finite pairs, including unchanged values.
A newly initialized moment is marked `added` and has no comparable magnitude.
When the two histories share a base and some updates, `diff` decodes their common
files once. It checks the index on both paths and verifies each distinct endpoint.

### Try another learning rate without a second backward pass

Use the example above to create `experiment`, then compare three versions of the third update on the same
held-out inputs. The reader only needs NumPy and the Replay native libraries.
The evaluation below uses a separate PyTorch model.

```python
import torch
from mlcodec_replay import Replay, apply_state

reader = Replay.open("experiment", branch="main")
probe_model = torch.nn.Linear(8, 2).eval()
probe_opt = torch.optim.AdamW(probe_model.parameters())
x = torch.randn(64, 8, generator=torch.Generator().manual_seed(123))
for rate in (0.0001, 0.001, 0.003):
    candidate = reader.what_if(step=3, lr=rate)
    apply_state(probe_opt, candidate, probe_model.named_parameters())
    with torch.no_grad():
        print(rate, probe_model(x).square().mean().item())
```

- `step=3` starts at step 2 and reuses the gradient saved by step 3. The scalar
  `lr` must be finite and nonnegative. It is applied to every parameter group.
  Parameters that had no gradient keep their previous state.
- Replay verifies the parent, the actual recorded update and its corrections.
  Groups whose learning rate is unchanged retain the exact recorded bits.
  For a changed group the deterministic CPU recipe predicts the new update
  without carrying over the old correction. Optimizer hooks are not rerun.
  Floating-point rounding can differ from a real update on another backend.
  If saved settings disagree with the recorded recipe, the preview is rejected.
- Full checkpoints store state only. The initial point and periodic full
  checkpoints therefore have no gradient to preview. For short experiments
  use `checkpoint_interval=0` at creation to keep every update as a delta.
  A full checkpoint can still be the starting point for the next update.
- A preview has the same array layout as `restore()`. It leaves files, gradients,
  optimizer settings and the selected step alone. To train beyond a changed
  update, branch at the preceding step and recompute gradients on that branch.
  The original future gradients belong to the original trajectory.

### Compare training branches

A learning rate that helps on one update can hurt after several more.
`what_if(step=3, lr=...)` previews the update **from 2 to 3**.
`optimize(step=3, horizon=20, ...)` trains **after step 3** and records
steps 4 through 23 with fresh gradients on each branch. A full checkpoint
can also be the starting point.

Reopen the `experiment` history from the branch example above. This grid
compares six combinations of learning rate and weight decay, for 120 new
optimizer updates. Each candidate sees the same inputs by step number and
the same held-out validation set.

```python
import torch
from mlcodec_replay import Replay

model = torch.nn.Linear(8, 2)
opt = torch.optim.AdamW(model.parameters(), lr=0.001)
run = Replay.open("experiment", opt, model.named_parameters())
validation = torch.randn(128, 8, generator=torch.Generator().manual_seed(91))

def train_step(number):
    x = torch.randn(16, 8, generator=torch.Generator().manual_seed(1000 + number))
    loss = model(x).square().mean()
    loss.backward()
    return {"loss": loss.item()}

def evaluate():
    return model(validation).square().mean().item()

result = run.optimize(
    step=3, horizon=20,
    search_space={"lr": [0.001, 0.002, 0.004], "weight_decay": [0.0, 0.1]},
    train_step=train_step, evaluate=evaluate, mode="min", max_trials=6,
)
for trial in result.trials:
    print(trial.params, trial.score, trial.branch)
print(result.best_params, result.best_score)
assert (run.name, run.step) == ("main", 3)
run.checkout(result.best_branch)
assert run.step == 23
```

By default `optimize` keeps the original branch and cursor selected.
`adopt=True` checks out the best branch automatically after scoring. The
source history remains available in either case. The winner is the best
finite score for this grid, horizon and validation set. Keep a separate
test set for the final assessment.

| Optimizer | Searchable settings applied to every group |
| --- | --- |
| AdamW | `lr`, `weight_decay`, `betas`, `eps` |
| Adam with zero weight decay | `lr`, `betas`, `eps` |
| SGD | `lr`, `weight_decay`, `momentum` |

- Supply distinct values for each axis. For example, `"betas": [(0.9, 0.99), (0.9, 0.999)]`
  tests two pairs. Replay checks the product of all axis lengths against
  `max_trials` (default 32) before creating branches. It raises if the grid
  exceeds that limit.
- Use a handle bound to a PyTorch optimizer and call between training steps.
  Replay clears gradients before `train_step(number)`, then invokes `record()`
  once. The callback computes gradients, including any clipping, and may
  return a dictionary of metrics. Leave optimizer updates and the candidate
  settings to Replay. Search does not advance a scheduler automatically.
- Alternatively, pass `batches=iter(loader)` and define
  `train_step(number, batch)`. Replay consumes exactly `horizon` batches once
  and deep-copies each for every trial, including tensors. This needs memory
  proportional to the number of batches. For large datasets, fetch the same
  data by step number inside the one-argument callback instead.
- `evaluate()` runs once per branch under `torch.no_grad()` after the last
  update. For Dropout or BatchNorm, use evaluation mode and restore the
  prior mode afterwards. Return a real scalar. The lowest finite score wins by default.
  Use `mode="max"` for higher-is-better metrics. Ties favor the earliest
  candidate. A nonfinite score or a nonfinite final weight or optimizer tensor
  disqualifies a trial. If no trial qualifies, the call raises `ValueError`.
- Trials share the verified history through the starting step. Each new
  update is committed synchronously. Budget disk space for one full
  continuation per candidate, including periodic checkpoints. Already
  committed work remains available through `branches()` if a callback fails.
- With `TrainingState`, each branch restores the starting step's buffers,
  module modes, random streams and registered components. Without it, the
  trials share a starting state for the default random generators at search
  time. Manage buffers and external state yourself in that case.
- Replay restores the caller's live model parameters, optimizer, gradients,
  default random generators and any bound training context before optional
  adoption. Avoid concurrent access to these objects during search.

For learning rates alone, use `run.explore()` with the same callbacks.
The result includes `best_lr`, `best_score` and `best_branch`. Run the
standalone CPU example with
`python -m mlcodec_replay.explore_demo --horizon 100 --path lr-study`.

### Record in the background

Use one trainer thread for each history handle. Start at the branch tip.
The writer accepts `metrics=` and `after_step=` just like `run.record()`.

```python
with run.async_writer(max_pending=2) as writer:
    for batch in batches:
        opt.zero_grad(set_to_none=True)
        model(batch).square().mean().backward()
        live_step = writer.record()  # includes optimizer.step() exactly once
    durable_step = writer.flush()   # leaving the context also waits
assert run.step == durable_step
```

To reduce commit overhead for small models, try
`run.async_writer(max_pending=8, commit_every=4)`. A group becomes visible
together after four steps or an earlier flush. Eight queued updates can
use substantial RAM on a large model.

The trainer takes CPU snapshots and runs the optimizer. One background
writer publishes steps in order. With at least two queue slots and a spare CPU
worker, Replay can compress the next large delta while the writer syncs the
preceding one. Neither worker touches live tensors. The next forward and
backward passes can overlap this work. The queue includes the write in
progress. At capacity, `writer.record()` waits before updating the optimizer.
Start with a limit of one or two. Each pending dense AdamW update can retain a
full gradient and optimizer snapshot in host memory, in addition to the preceding
state and temporary buffers. Neighboring jobs share their common snapshot.
A compressed payload can also remain in memory until its turn to commit.

- `writer.step` tracks the latest accepted update. `writer.committed_step` and
  `run.step` track completed commits. `writer.pending` counts unfinished writes.
- `writer.flush()` waits for every queued step and returns the committed number.
  Use it before marking related external training state as saved. Context exit
  drains accepted updates even if the training loop raises.
- On a write failure the worker discards queued successors. The next
  `writer.record()`, `writer.flush()` or context exit raises the error and restores
  live parameters, optimizer state, saved group options and any bound
  `TrainingState` to the last successful commit. Leave the failed context
  before retrying. Rewind any untracked data loaders or random streams yourself.
- An abrupt process stop can lose up to `max_pending` accepted updates. Reopen
  with `Replay.resume` to check the committed index. Unpublished files are
  ignored. Keep synchronous `run.record()` if every returned step must be durable.
- Exit the writer before calling `run.record()`, `restore`, `diff`, `what_if`, `explore`,
  `optimize`, `verify`, `branch`, `checkout` or `rollback`. A separate reader can inspect the committed history.
  Use only one writer per branch. A competing commit is detected at publication.

From a checkout, compare the three training modes with the same model and inputs.
The benchmark verifies every recorded step against plain AdamW. Elapsed time
includes queue stalls and final shutdown. Add `--device cuda` to test a GPU.

```bash
python benchmarks/replay_async.py --steps 12 --width 1024 --max-pending 2
```

### Storage and recovery

- Use a new or empty local directory. The initial state is step zero unless you pass
  `start_step=` to label an existing state. The label is independent of Adam counters.
- `checkpoint_interval=100` writes a full NumPy base every hundred updates. A restore then
  needs at most 99 deltas. Set it to zero to keep just the initial base.
  Full-branch checks such as `verify()` and `resume()` still scan the entire branch.
- Copy the entire directory while recording is stopped. The SQLite index maps branch
  names and step numbers to files in `objects/`. A branch copies only index entries.
  Steps are written and synced before their index transaction commits. A failed
  synchronous write restores the pre-update tensors, clears gradients and
  restores the last committed training context when one was supplied.
  Recompute the batch to retry.
- The high-level API computes a checksum of every committed state and synchronizes
  disk writes. Between synchronous calls, Replay keeps one private CPU snapshot
  (about 12 bytes per parameter for initialized FP32 AdamW). It checks the parent
  index entry and compares every live tensor bitwise against this snapshot.
  On CPU, this comparison borrows tensor storage only until the update starts.
  After a restore, the next record checks a fresh copy against the saved digest.
  GPU tensors still need a CPU transfer. Time and memory depend on the full model.
  For snapshots of at least 8 MiB, Replay can compute the new checksum while encoding
  a delta if the codec has a spare CPU worker. Pass `threads=1` to keep both serial.
  The benchmark below measures the lower-level codec, excluding this history management.
- Use the same optimizer class, execution modes, names, original shapes and parameter
  groups when reopening. Group settings include numeric learning rates, weight decay
  and relevant Adam or SGD coefficients. Tensor-valued learning rates and training
  loops requiring optimizer closures or a separate scaler step need a custom adapter.

### Measure one update

After `backward()`, replace the usual `run.record()` call for any step of interest.

```python
step = run.record(profile=True)
print(step, run.last_record_ms)
```

The report contains elapsed milliseconds on the calling thread. The nine intervals
sum to `total`. A subsequent recording attempt clears the report. Failed and
unprofiled updates leave it set to `None`. Timings never enter the history files.

| Interval | Work included |
| --- | --- |
| `preflight` | Validate layout, lock the index and check the branch tip |
| `capture` | Copy gradients and obtain the current state on CPU |
| `verify` | Compare bits with the private snapshot or verify the previous checksum |
| `update_snapshot` | Run the optimizer and copy its new state to CPU |
| `prepare` | Build the prediction recipe and check inactive tensors |
| `encode` | Predict and compress a delta, zero on full checkpoint steps |
| `checksum_outside_encode` | New-state checksum work and thread management outside encoding |
| `write` | Allocate an index node, write the payload and sync the file and directory |
| `commit` | Publish the step, commit and close the database |

The checksum can run concurrently with encoding. Overlap counts only in `encode`.
There are no additional CUDA barriers. Earlier GPU work can show up in `capture`.
Synchronize before recording for an isolated measurement. Measure a complete
iteration separately to assess the effect on training throughput.

## Low-level step files

For direct control over paths and optimizer calls, use `TorchStepRecorder` and the
module-level `restore(base_path, steps)`. These functions work without a history
index. The recorder, `encode_step` and `save_step` still default to `level=1`
(`MLRSTEP1`). Pass `level="adaptive"` to the writer to create `MLRSTEP2` files.
Readers detect the format of each step automatically.

```python
from pathlib import Path
import torch
import mlcodec_replay as replay

def make_model():
    model = torch.nn.Linear(8, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    return model, opt

run = Path("run-001")
run.mkdir()  # use a fresh directory for each run
model, opt = make_model()
rec = replay.TorchStepRecorder(opt, model.named_parameters())
replay.save_base(run / "base.npz", rec.state(), fsync=True)

for step in range(1, 4):
    opt.zero_grad(set_to_none=True)
    loss = model(torch.randn(16, 8)).square().mean()
    loss.backward()
    rec.before_step()  # after any gradient clipping or unscaling
    opt.step()
    rec.save(run / f"{step:06d}.mlrs", fsync=True)

target = 2
files = (run / f"{i:06d}.mlrs" for i in range(1, target + 1))
state = replay.restore(run / "base.npz", files)
restored, restored_opt = make_model()
replay.apply_state(restored_opt, state, restored.named_parameters())
assert all(s["step"].item() == target for s in restored_opt.state.values())
```

For a long run, write periodic bases using `save_base` and start from the nearest
one before the target. Use explicit consecutive paths, as above. Missing files then
raise an error. A glob can silently skip a file. A step header has no sequence number.
Choose a new output directory when resuming from an earlier step to keep the old history.

### Where the bytes go

`step_stats` reads just the validated index of an existing step, including steps
written by 0.2.0. It accepts either a path or encoded bytes.

```python
stats = replay.step_stats(run / "000001.mlrs")
print(stats["kind"], stats["gradient_values"], stats["corrections"])
assert stats["total_bytes"] == (
    stats["gradient_bytes"] + stats["correction_bytes"] + stats["header_bytes"]
)
```

`parameters` counts updated values. `gradient_values` splits that count by the
storage type of each gradient tensor. `corrections` counts all state payload
bytes by part, including checksums for perfect predictions. For v2,
`stats["codec_bytes"]` also groups the same gradient and state payload bytes
by [encoding](docs/STORAGE.md#how-the-adaptive-level-chooses-an-encoding). Use `load_step` to
verify the payload against its previous state. To measure a whole history,
include independent bases, the SQLite index and any extra training state.

## Supported optimizers and low-level limits

- Supported optimizers are PyTorch AdamW, Adam with zero weight decay and SGD with or
  without momentum. Use dense FP32 parameters and gradients, fixed parameter groups and
  consistent names. AMSGrad, maximize and differentiable optimizers are unsupported.
- With the low-level recorder, call `before_step()` and `save()` around one successful update. Omit skipped updates.
  The recorder copies active tensors to the CPU synchronously. Parameters without
  gradients keep their state, even before their first Adam update.
- The base contains weights, moments or momentum buffers, and each Adam counter.
  Each recorded Adam update advances that parameter's counter by one.
  For older bases containing moments without counters, supply the true per-parameter
  `step` arrays before resuming. A file alone cannot recover an arbitrary starting count.
- With low-level step files, save optimizer settings, model buffers, scheduler,
  gradient scaler, random generator states and data position separately.
  The indexed `Replay` API supports [optional training state](#what-comes-back-on-restart).
- Base and step files are written via a temporary file in the destination directory and
  atomic replacement. `fsync=True` flushes the file to disk before replacement.
  Checksum failures raise `DecodeError`. A checksum cannot detect every missing step,
  for example when consecutive updates touch disjoint parameters.

## Inspect or decode with NumPy

`step_info(path_or_bytes)` validates the header and part offsets. On disk it reads only
the header. `load_base(path)` reads a plain NumPy archive with pickling disabled.
`load_step(path_or_bytes, previous)` returns the next state, sharing unchanged tensors
with the previous one. `restore(base_path, ordered_steps)` reads one step at a time.

For a custom training loop, use `scalars` to build each parameter group's constants
and pass the gradients and the observed next state to `encode_step` or `save_step`.
Every tensor has a `w` array. Adam adds `m` and `v` on its first update, and SGD may
use `buf`. Recorder outputs are flat NumPy arrays. An optional Adam `step` is a
one-element float32 or float64 array. Gradient storage uses BF16 when the
low 16 bits of every FP32 gradient value are zero. The adaptive level also does so when every value is a BF16 value times one
common factor, as after clipping.

## Check recovery on CPU

From the repository root, with PyTorch and NumPy installed, build the native
libraries and run the restart checks.

```bash
python build_lib.py
python -m unittest discover -s tests -p 'test_replay_restart.py'
```

The test writer exits abruptly after step 17. A fresh trainer checks every
remaining loss, parameter, BatchNorm buffer, AdamW moment and counter through
step 40 against an uninterrupted run. The suite also injects a failed write
at a scheduler change and retries that batch. Both paths exercise synchronous
and background recording. For additional checks covering damaged histories,
searches and the dashboard, use the pattern `'test_replay*.py'`.

## Measure on your workload

### Compare compression levels

From the repository root with the standalone package, PyTorch and
scikit-learn installed, use fresh JSON filenames for each run.

```bash
python benchmarks/replay_adaptive.py --json paired.json
python benchmarks/replay_transformer.py --level balanced --json balanced.json
python benchmarks/replay_transformer.py --level adaptive --json adaptive.json
```

The first script times in-memory encoding and decoding of identical CPU AdamW
updates and checks the recovered tensors bit for bit. It tests dense gradients,
BF16 autocast and two training variants that keep the largest 1% or 10% of
gradient magnitudes per tensor. The benchmark applies that filtering before
the optimizer update. Replay itself never prunes gradients.

The transformer commands measure training with indexed histories, including
disk writes. They report creation, restart and verification times separately.
Compare `storage.disk_bytes` and `elapsed_seconds.recorded_updates` over
multiple runs. Add `--background` to both commands to test queued writes.

### Measure the original v1 codec

The repository includes a seeded PyTorch training benchmark. From the source checkout
with PyTorch and NumPy installed, run

```bash
python build_lib.py
python benchmarks/replay_training.py --steps 32 --width 2048 --batch 64
python benchmarks/replay_training.py --steps 32 --width 2048 --batch 64 --bf16
```

For CUDA, add `--device cuda --fused`. The benchmark checks the weights, both moments
and counters for every parameter after every update. It then restores a fresh optimizer
and compares one more update on the same batch.

### Earlier low-level measurements from Replay 0.1.0

One Linux x86-64 CPU run with PyTorch 2.5.1, NumPy 2.3.5 and 8,392,704 parameters
produced the following averages in bytes per parameter per step. Both runs matched
bit for bit across 32 updates and the next update after recovery.

| Forward pass | Replay file | Compressed differences | Raw FP32 weights and moments |
| --- | ---: | ---: | ---: |
| FP32 | 3.3692 | 8.3456 | 12 |
| BF16 autocast | 1.3539 | 8.3455 | 12 |

Replay includes the step header. The baseline sums three MLCodec difference streams
per tensor, using zero moments before the first step. Both exclude the initial base.
These synthetic two-layer runs exclude the history index, additional training
state and periodic checkpoints. Earlier A100 and T4 measurements used sampled
optimizer states. Measure storage for the entire history directory and
end-to-end training throughput on your own workload.

The [historical Colab benchmark](https://colab.research.google.com/github/sofffik/mlcodec/blob/cf479b8a41e88a729b088654bda92960ccc8e040/replay/Replay_Colab.ipynb)
compares Replay 0.4.0 and 0.3.0 with plain AdamW. See the
[benchmark source](examples/Replay_Colab.ipynb) and the
[0.5.0 exploration notebook](examples/Replay_Explore.ipynb) for those earlier experiments.

## Licence

Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0. Commercial use requires
a written licence from the author. See LICENSE.md and COMMERCIAL.md in the distribution.
