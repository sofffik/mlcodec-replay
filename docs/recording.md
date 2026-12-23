# Recording

`Replay.record()` runs `optimizer.step()` once and stores the step. There are three ways to record:

| Way | Call | Choose it when |
| --- | --- | --- |
| Direct | `run.record()` | every returned step must already be on disk |
| Background | `run.async_writer()` | the model is on the CPU, or the optimizer is not a fused AdamW |
| From the GPU | `run.gpu_writer()` | fused AdamW with all parameters on one CUDA device, none of them empty |

[Getting started](getting-started.md) shows the direct way. Two more ways serve special cases: [`grouped_writer()`](storage.md#commit-groups) for
short groups of small steps, and [`rolling_writer()`](retention.md#rotate-during-training) to keep only the latest steps.

## In your training loop

`record()` replaces one line, `optimizer.step()`. Everything that must happen before the update stays before it. What follows the update goes into
`after_step`:

```python
import torch
from mlcodec_replay import Replay, TrainingState

model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Dropout(0.1), torch.nn.Linear(16, 1))
opt = torch.optim.AdamW(model.parameters(), lr=0.001)
schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
run = Replay.create("loop-run", opt, model.named_parameters(), training=TrainingState(model, scheduler=schedule))

for _ in range(10):
    opt.zero_grad(set_to_none=True)
    for _ in range(4):                                       # gradient accumulation
        x = torch.randn(16, 8)
        loss = (model(x) - x[:, :1]).square().mean() / 4
        loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    run.record(metrics={"last_loss": 4 * loss.item()}, after_step=schedule.step)
```

| Part of the loop | Where it goes |
| --- | --- |
| Gradient accumulation | Before `record()`. One `record()` for each update, not for each batch |
| Gradient clipping | Before `record()`. The clipped gradient is stored |
| BF16 autocast | Around the forward pass, as usual. The parameters stay FP32 |
| Learning-rate scheduler | `after_step=schedule.step`, and `TrainingState(model, scheduler=schedule)`. If you call it after `record()`, a restored step has the learning rate from before the call |
| Changes of the weights by hand, for example limits | In `after_step`. Changes at another time stop the next `record()` with an error |
| Validation, logging | Anywhere between two calls. `run.log_metrics()` adds numbers to the latest step |
| Gradient scaler for FP16 | Not supported |

`record()` of every writer takes `metrics=` and `after_step=` too. With `gpu_writer()`, an `after_step` that changes weights
forces the slower CPU path.

## From the GPU

`level="adaptive"` is the compact form and the only one that can be written from the GPU.

```python
run = Replay.create("run", opt, model.named_parameters(), level="adaptive")   # opt = AdamW(..., fused=True)
with run.gpu_writer() as writer:
    for batch in batches:
        opt.zero_grad()
        loss(batch).backward()
        writer.record()            # in place of opt.step()
```

The GPU codes the gradient and checks by 64-bit checksums that the recorded recipe gives the same state as PyTorch did. In a
settled run little more than the coded gradient is copied to the host. The second step also copies samples of the gradient,
and clipping needs a small sample in every step. The files are ordinary steps that any CPU restores. The first update
of a parameter takes the slower CPU path: the first step of a new optimizer, and later the step in which a frozen layer is trained
for the first time. Parameters that stay frozen do not need it. If a writer keeps using the CPU path, it warns and names the reason.

If your PyTorch version computes AdamW in a way Replay does not know, the affected steps are stored as full states, and after two of
them the writer warns and continues on the CPU path. `gpu_writer()` needs all parameters on one CUDA device. Up to `max_pending` accepted steps are lost if the process dies.

## Steps without gradient

If the same batch on the same machine gives the same bits again, the gradient need not be stored:

```python
run = Replay.create("run", opt, model.named_parameters(), level="adaptive", checkpoint_interval=20,
                    training=TrainingState(model))
with run.gpu_writer(gradient=False) as writer:
    for number, batch in enumerate(batches, 1):
        opt.zero_grad()
        loss(batch).backward()
        writer.record()                                      # checksums only, some kilobytes

run.recompute(35, train_step=lambda number: loss(batches[number - 1]).backward())
```

`recompute()` starts from the last full state, trains again and compares the checksums of all tensors after every step. If a
step gives other bits, it raises `NotRepeatable` with the step and the names of the tensors, and the optimizer returns to that
full state. So try `recompute()` after the first few steps. If it fails, record with gradients. `record(gradient=True)`
keeps the gradient of single steps, and `restore()` works up to the first step without one. To reopen such a
history with an optimizer, pass the same `train_step` to `Replay.open()`.

## In the background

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

## Measure one update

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

## Rules of a history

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
  [The benchmark of the first step format](../CONTRIBUTING.md#the-first-step-format) measures the lower-level codec without this history management.
- Use the same optimizer class, execution modes, names, original shapes and parameter
  groups when reopening. Group settings include numeric learning rates, weight decay
  and relevant Adam or SGD coefficients. Tensor-valued learning rates and training
  loops requiring optimizer closures or a separate scaler step need a custom adapter.

## Supported optimizers

PyTorch AdamW, Adam with zero weight decay, and SGD, with dense FP32 parameters and gradients, fixed parameter groups and
consistent names. [Compatibility](compatibility.md) has the full list and says which function works with which optimizer.

---

Previous: [Concepts](concepts.md) · [All pages](README.md) · Next: [Restoring, comparing and branching](restoring.md)
