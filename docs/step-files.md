# Step files

These functions read and write single step files without a history. Most users need [a history](recording.md) instead, because it keeps the order of the
steps, the settings and the training state.

## Record and restore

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

## Where the bytes go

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
by [encoding](storage.md#how-the-adaptive-level-chooses-an-encoding). Use `load_step` to
verify the payload against its previous state. To measure a whole history,
include independent bases, the SQLite index and any extra training state.

## Limits

- With the low-level recorder, call `before_step()` and `save()` around one successful update. Omit skipped updates.
  The recorder copies active tensors to the CPU synchronously. Parameters without
  gradients keep their state, even before their first Adam update.
- The base contains weights, moments or momentum buffers, and each Adam counter.
  Each recorded Adam update advances that parameter's counter by one.
  For older bases containing moments without counters, supply the true per-parameter
  `step` arrays before resuming. A file alone cannot recover an arbitrary starting count.
- With low-level step files, save optimizer settings, model buffers, scheduler,
  gradient scaler, random generator states and data position separately.
  The indexed `Replay` API supports [optional training state](resuming.md#what-comes-back).
- Base and step files are written via a temporary file in the destination directory and
  atomic replacement. `fsync=True` flushes the file to disk before replacement.
  Checksum failures raise `DecodeError`. A checksum cannot detect every missing step,
  for example when consecutive updates touch disjoint parameters.

## Read files with NumPy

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

---

Previous: [Retention](retention.md) · [All pages](README.md) · Next: [Results](results.md)
