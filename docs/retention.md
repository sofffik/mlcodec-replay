# Retention

Use `compact` to export a smaller, self-contained copy of an existing branch.
Use `rolling_writer` to train on an independent copy and rotate that copy as it
grows. Both operations require a fresh destination outside the source history.

## Export a single branch

```python
from mlcodec_replay import Replay

run = Replay.open("demo-history")
recent = run.compact("last-20", branch="main", keep_last=20, max_bytes=64 << 20)
print(recent.branches(), recent.storage()["disk_bytes"])
print(recent.verify()[0])
```

The returned reader points at `main` in the new directory. A copy always ends
at the requested branch's committed tip, even when the source cursor is on an
earlier step. The default branch is the active one. `keep_last` counts states,
including the tip. Without a limit, Replay copies the whole branch.

Replay materializes the earliest retained state as a new full checkpoint.
The absolute step numbers, optimizer arrays and settings, metrics and optional
training state survive. The first retained step has no gradient for `what_if`.
Subsequent payloads are independent copies. The new history inherits the
checkpoint interval, adaptive storage setting and delta chain limit. Its
interval starts at the promoted base. Other branches, search rankings and
incident logs remain in the source.

Replay verifies the new history before publishing it. An unreadable or
nonfinite retained state fails the operation. Supply the matching optimizer,
parameter names and optional `training=` to `Replay.open("last-20", ...)`
when you want to continue training.

## Rotate during training

Start from a bound Replay handle at the branch tip. The following loop assumes
the optimizer and model belong to that handle.

```python
from mlcodec_replay import RollingWriter

with run.rolling_writer("recent-training", keep_last=100, max_bytes=2 << 30) as writer:
    for inputs, targets in batches:
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(inputs), targets)
        loss.backward()
        writer.record(metrics={"loss": loss.item()})
    print(writer.step, writer.rotations, writer.path)

latest = RollingWriter.open("recent-training")
print(latest.storage())
```

Call `writer.record()` in place of `optimizer.step()`. Recording is synchronous.
The continuation shares the live optimizer and training components. Use only
the writer to update them while training. The original history files stay
unchanged. Reopen the original or restore its tip before using it again for
training.

Give this writer exclusive ownership of the fresh destination. Each successful
rotation publishes a verified generation through an atomic `CURRENT` pointer,
then removes the preceding generation it created. Avoid storing other files
there or adding branches during the loop. The generation path can change after
each update. After stopping, use `RollingWriter.open(...)` with the usual
`Replay.open` arguments to access the current generation. To continue with
rotation, start another writer in a fresh directory from this reopened handle.

## Budget and failure behavior

- `max_bytes` covers the current history's SQLite index and payload file
  lengths. The pointer, filesystem allocation units, source, temporary copies
  and transaction journals are excluded. Allow room for a pending update,
  a second copy during rotation and verification. A crash can leave extra
  generations in the managed directory.
- Replay searches for a fitting contiguous suffix. The number of retained
  states can vary with model size, compression and SQLite page allocation.
  A limit too small for a usable suffix raises an error.
- Once the window fills, retaining the last N states can require copying and
  verifying the window on every update. For higher throughput, write normally
  and compact into a new directory periodically.
- Rotation runs **after** committing the update. An error stating that step N
  committed means the update already ran. The writer stops and the latest
  history may exceed the requested budget. Inspect `RollingWriter.open(...)`
  before resuming to avoid repeating that step. If the process stops abruptly,
  the same pointer identifies the last published generation.

---

Previous: [Storage](storage.md) · [All pages](README.md) · Next: [Step files](step-files.md)
