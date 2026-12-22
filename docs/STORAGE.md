# Storage and recording policies

Replay lets you choose the encoding of each optimizer update and the
storage of the surrounding history independently. The following example
enables both options for a new training run.

```python
from mlcodec_replay import Replay, TrainingState

run = Replay.create(
    "run", optimizer, model.named_parameters(),
    level="adaptive",            # compact gradients, GPU recording
    adaptive=True,               # checkpoint and training-state storage
    training=TrainingState(model),
    checkpoint_interval=100, max_chain_bytes=256 << 20,
)
print(run.compression_level, run.storage())
```

## Writer compression level

| `Replay.create` option | Step format | When to choose it |
| --- | --- | --- |
| `level="balanced"` (default) | `MLRSTEP1` | Keep compatibility with 1.2 readers and use fast corrections for large FP32 updates. |
| `level=1` | `MLRSTEP1` | Reproduce the 1.1 compression policy. Supply it again on each writer reopen. |
| `level="adaptive"` | `MLRSTEP2` | The most compact form, and the one gpu_writer() needs. All readers must support Replay 1.4 or newer. |

Replay 1.4 reads all earlier histories. New `level="adaptive"` histories have version 3. A version 2 history written by
Replay 1.3 is continued in the form that 1.3 reads.
Omit `level` on `Replay.open` and `Replay.resume` to get the format's default
writer, balanced for version 1 and adaptive for versions 2 and 3. Check `run.compression_level`
to see the active choice. The format follows branches, search trials,
background and grouped writes, compact copies and rolling histories.
An older Replay rejects a newer history even when it contains only the initial base.

An incompatible explicit level raises `ValueError`.
To start using the adaptive level at a saved step of an older history, restore it into a live optimizer
and create a new history in a separate directory with `level="adaptive"`
and `start_step=old_run.step`. Supply the matching training context if
needed. Previous steps, branches and metrics stay in the original directory.

### How the adaptive level chooses an encoding

Replay makes a separate choice for each updated tensor and each part of
its state. For AdamW and Adam with zero weight decay, the PyTorch recorder
selects the `adamw_cpu` predictor when all parameters are on CPU. It uses
the recorded gradient and the previous state to predict the next state.
Replay checks that prediction against the actual PyTorch output.

| Part | Encoding in `step_stats(...)["codec_bytes"]` | What Replay saves |
| --- | --- | --- |
| Gradient | `sparse` | Gaps and literal values for a mostly zero gradient when they fit a small bounded buffer. Negative zero is a literal. |
| Gradient | `stream` | One code per value, for the distance of its exponent from the mean of 256 neighbours, because rows of a gradient differ in scale. Two more properties of real gradients are used, all without loss. Rows of a matrix that are close to multiples of a few common vectors are stored as the vectors and the exact difference. A gradient that clipping multiplied by one factor is stored as the BF16 values before clipping and the factor. |
| Gradient | `dense` | An FDL4 stream, for tensors below 4,096 values and gradients with many scattered zeros. |
| State | `predicted` | An 8-byte checksum when the entire output matches the optimizer prediction bit for bit. |
| State | `replayed` | The same, written by `gpu_writer()` with a checksum that a GPU computes. |
| State | `unchanged` | An 8-byte checksum when the entire output matches the previous tensor bit for bit. |
| State | `delta` | Differences relative to the previous tensor when it matches at least half the sampled words and beats the prediction. |
| State | `correction` | Differences relative to the predicted tensor in the remaining cases. |

A step recorded with `gradient=False` has a file with the checksums of all arrays after the step and nothing else. `restore()`,
`diff()` and `what_if()` refuse it with a message, and `verify()` reports it as not readable. Only `recompute()` returns to it.

All streams carry checksums. A sample can guide the choice of reference.
On the CPU path Replay compares every word before replacing a state stream with a checksum. `gpu_writer()` compares 64-bit
checksums of each array instead: a difference in one value is always found, a larger accidental one is missed with a
probability of about 2^-32. The checksums find damage and mistakes. They are no protection from forgery.
A gradient uses BF16 storage only when every FP32 value has zero low 16 bits, or is
exactly a BF16 value times one common factor. The factor is found from the values and checked on all of them. No values are rounded or pruned. The PyTorch adapter
still requires dense FP32 tensors, including gradients. For an embedding
layer use the default `sparse=False` even if most rows have zero gradient.

Inspect the file for a single delta with the standalone package.

```python
from pathlib import Path
from mlcodec_replay import step_info, step_stats

delta = next(Path("run/objects").glob("*.mlrs"))  # after at least one delta
info, stats = step_info(delta), step_stats(delta)
print(info["format"], info["kind"], stats["total_bytes"])
if info["format"] == 2:
    print(stats["codec_bytes"])
    assert sum(stats["codec_bytes"].values()) + stats["header_bytes"] == stats["total_bytes"]
```

These calls inspect the header. Use `run.verify()` to check the recorded
states. `codec_bytes` excludes the header, full checkpoints, additional
training state and index. For a fair comparison, measure `run.storage()`
and wall time over the same batches. A dense update can require extra
comparisons and a small tensor can cost more in header bytes than it saves
in data. GPU training still involves transfers to CPU. Compression levels
can cross `max_chain_bytes` at different steps.

### How v1 chooses a profile

The balanced writer uses the fast profile for corrections to weights
and optimizer state when the stored gradient is FP32 and has at least
4,096 elements. This profile can encode changed positions without trying
several full-array encodings first. With `level=1`, Replay uses compact
compression throughout unless the history has adaptive storage enabled.

## What changes with adaptive storage

Set `adaptive=True` once on `Replay.create`. This storage policy, available
since 1.1, is off by default. Replay remembers it when reopening the history.
Setting it alone still creates a v1 history.

- **V1 only.** Use the fast profile for FP32 gradient streams and the
  compact profile for BF16 gradients. Outside the balanced writer's large
  FP32 case, use compact corrections when a sample matches the prediction
  at least half the time. V2 always uses the per-stream choices above.
- Sample the largest array at a full checkpoint. A sample compressing below
  80% of its original byte count selects compressed NumPy storage.
- Compare candidate duplicate delta payloads byte for byte, including the
  gradient. Identical files are hard-linked when supported. Store independent
  node IDs, metrics and settings. A filesystem without hard links falls back
  to ordinary files. Never edit an object in place. A damaged shared file
  affects every link to it.
- With `TrainingState`, separate the typed header from dense data. Split
  both into blocks of up to 8 KiB, store each distinct block once, and use
  DEFLATE only where it saves space. Each step refers directly to its
  blocks. Readers check the index and block digests during restoration.
  Adaptive training metadata requires at least a 1.1 reader for v1
  histories. V2 histories require a 1.3 or newer reader, V3 histories a 1.4 or
  newer reader.

Increasing compression can increase
CPU work or index overhead, especially for short histories and very small models.

## Independent restore points

`max_chain_bytes` is a limit on the sum of encoded deltas after one full
checkpoint. An update crossing this limit becomes a new independent full
checkpoint. It has no gradient for `what_if`. The regular checkpoint interval
also applies. Set the interval to zero to use only the byte threshold.
This limits the amount of delta data required for an individual restore.
For a total disk budget, use [retention](RETENTION.md).

Retrieve several snapshots at once without moving the live model.

```python
states = run.restore_many([20, 30, 120, 121], workers=2)
print(states[20].keys())
```

Each independent checkpoint range is a separate unit of work. Steps that
share a base decode the prefix once, in order. Results are private NumPy
arrays, keyed by absolute step. Budget RAM for all requested states plus
working memory for each concurrent decoder.

## Commit groups

Ordinary `record()` publishes every update individually. To reduce transaction
overhead, explicitly commit short groups together.

```python
for batch_group in groups_of_batches:
    with run.grouped_writer() as writer:
        for x, y in batch_group:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            writer.record(metrics={"loss": loss.item()})
```

`writer.step` advances immediately. Independent readers see the new steps
only after successful context exit. The group owns a SQLite write transaction
throughout, so keep it short. An exception rolls back the entire group and
restores the initial optimizer snapshot after any attempted update. Bind
`TrainingState` to recover registered state such as model buffers and RNGs.
If the process crashes, every step in the unfinished group can be lost.
Payloads without committed index entries can remain on disk. Compact to
a new location to keep only the selected history. Group commit is synchronous
and cannot be combined with a guard or background writer on the same handle.

## Background groups

```python
with run.async_writer(max_pending=8, commit_every=4) as writer:
    for features, target in batches:
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(features), target)
        loss.backward()
        writer.record(metrics={"loss": loss.item()})
    checkpoint = writer.flush()
```

`commit_every` defaults to 1 and must be an integer in `[1, max_pending]`.
The example publishes four updates in one transaction. Each has its own
payload and step number. A checkpoint may appear anywhere in a group.
Each payload is synced individually. On POSIX a single directory sync
precedes the transaction commit. A failed write rolls back the whole
transaction. Replay discards later queued updates and restores the last
committed optimizer and any bound training context on the training thread.

- `writer.step` advances at acceptance. `writer.committed_step` advances
  only after commit. Call `writer.flush()` to publish a partial group before
  saving an external progress marker. Waiting for the committed step to
  catch up without flushing may wait forever with an incomplete group.
- Context exit drains all accepted steps, including partial groups, even
  when the training loop raises. A process crash can lose **up to
  max_pending** accepted steps, including an in-flight group. Files left
  without index entries are ignored on resume.
- Memory grows with queue capacity. For initialized dense AdamW, budget
  roughly 16 bytes per updated parameter per pending step for FP32 snapshots
  and gradients, in addition to the prior state, training context and
  temporary codec buffers. Start with one or two slots for large models.
  Keep synchronous `run.record()` when each return must confirm a commit.

## Inspect usage

```bash
mlcodec-replay storage run
mlcodec-replay events run
mlcodec-replay compact run --branch main --keep-last 20 --max-bytes 67108864 -o last-20
```

`disk_bytes` is the sum of the SQLite file and distinct object file lengths,
including orphaned objects. It excludes filesystem allocation slack, transient
journals and unrelated files. `raw_bytes` sums the uncompressed weights and
optimizer tensors once per unique recorded node, before deduplicating files.
For legacy rows without sizes Replay estimates this using 12 bytes per Adam
parameter or 4 bytes per SGD parameter and sets `estimated=true`.
`ratio` divides raw tensor bytes by disk bytes including the index and context.
Values below one mean that the history costs more space than those raw arrays.
`shared_nodes` counts nodes referenced by multiple branches. `hardlink_bytes`
counts duplicate object bytes avoided by hard links on the current filesystem.

## Earlier CPU measurements from Replay 1.0 and 1.1

These are [local measurements](policy_cpu.json) from the benchmark script
`benchmarks/replay_policy.py` on PyTorch 2.14.1 CPU, one thread. The synthetic
workload uses two linear layers, Dropout, AdamW, recorded metrics and
`TrainingState`. Model setup and post-run verification are outside the timer.
Every mode verified all states and produced the same optimizer digest sequence.
The installed baseline was Replay 1.0.0. Here “adaptive” refers to the
1.1 storage flag `adaptive=True`. Every run used v1 steps.

| Model width and steps | Repeats | 1.0 median | 1.1 default | 1.1 adaptive | Adaptive, groups of 8 | 1.0 bytes | Adaptive bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128, 32 | 7 | 247.9 ms | 259.8 ms | 256.9 ms | 209.9 ms | 4,351,867 | 4,068,524 |
| 512, 16 | 5 | 783.4 ms | 643.9 ms | 602.0 ms | 588.7 ms | 30,953,065 | 30,857,933 |

Individual timings vary substantially. The smaller workload was slower
with either per-step 1.1 mode. Grouping changes durability. Compare the
settings on your own storage before choosing a commit policy.
