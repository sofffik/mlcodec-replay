# Concepts

What a history contains, how Replay goes back, and the words used in these pages. You do not need this page for a first try, see
[Getting started](getting-started.md).

## What a history contains

A history is a directory:

| Path | Contents |
| --- | --- |
| `history.sqlite3` | The index: which step of which branch is in which file, checksums, optimizer settings, metrics, training state |
| `objects/*.npz` | Full states: weights, moments and counters as NumPy arrays |
| `objects/*.mlrs` | Steps: the coded gradient and what is needed to repeat the update exactly |

Files in `objects/` are never changed after they were written, and branches share them. Copy or move the directory as a whole, while
nothing records into it. Do not edit or delete single files.

## How Replay goes back

An optimizer such as AdamW computes the next state from three things: the present state, the gradient, and settings such as the learning
rate. Replay stores the gradient and the settings of every step. To reach step 137 it loads the last full state, for example that of step
100, and repeats the arithmetic of 37 updates. It needs neither the model code nor the data for this.

PyTorch rounds differently in different versions and on different devices. So Replay has several forms of the arithmetic, called
recipes, and compares the result with what PyTorch really computed. Where they agree, almost nothing is stored for the new state. Where
they do not, the exact difference is stored, called the correction. `gpu_writer()` stores a full state instead. In all cases the restored
bits are those of PyTorch.

## Position and branches

`run.name` is the current branch, `run.head` is its latest step, and `run.step` is the step that is selected now. `restore()` moves only
`run.step`. To record, you must be at the latest step of a branch. To go on from an earlier step, make a branch there.

```text
main     0 --- 1 --- 2 --- 3 --- 4
                      \
slower                 3 --- 4 --- 5
```

Nothing is deleted when you go back. Some functions make a branch by themselves:

| Name begins with | Made by | Contains |
| --- | --- | --- |
| `branch-` | `run.branch()` without a name | The new line of training |
| `backup-` | `run.rollback()` | The whole line as it was before the return |
| `recovery-` | `Replay.resume()` when the latest step is damaged | The steps up to the last usable one |
| `guard-` | [Training guard](guard.md) | The retry after a rejected update |
| `optimize-`, `explore-` | [Settings search](search.md) | One trial |
| `ddp-recovery-` | [`DistributedReplay.resume()`](distributed.md) | The common steps of all workers |

## When a step is safe on disk

| Way to record | A step is on disk | If the process dies, you lose |
| --- | --- | --- |
| `run.record()`, `guard.record()` | When the call returns | Nothing that was returned |
| `run.async_writer()`, `run.gpu_writer()` | When `writer.committed_step` reaches it, or after `writer.flush()` | Up to `max_pending` steps |
| `run.grouped_writer()` | When the `with` block ends | The whole group |

## Two settings with a similar name

`level="adaptive"` and `adaptive=True` are independent options of `Replay.create()`:

- `level=` decides how the gradient and the corrections of a step are coded. `"balanced"` is the default. `"adaptive"` is the most compact
  and the only one that the GPU can write.
- `adaptive=` decides how full states and training state are stored around the steps.

[Storage](storage.md) describes both.

## Glossary

| Word | Meaning |
| --- | --- |
| Base, full state, full checkpoint | Three words for the same: a complete copy of weights and optimizer state. Written at the start and every `checkpoint_interval` steps |
| Bound, unbound | A handle opened with an optimizer moves that optimizer. A handle opened without one only reads, and does not need PyTorch |
| Branch | A line of steps with a name. The first one is `main` |
| Correction | The exact difference between the result of the recipe and the real result |
| Cursor | The step that is selected now, `run.step` |
| Delta | A step that is stored as a gradient with corrections, in contrast to a full state |
| History | The directory with the index and the files |
| Level | How steps are coded, see above |
| Metrics | Numbers that you store with a step, for example the loss |
| Recipe | One exact form of the optimizer arithmetic, for example `adamw_fused` |
| Step | One optimizer update. With gradient accumulation this is several batches |
| Step without gradient | A step that stores only checksums. [`recompute()`](recording.md#steps-without-gradient) returns to it by training again |
| Tip | The latest step of a branch, `run.head` |
| Training state | What the next batch depends on besides the optimizer: buffers, random generators, scheduler, data position. Recorded only with [`TrainingState`](resuming.md#what-comes-back) |

---

Previous: [Getting started](getting-started.md) · [All pages](README.md) · Next: [Recording](recording.md)
