# Restoring, comparing and branching

A history has a selected position, the cursor. `restore()` moves it to any recorded step, `branch()` starts a new line of
training there, and `diff()` compares two steps without moving anything.

## A complete example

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

## Restoring on the GPU

`run.restore(step)` starts at the nearest full state and applies the recorded steps. If the parameters of the optimizer are on a
CUDA device and the history has `level="adaptive"` of Replay 1.4 or newer, the GPU decodes and applies them, and so it does for
`verify()` and `resume()`. If a second copy of
weights and moments does not fit into the free video memory, it goes through the GPU in slices, each through all steps. A reader without an optimizer can ask for it with `restore(step, device="cuda")`, and `device="cpu"` turns
it off. Both ways give the same bits and the same messages about damaged files: the GPU finds the first step it cannot
confirm, and the CPU applies this one step to name the reason. One exception: `restore()` on the GPU does not read the checksums of single arrays in
steps that the CPU wrote. It compares the state it returns with the checksum in the index, and `verify()` reads all of them. With almost no free video memory the CPU does all of it, with a warning.

## Preview another learning rate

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

---

Previous: [Recording](recording.md) · [All pages](README.md) · Next: [Resuming](resuming.md)
