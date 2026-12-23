# Training guard

Use a guard when one bad update can waste a long training run. Call
`guard.record()` after backward, in place of both `optimizer.step()` and
`run.record()`. It inspects the gradients and any supplied metrics. It also
checks the updated weights and optimizer state before Replay commits the
step. It runs synchronously so a failed update cannot reach the next batch.

The following CPU example injects one infinite gradient. The guard restores
a known good checkpoint on a new branch. The loop fetches the next batch
from the restored position and retries with a reduced learning rate.

```python
import torch
from mlcodec_replay import Replay, TrainingState

torch.manual_seed(10)
model = torch.nn.Linear(3, 1)
opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.02)
x = torch.randn(8, 16, 3)
y = x.mean(dim=2, keepdim=True)
run = Replay.create("guard-demo", opt, model.named_parameters(),
                    training=TrainingState(model))
guard = run.guard(max_grad_norm=100., spike_factor=None, max_recoveries=2)
inject = True
while run.step < len(x):
    i = run.step
    opt.zero_grad(set_to_none=True)
    loss = (model(x[i]) - y[i]).square().mean()
    loss.backward()
    if i == 3 and inject:
        model.weight.grad.fill_(float("inf"))
        inject = False
    outcome = guard.record(metrics={"loss": loss.item()})
    if not outcome.accepted:
        print(outcome.reason, outcome.branch, outcome.step)
        continue

assert run.step == 8 and run.branches()["main"] == 3
assert opt.param_groups[0]["lr"] == 0.005
print(run.events())
```

## Let Replay handle retries

For an automatic loop, supply a callback that calculates gradients and
returns the pre-update metrics. Replay clears gradients and owns each update.
The callback below uses the data and training objects from the example above,
starting from a fresh guard at the beginning of the example.

```python
def train_step(number):
    i = number - 1
    loss = (model(x[i]) - y[i]).square().mean()
    loss.backward()
    return {"loss": loss.item()}

guard.train_until(len(x), train_step)
```

After a rejected update Replay requests the next absolute number from the
restored branch. The callback must be able to fetch that batch again. A
stateful sampler in `TrainingState` can also restore data position.
Arbitrary callback exceptions propagate. The guard also rejects nonfinite
floating or complex model buffers when a training context is attached.

## What the guard checks

Pass finite scalar numbers such as `loss.item()`. Values must describe
the model **before** the proposed update. For example, a validation loss
passed while requesting step 51 rates the weights at step 50. The ordinary
Replay metrics remain attached to update 51. The guard remembers step 50
as the recovery target if this is the best observation.

| Detector | Configuration and action |
| --- | --- |
| Invalid metric or gradient | Reject NaN or infinity in any supplied metric or dense gradient. |
| Gradient norm | `max_grad_norm=...` rejects a global L2 norm above the threshold. The default allows any finite norm. Apply gradient clipping first if desired. |
| Loss spike | `spike_factor=4.0` by default. For a positive previous loss above 1e-12, reject a new loss greater than four times that value. Set `spike_factor=None` to disable. |
| Plateau | `patience=N` rejects the Nth validation observation without a decrease greater than `min_delta` (default 0). Missing observations do not advance patience. This check defaults to off. |
| Possible overfitting | At the patience threshold, classify rising validation loss and falling training loss relative to the best observation as `overfit`. Both changes must exceed `min_delta`. This is a heuristic. |
| Invalid update | Reject nonfinite weights or optimizer tensors even when the loss and gradients were finite. |

The defaults `loss="loss"` and `validation="val_loss"` select metric keys.
Set `validation=None` to track the lowest observed training loss instead.
Omitting validation measurements with the default settings keeps the
last committed state as the recovery target until a validation score is
available. Only accepted observations update the running comparisons.

## What happens on rejection

- The original branch and all its committed steps survive. The rejected
  update is never committed. A new `guard-…` branch starts at the best
  observed state, or the preceding committed step if there is no best yet.
- Each group receives a lower learning rate. The guard takes the smaller
  of its current and restored rates and applies `lr_factor=0.5`, respecting
  `min_lr=1e-8`. A rate below the floor is never raised.
- For `overfit`, set `weight_decay_factor=1.5` to increase positive weight
  decay up to `max_weight_decay=1.0`. A group already above the cap keeps
  its value. The default multiplier of 1 keeps the current regularization.
- The result exposes `accepted`, `step`, `branch` and `reason`. When rejected,
  the loop must fetch the correct batch, recompute gradients and retry.
  Lowering the rate cannot repair invalid input. After `max_recoveries=3`
  automatic forks, or when no group can reduce its rate, the next incident
  raises `RuntimeError` and stops this guard. Inspect the inputs and events.
- `run.events()` lists incidents across the history in chronological order.
  Each records the attempted step and source branch, resulting branch and
  step, reason, action (`fork` or `stop`), group settings and recovery count.

## Restart and limits

Keep one guard per training loop. After a process restart, reopen the
chosen branch with `Replay.resume(..., branch=branch_name)` and construct
a new guard using the same configuration. The incident log carries the
recovery count along automatic forks. A fresh guard also reapplies pending
rates and decay when the branch still points at the shared recovery
checkpoint. The first successful retry saves those settings in its own
node. Best-score, patience and spike comparisons start fresh with each
guard. Create a new guard after a manual checkout or branch change.

For exact retries bind `TrainingState` at history creation. Include a
stateful sampler, scheduler and any extra generators as appropriate.
Pass `after_step=scheduler.step` to track the schedule in the same update.
A scheduler with its own absolute learning-rate policy can later replace
the guard's reduction. Replay cannot undo side effects such as network
requests, data-loader prefetch or writes made by callbacks. User callback
exceptions, stale writers, damaged history and storage errors propagate to
the caller. The guard does not coordinate asynchronous or distributed
writers. Use it with an exclusive synchronous trainer.

---

Previous: [Command line](command-line.md) · [All pages](README.md) · Next: [Settings search](search.md)
