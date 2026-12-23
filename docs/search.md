# Settings search

`Replay.optimize()` trains real branches from a selected step. The default
`strategy="grid"` evaluates all combinations in the supplied order. Choose
`strategy="bayes"` to use completed validation scores to select subsequent
combinations. Both strategies support pruning against earlier trials.

## Compare training branches

A learning rate that helps on one update can hurt after several more.
`what_if(step=3, lr=...)` previews the update **from 2 to 3**.
`optimize(step=3, horizon=20, ...)` trains **after step 3** and records
steps 4 through 23 with fresh gradients on each branch. A full checkpoint
can also be the starting point.

Reopen the `experiment` history from the [example of branches](restoring.md#a-complete-example). This grid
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

## Reproducible CPU example

It fits a
linear model on synthetic samples. The validation inputs are separate from
the training batches. Every candidate starts with identical weights and gets
the same sequence of batches.

```python
import tempfile
import torch
from mlcodec_replay import Replay, TrainingState

torch.manual_seed(17)
model = torch.nn.Linear(4, 1)
opt = torch.optim.AdamW(model.parameters(), lr=0.001)

def batch():
    x = torch.randn(32, 4)
    y = (2 * x[:, :1] - x[:, 2:3]) + 0.3
    return x, y

validation_x, validation_y = batch()
batches = [batch() for _ in range(12)]

def train_step(number, inputs):
    x, y = inputs
    loss = (model(x) - y).square().mean()
    loss.backward()
    return {"loss": loss.item()}

def evaluate():
    return (model(validation_x) - validation_y).square().mean()

with tempfile.TemporaryDirectory() as directory:
    run = Replay.create(directory, opt, model.named_parameters(),
                        training=TrainingState(model))
    result = run.optimize(
        0, strategy="bayes", seed=17, max_trials=6,
        search_space={"lr": [0.001, 0.01, 0.03, 0.1, 0.2],
                      "weight_decay": [0.0, 0.01, 0.1]},
        horizon=12, prune_every=4, prune_margin=0.01,
        batches=batches, train_step=train_step, evaluate=evaluate,
        mode="min", adopt=True,
    )
    tips = run.branches()
    for t in result.trials:
        print(t.params, tips[t.branch], "pruned" if t.pruned else t.score)
    print("Updates", sum(tips[t.branch] for t in result.trials))
    print("Selected", result.best_params, result.best_score)
    assert tips["main"] == 0
    assert run.name == result.best_branch and run.step == 12
    assert evaluate().item() == result.best_score
```

Replace the temporary directory with a new persistent directory to inspect
branches after Python exits. Set `adopt=False` (the default) to leave the
original model, optimizer and cursor in place. Call
`run.checkout(result.best_branch)` later to select the winner.

### Comparing work on this example

The same script on CPU with PyTorch 2.5.1 and 2.14.1 selected
`lr=0.2`, `weight_decay=0.1` and achieved validation MSE 0.128071 in all
three runs. Recreate the model and data with the same seed for each run.

| Configuration | Branches | Stopped early | Optimizer updates |
| --- | ---: | ---: | ---: |
| Grid, `max_trials=15`, pruning off | 15 | 0 | 180 |
| Bayesian, `max_trials=6`, pruning off | 6 | 0 | 72 |
| Bayesian with pruning as above | 6 | 4 | 40 |

The first sampled point happened to win on this synthetic problem.
The update counts exclude validation cost and do not establish a speedup
or predict how often a smaller budget will find the best settings.

## Candidate selection

- Grid mode rejects a space larger than `max_trials`. Bayesian mode tests
  up to `max_trials` unique points from the supplied finite grid. A pruned
  trial consumes one slot. Use a grid with at most 4,096 combinations and
  request at most 128 evaluations in Bayesian mode. The default budget is 32.
- Supply ordered axes and a nonnegative integer `seed`. A private NumPy
  generator chooses the first point and breaks acquisition ties. Until two
  finite completed scores exist, the next point maximizes distance from
  previously sampled points. Coordinates use the normalized sorted ranks
  of each setting, including the two components of `betas`.
- Subsequent points maximize expected improvement under a Gaussian process
  with a fixed radial basis kernel fitted to the finite final scores. The
  objective is negated for `mode="min"`. Different observed scores can change
  the search order even with the same seed. The method chooses among the supplied
  values and gives no guarantee of finding the optimum within a partial budget.
- `seed` controls candidate selection only. Seed the training code separately.
  Use `TrainingState` to restore tracked random generators, buffers, module modes
  and sampler position on each branch. Deterministic kernels and stable inputs
  are still needed for reproducible scores.

## Early stopping and scoring

With `prune_every=None`, Replay calls `evaluate()` once per candidate after
`horizon` optimizer updates. A positive integer smaller than `horizon` adds
evaluations at multiples of this interval before the final score. With
`horizon=12` and `prune_every=4`, checks occur after updates 4 and 8. The
final comparison always uses update 12.

At each check, Replay compares the current score with the median at the
same training age among earlier trials that reached the full horizon with
a finite final score. It stops a trial when the score is worse by more than
`prune_margin`, an absolute tolerance in the objective's units (default
0). A nonfinite intermediate score or nonfinite optimizer state stops that
branch immediately at the check. Without a usable reference, a finite
score continues. Pruning saves updates but introduces extra evaluations
and can discard slow-starting candidates.

Use a stable validation set and put stochastic layers in evaluation mode
for scoring. Replay runs the callback without gradients and checks for
mutations to the weights and optimizer. Tracked training state and default
RNGs are restored around interim evaluations. Keep external data iterators
and other side effects separate. Use a held-out test set for the final
assessment.

Stopped branches remain available at their last recorded step. Their
`trial.pruned` flag is true and their `score` is NaN. Only eligible final
scores can win. If no trial qualifies, Replay raises `ValueError` and
retains the recorded branches. Completed studies publish scores and any
intermediate measurements in one SQLite transaction. If a callback raises,
the original training handle is restored and no partial ranking is published.
Already recorded steps and initial forks remain available.

---

Previous: [Training guard](guard.md) · [All pages](README.md) · Next: [Integrations](integrations.md)
