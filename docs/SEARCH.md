# Choosing optimizer settings within a training budget

`Replay.optimize()` trains real branches from a selected step. The default
`strategy="grid"` evaluates all combinations in the supplied order. Choose
`strategy="bayes"` to use completed validation scores to select subsequent
combinations. Both strategies support pruning against earlier trials.

## Reproducible CPU example

Run this example with PyTorch and the standalone package installed. It fits a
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
