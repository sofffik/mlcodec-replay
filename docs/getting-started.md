# Getting started

## Install

```bash
git clone https://github.com/sofffik/mlcodec-replay
cd mlcodec-replay
python -m pip install ".[torch]"
```

| Requirement | Notes |
| --- | --- |
| Python 3.8 or newer, NumPy | |
| C compiler | Clang or GCC. On Windows use the ready package below, or let the build download Zig by itself |
| x86-64 with FMA, or ARM64 | |
| PyTorch | Only for recording. Reading works with NumPy alone |
| CUDA | Only for recording and restoring on the GPU |

Ready package for 64-bit Windows, without a compiler. Install PyTorch separately:

```bash
python -m pip install https://github.com/sofffik/mlcodec-replay/releases/download/v1.4.0/mlcodec_replay-1.4.0-py3-none-win_amd64.whl
```

## Record a first history

Call `run.record()` where you called `optimizer.step()`. It runs the optimizer once and stores the step.

```python
import torch
from mlcodec_replay import Replay

torch.manual_seed(0)
model = torch.nn.Linear(8, 2)
opt = torch.optim.AdamW(model.parameters(), lr=0.001)
run = Replay.create("first-run", opt, model.named_parameters())

for _ in range(10):
    opt.zero_grad()
    loss = model(torch.randn(16, 8)).square().mean()
    loss.backward()
    run.record(metrics={"loss": loss.item()})

after_ten = model.weight.detach().clone()
```

## Go back and return

```python
run.restore(4)                              # weights, moments and counters of step 4
print(run.step, run.head, run.metrics())    # 4 10 and the loss of step 4
run.restore()                               # the latest step again
assert torch.equal(model.weight, after_ten)
```

## Check a history

```python
assert all(row["valid"] for row in run.verify())
```

The same from a terminal: `mlcodec-replay verify first-run`.

## Words used in these pages

| Word | Meaning |
| --- | --- |
| History | A directory with an index and one file for every step |
| Step | One optimizer update |
| Full state | A complete copy of weights and optimizer state, written every `checkpoint_interval` steps |
| Branch | A line of steps with a name. The first one is `main` |
| Tip, `run.head` | The latest step of the branch |
| Cursor, `run.step` | The step that is selected now |
| Level | How steps are coded. `"balanced"` is the default, `"adaptive"` is the most compact and the one for the GPU |

## Next

- Large model on a GPU: [Recording from the GPU](recording.md#from-the-gpu)
- Continue after a crash: [Resuming](resuming.md)
- Compare two steps or try something else from a step: [Restoring, comparing and branching](restoring.md)
