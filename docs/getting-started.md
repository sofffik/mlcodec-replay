# Getting started

## Install

```bash
python -m pip install "mlcodec-replay[torch]"
```

Ready packages for Linux (x86-64 and ARM64), macOS and 64-bit Windows need no C compiler. Elsewhere pip builds from source and needs Clang or GCC.

| Requirement | Notes |
| --- | --- |
| Python 3.8 or newer, NumPy | |
| C compiler | Only to build from source: Clang or GCC, on Windows the build downloads Zig by itself |
| x86-64 with FMA, or ARM64 | |
| PyTorch | Only for recording. Reading works with NumPy alone |
| CUDA | Only for recording and restoring on the GPU |

[Compatibility](compatibility.md) says which systems and versions were tested.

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

## Next

- Put Replay into a real loop, with clipping, accumulation and a scheduler: [In your training loop](recording.md#in-your-training-loop)
- Large model on a GPU: [Recording from the GPU](recording.md#from-the-gpu)
- Continue after a crash: [Resuming](resuming.md)
- Compare two steps or try something else from a step: [Restoring, comparing and branching](restoring.md)
- What a history contains, and the words used in these pages: [Concepts](concepts.md)
- Something went wrong: [Troubleshooting](troubleshooting.md)

---

[All pages](README.md) · Next: [Concepts](concepts.md)
