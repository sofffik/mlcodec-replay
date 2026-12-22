# MLCodec Replay

Replay remembers every step of training a neural network, so that you can go back to any of them and get exactly the same
model: every weight and all of the optimizer's memory, down to the last bit.

A full copy of a model with its optimizer takes 12 bytes per parameter. Replay stores only what changed the model, the
gradient, in compressed form. To go back, it repeats the optimizer's arithmetic from the last full copy and checks the
result. Nothing is rounded or left out.

| Training | Gradient in Replay, bytes per parameter | The same gradient with zstd | Full copy |
| --- | ---: | ---: | ---: |
| BF16 | 0.92 | 1.03 | 12 |
| BF16 with gradient clipping | 0.92 | 2.05 | 12 |
| Four BF16 batches added up | 1.43 | 1.55 | 12 |
| FP32 | 2.44 | 2.55 | 12 |

Measured on Pythia-160m (162 million parameters) with real text on a T4 GPU. A step file is about 2 % larger than its gradient.
Recording added 3-12 % to a BF16 training step and 12-18 % with FP32. [All results](docs/RESULTS.md), with losses and limits.

## When to use it

Use it when a step cannot be computed again: the data stream is gone, the same code gives other bits, or the reader has no
GPU, no model code or no data.

If your training repeats exactly, a full copy every 10 to 70 steps plus recomputation is cheaper in storage and added
time. Replay has [a mode for this case](#steps-without-gradient-for-training-that-repeats-exactly) that also checks that every
recomputed step is the same.

It works with PyTorch AdamW, Adam without weight decay, and SGD, with dense FP32 parameters.

## Install

```bash
git clone https://github.com/sofffik/mlcodec-replay
cd mlcodec-replay
python -m pip install ".[torch]"
```

It needs NumPy and a C compiler: Clang or GCC, on Windows the build downloads Zig by itself, which can take several minutes. x86-64 processors need FMA. Reading a history
works without PyTorch: `python -m pip install .`

## Start

```python
import torch
from mlcodec_replay import Replay

model = torch.nn.Linear(8, 2)
opt = torch.optim.AdamW(model.parameters(), lr=0.001)
run = Replay.create("my-run", opt, model.named_parameters())

for _ in range(5):
    opt.zero_grad()
    model(torch.randn(16, 8)).square().mean().backward()
    run.record()                 # in place of opt.step()

run.restore(3)                   # the model and the optimizer are as they were after step 3
run.branch(name="other")         # go on from here without losing the first run
```

## Record from the GPU

`level="adaptive"` is the compact form and the only one that can be written from the GPU.

```python
run = Replay.create("run", opt, model.named_parameters(), level="adaptive")   # opt = AdamW(..., fused=True)
with run.gpu_writer() as writer:
    for batch in batches:
        loss(batch).backward()
        writer.record()            # in place of opt.step()
```

The GPU codes the gradient and checks by 64-bit checksums that the recorded recipe gives the same state as PyTorch did. In a
settled run little more than the coded gradient is copied to the host. The second step also copies samples of the gradient,
and clipping needs a small sample in every step. The files are ordinary steps that any CPU restores. The first step of a new optimizer
takes the slower CPU path. If your PyTorch version computes AdamW in a way Replay does not know, the affected steps are
stored as full states, and after two of them the writer warns and continues on the CPU path. `gpu_writer()` needs all
parameters on one CUDA device. Up to `max_pending` accepted steps are lost if the process dies.

### Going back

`run.restore(step)` starts at the nearest full state and applies the recorded steps. If the parameters of the optimizer are on a
CUDA device, the GPU decodes and applies them, and so it does for `verify()` and `resume()`. This needs video memory for a second copy of
weights and moments. A reader without an optimizer can ask for it with `restore(step, device="cuda")`, and `device="cpu"` turns
it off. Both ways give the same bits and the same messages about damaged files: the GPU finds the first step it cannot
confirm, and the CPU applies this one step to name the reason. Without enough video memory the CPU does all of it, with a warning.

### Steps without gradient, for training that repeats exactly

If the same batch on the same machine gives the same bits again, the gradient need not be stored:

```python
run = Replay.create("run", opt, names, level="adaptive", checkpoint_interval=20, training=TrainingState(model))
with run.gpu_writer(gradient=False) as writer:
    for number, batch in enumerate(batches, 1):
        loss(batch).backward()
        writer.record()                                      # checksums only, some kilobytes

run.recompute(35, train_step=lambda number: loss(batches[number - 1]).backward())
```

`recompute()` starts from the last full state, trains again and compares the checksums of all tensors after every step. If a
step gives other bits, it raises `NotRepeatable` with the step and the names of the tensors, and the optimizer returns to that
full state. So try `recompute()` after the first few steps. If it fails, record with gradients. `record(gradient=True)`
keeps the gradient of single steps, and `restore()` works up to the first step without one. To reopen such a
history with an optimizer, pass the same `train_step` to `Replay.open()`.

A new `level="adaptive"` history needs Replay 1.4 or newer. Histories of all earlier versions can be read and continued.
The default `level="balanced"` keeps the format of 1.0.

The compact level uses three properties of real gradients, without loss: the scale changes from row to row, many rows are
nearly multiples of a few common vectors (the output table of a language model), and gradient clipping multiplies every value
by one factor.

## Guides

| You need to | Read |
| --- | --- |
| Continue after a process stops | [Resume](docs/GUIDE.md#resume-after-an-interruption) |
| Compare steps, roll back, branch | [Record and revisit](docs/GUIDE.md#record-and-revisit-training) |
| Try another learning rate on a saved step | [Preview an update](docs/GUIDE.md#try-another-learning-rate-without-a-second-backward-pass) |
| See the history in a browser | [Dashboard](docs/GUIDE.md#open-the-local-dashboard), [Studio](docs/STUDIO.md) |
| Catch and retry a bad step by itself | [Training guard](docs/GUARD.md) |
| Search for optimizer settings from a saved step | [Search](docs/SEARCH.md) |
| Tune size and full copies | [Storage](docs/STORAGE.md) |
| Limit the size of a history | [Retention](docs/RETENTION.md) |
| Use Transformers, Lightning, TensorBoard, MLflow, W&B or Jupyter | [Integrations](docs/INTEGRATIONS.md) |
| Train on several CPU workers | [Distributed](docs/DISTRIBUTED.md) |
| Work with single step files or NumPy | [Low-level files](docs/GUIDE.md#low-level-step-files) |
| Know what others have published | [Related work](docs/PRIOR_ART.md) |

[A local notebook](examples/Replay_Local.ipynb) in Russian shows a bad update, its retry and a search.
[Validation](checks/README.md) has the earlier CPU measurements.

## Licence

Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0: free for personal use, study and research. Commercial use needs a
written licence from the author. See [LICENSE.md](LICENSE.md) and [COMMERCIAL.md](COMMERCIAL.md).
