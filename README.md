# MLCodec Replay

**Go back to any step of a PyTorch training run and get exactly the same model, bit for bit.**

[![Licence: PolyForm Noncommercial](https://img.shields.io/badge/licence-PolyForm%20Noncommercial%201.0.0-blue)](LICENSE.md)
![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue)
![PyTorch: AdamW, Adam, SGD](https://img.shields.io/badge/PyTorch-AdamW%20%7C%20Adam%20%7C%20SGD-ee4c2c)
[![tests](https://github.com/sofffik/mlcodec-replay/actions/workflows/tests.yml/badge.svg)](https://github.com/sofffik/mlcodec-replay/actions/workflows/tests.yml)
[![Changelog](https://img.shields.io/badge/changelog-1.4.1-informational)](CHANGELOG.md)

[Documentation](docs/README.md) · [Getting started](docs/getting-started.md) · [Examples](examples/README.md) · [Use cases](docs/use-cases.md) · [Questions](docs/faq.md) · [API reference](docs/api.md) · [Results](docs/results.md) · [Changelog](CHANGELOG.md)

Replay remembers every step of training. A full copy of a model with its AdamW optimizer takes 12 bytes per parameter. Replay
stores only what changed the model, the gradient, in compressed form. To go back, it repeats the optimizer's arithmetic from the
last full copy and checks the result. Nothing is rounded or left out.

## How it works

![A step file holds the coded gradient and a checksum or an exact correction. To go back, Replay repeats the recorded steps from the last full copy and compares checksums.](docs/images/how-it-works.svg)

## Example: training breaks, go back

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/go-back-dark.svg">
  <img src="docs/images/go-back-light.svg" width="880" alt="Animation of a real run in four steps: train as usual with run.record(); after step 110 training breaks; run.restore(100) goes back; run.branch trains on with the old learning rate.">
</picture>

This is a real run of a small network with 4,417 parameters:

1. **Train.** Replay stores every step in a small file. The error falls to 0.04 at step 100.
2. **Break.** After step 110 the learning rate becomes 100 times too high. The error jumps to 289 and is still 0.31 at step 160.
3. **Go back.** `restore(100)` gives the weights and the optimizer of step 100; their SHA-256 is the same as during training.
4. **Train on.** A new branch keeps the old learning rate and ends at 0.005. Both runs stay in the history.

The [script](docs/images/go_back.py) repeats the run and draws the picture from its [numbers](docs/images/go-back.json).

## Features

- **Exact.** Weights, moments and counters come back bit for bit. Damaged files are found and named.
- **Compact.** 0.92 bytes per parameter and step for BF16 training, 13 times less than a full copy.
- **Records from the GPU.** The GPU codes the gradient, checks the step and also restores it.
- **Branches.** Go back, change something, train on, and keep both runs. Compare any two steps.
- **Restarts.** After a crash, training continues from the last verified step, with random generators and data position.
- **No lock-in to PyTorch.** Histories can be read with NumPy alone, on a machine without a GPU.

## Installation

```bash
git clone https://github.com/sofffik/mlcodec-replay
cd mlcodec-replay
python -m pip install ".[torch]"
```

The build needs a C compiler: Clang or GCC. On 64-bit Windows a ready package needs none:

```bash
python -m pip install https://github.com/sofffik/mlcodec-replay/releases/download/v1.4.1/mlcodec_replay-1.4.1-py3-none-win_amd64.whl
```

x86-64 processors need FMA. [Compatibility](docs/compatibility.md) lists what was tested. To read histories without PyTorch, use `python -m pip install .`

## Quick start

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

run.restore(3)                   # parameters and optimizer state are as they were after step 3
run.branch(name="other")         # go on from here without losing the first run
```

Complete programs: [examples](examples/README.md), among them a training script that is killed and goes on with the same bits.

Buffers such as BatchNorm statistics, random generators and the scheduler come back too if you record with a
[`TrainingState`](docs/resuming.md).

With `AdamW(..., fused=True)` on a CUDA device, record from the GPU:

```python
run = Replay.create("gpu-run", opt, model.named_parameters(), level="adaptive")
with run.gpu_writer() as writer:
    for batch in batches:
        opt.zero_grad()
        loss(batch).backward()
        writer.record()          # in place of opt.step()
```

## Results

Pythia-160m (162 million parameters), real text, one T4 GPU. Every restored step was exact.

| Training | Gradient in Replay | Same gradient, zstd | Full copy |
| --- | ---: | ---: | ---: |
| BF16 | **0.92** | 1.03 | 12 |
| BF16 with gradient clipping | **0.92** | 2.05 | 12 |
| Four BF16 batches added up | **1.43** | 1.55 | 12 |
| FP32 | **2.44** | 2.55 | 12 |

Bytes per parameter and step. A step file is about 2 % larger than its gradient. With clipping, pcodec needs 1.29 bytes.

Recording from the GPU added 40-100 ms to a step on this card. That is about 5 % of a BF16 step and 4-10 % of an FP32 step. A T4 has no BF16 cores, so its
BF16 steps are slow: on a newer card the percentage is probably higher, which has not been measured yet. To go back, Replay loads a
full state, about 3 s here, and then needs 0.13 s for each step. Training a step again takes 1.47 s. [Results](docs/results.md) has the method, the raw logs, the losses and the limits.

## When to use it, and when not

| Your case | Recommendation |
| --- | --- |
| A step cannot be computed again: the data stream is gone, or the same code gives other bits | **Replay** |
| Someone must read every step without a GPU, the model code or the data | **Replay** |
| Training repeats bit for bit and storage matters most | A full copy every 12 steps or less often, plus recomputation, is cheaper. Replay can [check that recomputation](docs/recording.md#steps-without-gradient) |
| Only the final model matters | Ordinary checkpoints |

[Use cases](docs/use-cases.md) says what was tried on real models and what was not.

### Limits

- **Optimizers:** AdamW, Adam without weight decay, and SGD.
- **Model:** dense FP32 parameters. Training under BF16 autocast is supported, parameters stored as BF16 are not.
- **One GPU.** `gpu_writer()` needs a fused AdamW with all parameters on one CUDA device. FSDP, ZeRO and tensor parallelism are not
  supported. Distributed recording covers [DDP on the CPU](docs/distributed.md).
- **Video memory.** Restoring on the GPU is fastest with room for a second copy of weights and moments. With less, the state goes through
  the GPU in slices. On an almost full card the CPU does the work, exactly but slower.
- **Training guard** works with direct recording only, not with `gpu_writer()`.
- **Largest model measured:** 162 million parameters.
- Checksums find damage. They do not protect from forgery.

## Documentation

| | |
| --- | --- |
| **Start** | [Getting started](docs/getting-started.md) · [Examples](examples/README.md) · [Use cases](docs/use-cases.md) · [Concepts](docs/concepts.md) · [Recording](docs/recording.md) · [Restoring and branching](docs/restoring.md) · [Resuming](docs/resuming.md) |
| **Tools** | [Dashboard](docs/dashboard.md) · [Command line](docs/command-line.md) · [Training guard](docs/guard.md) · [Settings search](docs/search.md) · [Integrations](docs/integrations.md) |
| **Help** | [Questions](docs/faq.md) · [Troubleshooting](docs/troubleshooting.md) · [Compatibility](docs/compatibility.md) |
| **Reference** | [API](docs/api.md) · [Storage](docs/storage.md) · [Retention](docs/retention.md) · [Step files](docs/step-files.md) |
| **Background** | [Results](docs/results.md) · [Mathematics](docs/mathematics.md) · [Related work](docs/related-work.md) · [Architecture](docs/architecture.md) |

## Contributing and security

Bug reports are welcome, see [CONTRIBUTING.md](CONTRIBUTING.md) and the [code of conduct](CODE_OF_CONDUCT.md). For histories from people you do not trust, read
[SECURITY.md](SECURITY.md) first.

## Citation

```bibtex
@software{budman_mlcodec_replay,
  author  = {Budman, Sofia},
  title   = {MLCodec Replay: a lossless history of every optimizer step},
  year    = {2026},
  version = {1.4.1},
  url     = {https://github.com/sofffik/mlcodec-replay}
}
```

## Licence

Copyright (c) 2026 Sofia Budman. [PolyForm Noncommercial 1.0.0](LICENSE.md): free for personal use, study, research and
noncommercial organisations. Companies can evaluate it free for 60 days, without production use. Other commercial use needs a [written licence](COMMERCIAL.md).
