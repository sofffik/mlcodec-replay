# Distributed training

Use `DistributedReplay` when every worker owns the same complete FP32 model
and optimizer. PyTorch DDP synchronizes gradients during backward. Replay
records an independent history per rank, then compares optimizer state
digests across the default process group. Rank-local metrics, sampler
positions, buffers and random streams can differ.

## Run a two-worker example

[Install Replay](getting-started.md#install) and a build of PyTorch with Gloo.
Save the following as `train_ddp.py`.

```python
from datetime import timedelta
import os

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from mlcodec_replay import TrainingState
from mlcodec_replay.distributed import DistributedReplay


def train():
    rank = dist.get_rank()
    torch.manual_seed(4100 + rank)
    model = DistributedDataParallel(
        torch.nn.Sequential(torch.nn.Linear(8, 4), torch.nn.Dropout(0.2))
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, foreach=False)
    context = TrainingState(model)
    args = ("ddp-history", opt, model.named_parameters())
    if os.environ.get("RESUME"):
        run = DistributedReplay.resume(
            *args, branch=os.environ.get("BRANCH", "main"), training=context
        )
        if rank == 0:
            print(run.recovery, flush=True)
    else:
        run = DistributedReplay.create(*args, training=context, checkpoint_interval=5)
    stop = run.step + 10
    while run.step < stop:
        opt.zero_grad(set_to_none=True)
        inputs = torch.randn(16, 8) + rank
        loss = model(inputs).square().mean()
        loss.backward()
        run.record(metrics={"loss": loss.item()})
    if rank == 0:
        print(run.name, run.step, flush=True)


if __name__ == "__main__":
    dist.init_process_group("gloo", timeout=timedelta(seconds=90))
    try:
        train()
    finally:
        dist.destroy_process_group()
```

Run the first command in an empty working directory containing the script.
The second invocation continues from the latest common state. The third
opens the first worker's completed history.

```bash
torchrun --standalone --nproc-per-node=2 train_ddp.py
RESUME=1 torchrun --standalone --nproc-per-node=2 train_ddp.py
mlcodec-replay ui ddp-history/rank-00000 --open
```

Each directory such as `rank-00000` is an ordinary Replay history. Keep all
worker directories together. Storage and local writing costs scale with
worker count. Each rank needs its own persistent directory when running
on multiple hosts.

## Startup and failure behavior

All workers must call the same operations in the same order. Use one
synchronized backward pass per update and call `run.record()` in place of
`optimizer.step()`. An optional `after_step=scheduler.step` runs on each
worker. Register the scheduler and a stateful sampler with `TrainingState`
when their state affects subsequent steps.

- `create()` registers a common session identifier and saves each worker's
  rank and world size. Initial parameters, optimizer state and layout must
  agree. After a failed creation, investigate the error and use a fresh
  destination.
- `record()` waits for all local writes and a digest comparison across ranks.
  A changed learning rate, divergent optimizer tensor, nonfinite optimizer
  state or failed local write stops recording on all participating workers.
  `run.step` reports the last acknowledged step. A worker's local disk may
  contain a later step if another worker failed.
- `resume()` verifies each local chain and finds the newest finite step with
  identical parameter bits, optimizer tensors and settings across workers.
  A complete matching step is usable even if the processes stopped before
  acknowledging it. If any tip is ahead of that step, all ranks continue
  on a shared `ddp-recovery-…` branch. The source branches remain available.
  Save `run.name` for future restarts and set `BRANCH` to this name on all
  workers. If there is no common verified state, recovery raises.
- A timeout, communication error or worker crash requires the supervisor
  to restart the process group. Set the timeout high enough for ordinary
  storage and verification on the slowest worker. Local SQLite commits are
  independent. A stopped worker cannot commit or roll back another worker's
  files.

Run with the same world size, session and rank assignments on every restart.
Keep each worker's history under a single writer. Use `run.local` for inspection.
Changing its branch or recording separately breaks coordination. Supply any
frozen parameters outside the optimizer separately. Sharded optimizers, FSDP,
elastic resizing, asynchronous recording and NCCL-only groups are unsupported.

The two-process tests use PyTorch DDP with a CPU FileStore test transport and
also exercise Gloo on systems that allow local interface discovery. The
FileStore transport is confined to the tests.

## Check the installed package

From the repository root, with the package installed, run

```bash
python tests/test_replay_distributed.py --installed -v TestDistributed.test_gloo_ddp
```

This starts two CPU processes on a single host using Gloo and loopback.
It compares both workers with an independent, uninterrupted DDP run,
including the exact weights, AdamW moments, counters and rank-local Torch
RNG after recovery. It injects a failed write on one worker, divergent
learning rates and a missing history object. A missing Gloo backend or
denied access to network interfaces fails this explicit check. To exercise
the same scenarios with the test-only FileStore transport, substitute
`TestDistributed.test_file_store_ddp` on a Gloo-capable build.

---

Previous: [Integrations](integrations.md) · [All pages](README.md) · Next: [Troubleshooting](troubleshooting.md)
