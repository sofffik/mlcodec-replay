"""Training breaks. Find the last good step from the recorded losses, go back, train on with other settings, keep both runs.

python examples/broken_run.py
"""
import os
import tempfile

import torch
from mlcodec_replay import Replay

torch.manual_seed(0)
x = torch.rand(4096, 2) * 2 - 1
y = torch.sin(3 * x[:, :1]) * torch.cos(2 * x[:, 1:])
model = torch.nn.Sequential(torch.nn.Linear(2, 64), torch.nn.Tanh(), torch.nn.Linear(64, 1))
opt = torch.optim.AdamW(model.parameters(), lr=0.003)


def train(run, last, rate):
    for step in range(run.step + 1, last + 1):
        pick = torch.randint(0, len(x), (256,), generator=torch.Generator().manual_seed(step))
        for group in opt.param_groups:
            group["lr"] = rate(step)
        opt.zero_grad()
        loss = (model(x[pick]) - y[pick]).square().mean()
        loss.backward()
        run.record(metrics={"loss": loss.item()})        # the loss before this update


with tempfile.TemporaryDirectory() as folder:
    run = Replay.create(os.path.join(folder, "run"), opt, model.named_parameters())
    train(run, 150, lambda step: 0.003 if step <= 110 else 0.3)      # someone sets a learning rate 100 times too high
    losses = [run.metrics(step=s)["loss"] for s in range(1, 151)]

    jump = next(i for i in range(10, 150) if losses[i] > 5 * max(losses[i - 10:i])) + 1       # losses[0] belongs to step 1
    good = jump - 10                                     # a bad update shows in the loss only later, so leave some room
    print("the loss jumps at step %d: %.3f -> %.3f; back to step %d" % (jump, losses[jump - 2], losses[jump - 1], good))

    run.restore(good)
    run.branch(name="old-rate")
    train(run, 150, lambda step: 0.003)
    print("loss at step 150: main %.4f, old-rate %.4f" % (losses[-1], run.metrics()["loss"]))
    print("both runs are kept:", run.branches())
