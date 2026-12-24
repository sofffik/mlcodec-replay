"""The smallest use: record ten steps, go back to step 4, return.   python examples/minimal.py"""
import os
import tempfile

import torch
from mlcodec_replay import Replay

torch.manual_seed(0)
model = torch.nn.Linear(8, 2)
opt = torch.optim.AdamW(model.parameters(), lr=0.001)

with tempfile.TemporaryDirectory() as folder:
    run = Replay.create(os.path.join(folder, "run"), opt, model.named_parameters())
    seen = {}                                            # copies, only to compare at the end
    for step in range(1, 11):
        opt.zero_grad()
        model(torch.randn(16, 8)).square().mean().backward()
        run.record()                                     # in place of opt.step()
        seen[step] = model.weight.detach().clone()

    run.restore(4)
    print("step", run.step, "of", run.head, "- same weights as after step 4:", torch.equal(model.weight, seen[4]))
    run.restore()
    print("step", run.step, "of", run.head, "- same weights as after step 10:", torch.equal(model.weight, seen[10]))
