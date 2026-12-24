"""Replay in an ordinary training script: scheduler, gradient clipping, dropout, shuffled data. The process is killed in the middle,
started again, and ends with the same bits as a run that was never interrupted.

python examples/resume_after_crash.py
"""
import hashlib
import os
import subprocess
import sys
import tempfile

import torch
from mlcodec_replay import Replay, TrainingState

STEPS, CRASH = 40, 17


def train(folder, crash=False):
    torch.manual_seed(7)
    model = torch.nn.Sequential(torch.nn.Linear(8, 32), torch.nn.BatchNorm1d(32), torch.nn.ReLU(), torch.nn.Dropout(0.1), torch.nn.Linear(32, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS)
    data = torch.Generator().manual_seed(42)             # decides the order of the data

    # The four lines that Replay adds. Everything else is the script as it was.
    training = TrainingState(model, scheduler=schedule, generators={"data": data})
    start = Replay.resume if os.path.isdir(folder) else Replay.create
    run = start(folder, opt, model.named_parameters(), training=training)
    print("  starts after step", run.step)

    x = torch.randn(1024, 8, generator=torch.Generator().manual_seed(1))
    y = x[:, :1] * x[:, 1:2]
    while run.step < STEPS:
        pick = torch.randint(0, len(x), (64,), generator=data)
        opt.zero_grad(set_to_none=True)
        loss = (model(x[pick]) - y[pick]).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        run.record(metrics={"loss": loss.item()}, after_step=schedule.step)      # in place of opt.step() and schedule.step()
        if crash and run.step == CRASH:
            print("  killed after step", run.step, flush=True)
            os._exit(1)                                  # no clean-up, as when the machine goes away

    digest = hashlib.sha256()
    for value in list(model.state_dict().values()) + [s[k] for s in opt.state.values() for k in ("exp_avg", "exp_avg_sq")]:
        digest.update(value.detach().numpy().tobytes())
    print("  ends at step", run.step, "with sha256", digest.hexdigest()[:16])
    return digest.digest()


if __name__ == "__main__":
    if len(sys.argv) > 1:                                # the process that will be killed
        train(sys.argv[1], crash=True)
    else:
        with tempfile.TemporaryDirectory() as root:
            print("never interrupted", flush=True)
            whole = train(os.path.join(root, "a"))
            print("interrupted", flush=True)
            assert subprocess.run([sys.executable, __file__, os.path.join(root, "b")]).returncode == 1
            print("another process goes on", flush=True)
            same = train(os.path.join(root, "b")) == whole
            print("the same bits:", same)
            sys.exit(not same)
