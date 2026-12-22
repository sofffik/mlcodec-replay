"""CPU crash/restart soak test against independent, uninterrupted AdamW training.

Example: python benchmarks/replay_soak.py --installed --steps 1000 --json result.json
The temporary history is removed on exit. Use --installed to exercise the standalone
package, or run against the compiled checkout by default.

Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
import argparse
from contextlib import nullcontext
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch


SEED = 831
INTERVAL = 50
CRASH_CODE = 73


class Session:
    def __init__(self, api, seed=SEED):
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        nn = torch.nn
        self.model = nn.Sequential(nn.Linear(24, 128), nn.BatchNorm1d(128), nn.GELU(),
                                   nn.Dropout(0.15), nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1))
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=0.003, foreach=False)
        self.schedule = torch.optim.lr_scheduler.StepLR(self.opt, step_size=250, gamma=0.65)
        self.data = torch.Generator().manual_seed(seed + 1)
        self.context = api.TrainingState(self.model, scheduler=self.schedule, generators={"data": self.data})

    @staticmethod
    def target(x):
        return 0.6 * x[:, :1].sin() + 0.3 * x[:, 1:2] * x[:, 2:3] + 0.1 * x[:, 3:4].square()

    @torch.no_grad()
    def validation_mse(self):
        x = torch.randn(2048, 24, generator=torch.Generator().manual_seed(73))
        self.model.eval()
        try:
            return (self.model(x) - self.target(x)).square().mean().item()
        finally:
            self.model.train()

    def update(self, run=None, crash=False):
        self.opt.zero_grad(set_to_none=True)
        x = torch.randn(64, 24, generator=self.data)
        noise = 0.01 * (random.random() - np.random.random())
        loss = (self.model(x) - (self.target(x) + noise)).square().mean()
        loss.backward()
        if run is None:
            self.opt.step()
            self.schedule.step()
        else:
            def after_step():
                self.schedule.step()
                if crash:
                    # The tensors have changed but this step is not yet committed.
                    os._exit(CRASH_CODE)

            run.record(metrics={"loss": loss.item()}, after_step=after_step)
        return loss.item()

    def compare(self, saved, step):
        for name, p in self.model.named_parameters():
            adam = self.opt.state[p]
            parts = {"w": p, "m": adam["exp_avg"], "v": adam["exp_avg_sq"], "step": adam["step"]}
            for key, expected in parts.items():
                actual = saved[name][key]
                array = expected.detach().numpy().reshape(-1)
                if (actual.dtype != array.dtype or actual.shape != array.shape
                        or actual.tobytes() != array.tobytes()):
                    raise AssertionError("step %d, tensor %s/%s differs" % (step, name, key))


def recording(run, args):
    if args.commit_every == 1:
        return nullcontext(run)
    return run.async_writer(max_pending=2 * args.commit_every, commit_every=args.commit_every)


def boundary(args):
    return (args.crash_step - 1) // args.commit_every * args.commit_every


def prefix(api, path, args):
    split = boundary(args)
    session = Session(api)
    run = api.Replay.create(path, session.opt, session.model.named_parameters(),
                            training=session.context, checkpoint_interval=INTERVAL,
                            adaptive=True, level=args.level, threads=1)
    start = perf_counter()
    with recording(run, args) as writer:
        for _ in range(split):
            session.update(writer)
        if writer is not run:
            writer.flush()
        print(json.dumps({"seconds": perf_counter() - start}), flush=True)
        # The last incomplete group is accepted only in memory. Exit inside
        # after_step, before the crash step itself can complete that group.
        for _ in range(split + 1, args.crash_step):
            session.update(writer)
        session.update(writer, crash=True)
    raise AssertionError("the simulated crash did not occur")


def exercise(api, args, path):
    split = boundary(args)
    command = [sys.executable, str(Path(__file__).resolve()), "--prefix", str(path),
               "--steps", str(args.steps), "--crash-step", str(args.crash_step)]
    command.extend(["--commit-every", str(args.commit_every), "--level", args.level])
    if args.installed:
        command.append("--installed")
    child = subprocess.run(command, stdout=subprocess.PIPE, text=True, timeout=max(120, split))
    if child.returncode != CRASH_CODE:
        raise AssertionError("unexpected child exit %d" % child.returncode)
    prefix_seconds = json.loads(child.stdout.splitlines()[-1])["seconds"]
    session = Session(api, seed=99)
    start = perf_counter()
    run = api.Replay.resume(path, session.opt, session.model.named_parameters(),
                            training=session.context, threads=1)
    resume_seconds = perf_counter() - start
    if (run.name, run.step, run.head) != ("main", split, split):
        raise AssertionError("uncommitted or lost update")
    contexts = {split: session.context.capture()}
    start = perf_counter()
    with recording(run, args) as writer:
        for _ in range(split, args.steps):
            session.update(writer)
    suffix_seconds = perf_counter() - start
    contexts[args.steps] = session.context.capture()
    size = run.storage()
    start = perf_counter()
    checks = run.verify()
    if len(checks) != args.steps + 1 or not all(row["valid"] for row in checks):
        raise AssertionError("integrity check failed")
    verify_seconds = perf_counter() - start

    # Compare against plain PyTorch, independently of Replay's own integrity checks.
    # Read one interval at a time to keep reference memory bounded.
    plain = Session(api)
    initial = plain.validation_mse()
    if split == 0 and plain.context.capture() != contexts[0]:
        raise AssertionError("initial training context differs")
    plain_seconds = 0.
    for start_step in range(0, args.steps + 1, INTERVAL):
        numbers = range(max(1, start_step), min(start_step + INTERVAL, args.steps + 1))
        states = run.restore_many(numbers, workers=1)
        for step in numbers:
            start = perf_counter()
            loss = plain.update()
            plain_seconds += perf_counter() - start
            plain.compare(states[step], step)
            if loss != run.metrics(step)["loss"]:
                raise AssertionError("loss differs at step %d" % step)
            if step in contexts and plain.context.capture() != contexts[step]:
                raise AssertionError("training context differs at step %d" % step)
    final = plain.validation_mse()

    # Rewind and replay a short suffix including Dropout and the scheduler.
    anchor = args.steps - min(5, args.steps)
    run.branch(anchor, name="retry")
    for _ in range(anchor, args.steps):
        session.update(run)
    difference = run.diff(args.steps, args.steps, other_branch="main")
    if (any(part["changed"] for tensor in difference["tensors"].values() for part in tensor.values())
            or session.context.capture() != contexts[args.steps] or session.validation_mse() != final):
        raise AssertionError("branch retry diverged")
    return {
        "torch": str(torch.__version__), "numpy": np.__version__,
        "package": version("mlcodec-replay") if args.installed else "checkout",
        "level": args.level,
        "device": "cpu", "threads": 1, "optimizer": "AdamW", "checkpoint_interval": INTERVAL,
        "parameters": sum(p.numel() for p in plain.model.parameters()), "batch_size": 64,
        "writer": "sync" if args.commit_every == 1 else "async",
        "commit_every": args.commit_every, "max_pending": 2 * args.commit_every if args.commit_every > 1 else 0,
        "steps": args.steps, "crash_during_step": args.crash_step, "resumed_step": split,
        "states_verified_including_initial": len(checks), "byte_identical_updates": args.steps,
        "equal_training_context_steps": list(contexts), "branch_retry_from": anchor,
        "branch_matches": True, "initial_validation_mse": initial, "final_validation_mse": final,
        "main_storage_before_branch": size,
        "elapsed_seconds": {"plain_updates": plain_seconds, "recorded_updates": prefix_seconds + suffix_seconds,
                            "resume": resume_seconds, "verify": verify_seconds},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--installed", action="store_true")
    parser.add_argument("--level", choices=("adaptive", "balanced"), default="balanced")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--crash-step", type=int)
    parser.add_argument("--commit-every", type=int, default=1,
                        help="1 for sync, larger values for background groups with two groups of queue capacity")
    parser.add_argument("--json", type=Path, help="new file for the measured result")
    parser.add_argument("--prefix", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.crash_step is None:
        args.crash_step = max(2, args.steps // 2)
    if not 2 <= args.crash_step <= args.steps:
        parser.error("require 2 <= crash step <= total steps")
    if not 1 <= args.commit_every <= args.steps:
        parser.error("require 1 <= commit interval <= total steps")
    if args.json and args.json.exists():
        parser.error("choose a new JSON output file")
    if args.installed:
        import mlcodec_replay as api
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        import mlcodec_replay as api
    torch.set_num_threads(1)
    if args.prefix:
        prefix(api, args.prefix, args)
    with TemporaryDirectory() as tmp:
        result = exercise(api, args, Path(tmp) / "history")
    report = json.dumps(result, indent=2, allow_nan=False)
    print(report)
    if args.json:
        with args.json.open("x", encoding="utf-8") as f:
            f.write(report + "\n")


if __name__ == "__main__":
    main()
