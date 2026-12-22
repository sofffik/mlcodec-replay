"""Time installed Replay step codecs on the same AdamW updates, on CPU.

    python benchmarks/replay_adaptive.py --steps 2 --repeats 1
    python benchmarks/replay_adaptive.py --json paired.json
    python benchmarks/replay_adaptive.py --unfused --json unfused.json

Use --levels balanced with Replay 1.2, and compare the trajectory digests
against a 1.3 run in the same environment. Requires scikit-learn and PyTorch.
The timers cover encode_step and load_step on bytes in memory. They exclude
training, Top-K selection, tensor capture, recipe selection, the initial base,
index, disk I/O, validation and loading decoded arrays into a live model.

Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns

import numpy as np
from sklearn.datasets import load_digits
import torch
from torch import nn

import mlcodec_replay as replay


MODES = ("top1", "top10", "dense", "autocast")
LEVELS = ("balanced", "adaptive")
HP = dict(lr=0.0005, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
WARMUP = 3
BATCH = 64
PARTS = ("w", "m", "v", "step")


def check(truth, restored):
    if truth.keys() != restored.keys():
        raise AssertionError("different parameter names")
    for name, expected in truth.items():
        actual = restored[name]
        if expected.keys() != actual.keys() or set(actual) != set(PARTS):
            raise AssertionError("missing or unexpected state for " + name)
        for part in PARTS:
            a, b = expected[part], actual[part]
            if (a.dtype != b.dtype or a.shape != b.shape
                    or not np.array_equal(a.view(np.uint8), b.view(np.uint8))):
                raise AssertionError("different bits in %s/%s" % (name, part))


def measure(rec, snapshot, truth, parent):
    prev, gradients, meta = snapshot
    groups = rec._groups(prev, gradients, meta, truth)
    start = perf_counter_ns()
    blob = replay.encode_step(rec.kind, groups, prev, gradients, truth,
                              level=rec.level, threads=1)
    written = perf_counter_ns()
    decoded = replay.load_step(blob, parent, threads=1)
    end = perf_counter_ns()
    check(truth, decoded)
    info = replay.step_stats(blob)
    return decoded, dict(kind=rec.kind, bytes=len(blob), gradient_bytes=info["gradient_bytes"],
                         correction_bytes=info["correction_bytes"],
                         encode_ms=(written - start) / 1e6, decode_ms=(end - written) / 1e6)


def trial(args, inputs, labels, mode, repeat):
    seed = args.seed + repeat
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(64, 512), nn.GELU(), nn.Linear(512, 512),
                          nn.GELU(), nn.Linear(512, 10))
    opt = torch.optim.AdamW(model.parameters(), **HP, fused=not args.unfused, foreach=False)
    recorders = {level: replay.TorchStepRecorder(opt, model.named_parameters(), level=level, threads=1)
                 for level in args.levels}
    source = recorders[args.levels[0]]
    parents = {level: source.state() for level in recorders}
    generator = torch.Generator().manual_seed(seed + 1000)
    fraction = {"top1": 0.01, "top10": 0.1}.get(mode)
    digest = hashlib.sha256()
    steps = []
    for i in range(1 - WARMUP, args.steps + 1):
        batch = torch.randint(len(labels), (BATCH,), generator=generator)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cpu", enabled=mode == "autocast", dtype=torch.bfloat16):
            loss = nn.functional.cross_entropy(model(inputs[batch]), labels[batch])
        loss.backward()
        if fraction is not None:
            # Sparsity is part of training. Every codec sees the same applied gradient.
            for p in model.parameters():
                g = p.grad.flatten()
                indices = g.abs().topk(max(1, int(fraction * g.numel())), sorted=False).indices
                p.grad = torch.zeros_like(g).scatter_add_(0, indices, g[indices]).view_as(p)
        snapshot = source._capture()
        opt.step()
        truth = source.state()
        measurements = {}
        order = args.levels if (i + repeat) % 2 else reversed(args.levels)
        for level in order:
            # Decode each stream from its own last result, including the warmup.
            parents[level], measurements[level] = measure(recorders[level], snapshot, truth, parents[level])
        if i > 0:
            for tensors in truth.values():
                for key in PARTS:
                    digest.update(tensors[key])
            steps.append(dict(step=i + WARMUP, loss=loss.item(), levels=measurements))
    return dict(mode=mode, seed=seed, parameters=sum(p.numel() for p in model.parameters()),
                trajectory_sha256=digest.hexdigest(), steps=steps)


def summarize(runs, levels):
    summary = {}
    for mode in sorted({run["mode"] for run in runs}):
        trials = [run for run in runs if run["mode"] == mode]
        n = sum(len(t["steps"]) * t["parameters"] for t in trials)
        summary[mode] = {}
        for level in levels:
            rows = [step["levels"][level] for run in trials for step in run["steps"]]
            summary[mode][level] = dict(
                exact_steps=len(rows),
                bytes_per_parameter=sum(r["bytes"] for r in rows) / n,
                gradient_bytes_per_parameter=sum(r["gradient_bytes"] for r in rows) / n,
                correction_bytes_per_parameter=sum(r["correction_bytes"] for r in rows) / n,
                median_encode_ms=median(r["encode_ms"] for r in rows),
                median_decode_ms=median(r["decode_ms"] for r in rows))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=24, help="measured steps per seed after three warmup steps")
    parser.add_argument("--repeats", type=int, default=4, help="number of consecutive seeds")
    parser.add_argument("--seed", type=int, default=837)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--levels", nargs="+", choices=LEVELS, default=LEVELS)
    parser.add_argument("--unfused", action="store_true")
    parser.add_argument("--json", type=Path, help="new file for summary and per-step measurements")
    args = parser.parse_args()
    if min(args.steps, args.repeats) < 1:
        parser.error("steps and repeats must be positive")
    if len(set(args.modes)) != len(args.modes) or len(set(args.levels)) != len(args.levels):
        parser.error("modes and levels cannot contain duplicates")
    if args.json and args.json.exists():
        parser.error("choose a new JSON path")

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    x, y = load_digits(return_X_y=True)
    inputs = torch.tensor(x, dtype=torch.float32) / 16
    labels = torch.tensor(y, dtype=torch.long)
    runs = []
    for repeat in range(args.repeats):
        start = repeat % len(args.modes)
        for mode in args.modes[start:] + args.modes[:start]:
            runs.append(trial(args, inputs, labels, mode, repeat))
    result = dict(
        environment=dict(python=platform.python_version(), machine=platform.machine(),
                         packages={k: version(k) for k in ("mlcodec-replay", "torch", "numpy", "scikit-learn")}),
        settings=dict(levels=args.levels, modes=args.modes, repeats=args.repeats, first_seed=args.seed,
                      batch=BATCH, warmup=WARMUP, steps=args.steps, threads=1,
                      optimizer=dict(name="AdamW", fused=not args.unfused, foreach=False, **HP)),
        summary=summarize(runs, args.levels))
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.json:
        with args.json.open("x", encoding="utf-8") as stream:
            json.dump(dict(result, runs=runs), stream, indent=2, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    main()
