"""Benchmark Replay storage policies with the same deterministic CPU workload.

Run from the repository root. --baseline additionally imports an installed
mlcodec_replay distribution to compare against the checkout. Durations include
writes and final commit. Every saved step is checked outside the timer.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
import argparse
from contextlib import nullcontext
from importlib.metadata import distribution
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import mlcodec_replay as replay


def installed_package():
    """The installed distribution, loaded under another name: the checkout's package has the same name."""
    path = Path(distribution("mlcodec-replay").locate_file("mlcodec_replay/__init__.py")).resolve()
    if path.parent == Path(replay.__file__).resolve().parent or not path.is_file():
        raise SystemExit("--baseline needs a regular (not editable) install of mlcodec-replay")
    spec = spec_from_file_location("replay_baseline", path)
    module = sys.modules[spec.name] = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def measure(api, mode, width, steps, group):
    with TemporaryDirectory() as tmp:
        torch.manual_seed(73)
        model = torch.nn.Sequential(torch.nn.Linear(width, width), torch.nn.Dropout(0.1),
                                    torch.nn.Linear(width, width))
        opt = torch.optim.AdamW(model.parameters(), lr=0.002)
        options = {"adaptive": True} if mode in ("adaptive", "grouped") else {}
        run = api.Replay.create(tmp, opt, model.named_parameters(), checkpoint_interval=0,
                                training=api.TrainingState(model), threads=1, **options)
        batch = torch.randn(16, width)
        start = perf_counter()
        for n in range(0, steps, group):
            ctx = run.grouped_writer() if mode == "grouped" else nullcontext(run)
            with ctx as writer:
                for _ in range(min(group, steps - n)):
                    opt.zero_grad(set_to_none=True)
                    loss = model(batch).square().mean()
                    loss.backward()
                    writer.record(metrics={"loss": loss.item()})
        elapsed = perf_counter() - start
        assert run.head == steps and all(row["valid"] for row in run.verify())
        size = sum(p.stat().st_size for p in Path(tmp).rglob("*") if p.is_file())
        with run._store.transaction() as db:
            digests = [row[0] for row in db.execute("SELECT digest FROM nodes ORDER BY id")]
        return elapsed, size, digests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--group", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    if min(args.width, args.steps, args.group, args.repeats) < 1:
        parser.error("all counts must be positive")
    torch.set_num_threads(1)
    modes = {"default": replay, "adaptive": replay, "grouped": replay}
    if args.baseline:
        modes["installed"] = installed_package()
    times = {mode: [] for mode in modes}
    sizes = {}
    reference = None
    for mode, api in modes.items():
        measure(api, mode, args.width, 2, args.group)
    for i in range(args.repeats):
        order = list(modes)
        for mode in order if i % 2 == 0 else reversed(order):
            t, size, digests = measure(modes[mode], mode, args.width, args.steps, args.group)
            if reference is None:
                reference = digests
            assert digests == reference, "optimizer trajectory changed"
            times[mode].append(round(t * 1000, 3))
            sizes[mode] = size
    print(json.dumps(dict(torch=str(torch.__version__), args=vars(args), bytes=sizes,
                          elapsed_ms=times, median_ms={k: median(v) for k, v in times.items()}), indent=2))


if __name__ == "__main__":
    main()
