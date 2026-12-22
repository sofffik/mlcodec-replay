"""Check an installed Replay against uninterrupted causal transformer training.

The generated token sequences require no network or dataset. The history is
temporary. Use --json FILE to retain the measurements. For a larger stress
test increase --steps and provide enough free space in TMPDIR.

Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
import argparse
from contextlib import nullcontext
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numpy as np
import torch
from torch import nn

from mlcodec_replay import Replay, TrainingState

SEED = 719
VOCAB, WIDTH, LENGTH, BATCH = 1024, 512, 32, 4


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(VOCAB, WIDTH)
        self.position = nn.Parameter(torch.randn(LENGTH, WIDTH) * 0.02)
        self.register_buffer("mask", torch.ones(LENGTH, LENGTH, dtype=torch.bool).triu(1))
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(WIDTH, 8, 4 * WIDTH, dropout=0.1, activation="gelu",
                                       batch_first=True, norm_first=True)
            for _ in range(3)
        ])
        self.head = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, VOCAB))

    def forward(self, tokens):
        x = self.token(tokens) + self.position
        for layer in self.layers:
            x = layer(x, src_mask=self.mask, is_causal=True)
        return self.head(x)


class Training:
    def __init__(self, device, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.device = device
        self.data = torch.Generator().manual_seed(seed + 1)
        self.model = Model().to(device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=0.0003, foreach=False)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.opt, step_size=2, gamma=0.9)
        self.context = TrainingState(self.model, scheduler=self.scheduler, generators={"data": self.data})

    def update(self, run=None):
        starts = torch.randint(VOCAB, (BATCH, 1), generator=self.data)
        tokens = ((starts + torch.arange(LENGTH + 1)) % VOCAB).to(self.device)
        self.opt.zero_grad(set_to_none=True)
        logits = self.model(tokens[:, :-1])
        loss = nn.functional.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())
        loss.backward()
        value = loss.item()
        if run is None:
            self.opt.step()
            self.scheduler.step()
        else:
            run.record(metrics={"loss": value}, after_step=self.scheduler.step)
        if self.device == "cuda":
            torch.cuda.synchronize()
        return value

    def compare(self, saved, step):
        for name, p in self.model.named_parameters():
            adam = self.opt.state[p]
            parts = {"w": p, "m": adam["exp_avg"], "v": adam["exp_avg_sq"], "step": adam["step"]}
            for key, ref in parts.items():
                a = ref.detach().cpu().numpy().reshape(-1)
                b = saved[name][key]
                if (a.shape != b.shape or a.dtype != b.dtype
                        or not np.array_equal(a.view(np.uint8), b.view(np.uint8))):
                    raise AssertionError(f"step {step}: {name}/{key} differs")


def exercise(args, path):
    split = args.steps // 2
    job = Training(args.device, SEED)
    count = sum(p.numel() for p in job.model.parameters())
    start = perf_counter()
    run = Replay.create(path, job.opt, job.model.named_parameters(), training=job.context,
                        adaptive=True, level=args.level, threads=args.threads)
    create_seconds = perf_counter() - start
    recorded, recorded_cpu, contexts = 0., 0., {}
    for first, last in ((1, split), (split + 1, args.steps)):
        if first > 1:
            job = Training(args.device, SEED + 17)
            start = perf_counter()
            run = Replay.resume(path, job.opt, job.model.named_parameters(),
                                training=job.context, threads=args.threads)
            resume_seconds = perf_counter() - start
            if (run.name, run.step) != ("main", split) or job.context.capture() != contexts[split]:
                raise AssertionError("invalid restart")
        start, cpu = perf_counter(), process_time()
        manager = run.async_writer(max_pending=2) if args.background else nullcontext(run)
        with manager as writer:
            for _ in range(first, last + 1):
                job.update(writer)
        # Include the time to drain pending commits on both sides of the restart.
        recorded += perf_counter() - start
        recorded_cpu += process_time() - cpu
        if run.head != last:
            raise AssertionError("incomplete history")
        contexts[last] = job.context.capture()
        del writer, manager, run, job
    reader = Replay.open(path, threads=args.threads)
    start = perf_counter()
    checks = reader.verify()
    verify_seconds = perf_counter() - start
    if len(checks) != args.steps + 1 or not all(item["valid"] for item in checks):
        raise AssertionError("corrupt or nonfinite state")

    plain = Training(args.device, SEED)
    losses, plain_seconds = [], 0.
    for step in range(1, args.steps + 1):
        start = perf_counter()
        loss = plain.update()
        plain_seconds += perf_counter() - start
        losses.append(loss)
        plain.compare(reader.restore(step), step)
        if loss != reader.metrics(step)["loss"]:
            raise AssertionError(f"loss mismatch at step {step}")
        if step in contexts and plain.context.capture() != contexts[step]:
            raise AssertionError(f"context mismatch at step {step}")
    return {
        "package": version("mlcodec-replay"), "torch": str(torch.__version__), "numpy": np.__version__,
        "device": args.device, "threads": args.threads, "optimizer": "AdamW", "precision": "FP32",
        "level": args.level, "writer": "async (max_pending=2)" if args.background else "sync",
        "parameters": count, "batch_size": BATCH, "tokens_per_sequence": LENGTH, "steps": args.steps,
        "resumed_step": split, "byte_identical_updates": args.steps, "equal_training_context_steps": list(contexts),
        "states_verified_including_initial": len(checks), "cross_entropy": losses, "storage": reader.storage(),
        "recorded_process_cpu_seconds": recorded_cpu,
        "elapsed_seconds": {"create": create_seconds, "plain_updates": plain_seconds,
                            "recorded_updates": recorded, "resume": resume_seconds, "verify": verify_seconds},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--level", choices=("adaptive", "balanced"), default="balanced")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--background", action="store_true", help="use two pending writes and drain before restart")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.steps < 2 or args.threads < 1:
        parser.error("need at least two steps and one thread")
    if args.json and args.json.exists():
        parser.error("choose a new JSON output file")
    if args.device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if not torch.cuda.is_available():
            parser.error("CUDA unavailable")
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(args.threads)
    with TemporaryDirectory(prefix="replay-transformer-") as root:
        result = exercise(args, Path(root) / "history")
    report = json.dumps(result, indent=2, allow_nan=False)
    print(report)
    if args.json:
        with args.json.open("x", encoding="utf-8") as stream:
            print(report, file=stream)


if __name__ == "__main__":
    main()
