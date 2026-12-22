"""Added time, memory and size of recording every optimizer step of a real model on a GPU.

    python recording.py --work DIR [--mode gpu|light|async|none] [--variant bf16|clip|accum4|fp32] [--batch 8] [--seq 512]

Pythia-160m (or --model) on WikiText-2, AdamW(fused=True). A block of recorded steps lies between two blocks of plain
steps in one process and is compared with their mean, so a drift of the machine's speed cancels. A block's time is wall time from a synchronized start to a
synchronized end, without the final wait for the writer, which is reported apart ("drain_s"). --mode light records steps
without their gradients. --mode none measures plain
blocks against plain blocks: the noise of the method. --profile adds the time of every launch, with the GPU synchronized.
At the end recorded steps are restored on the CPU and compared bit by bit. Every result is one line "RES {json}".
"""
import argparse
import contextlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

now = time.perf_counter


def res(**k):
    print("RES " + json.dumps(k), flush=True)


def main(a):
    import torch
    sys.path.insert(0, a.package)
    import mlcodec_replay as R
    torch.manual_seed(0)
    if a.tiny:
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.e, self.h = torch.nn.Embedding(30000, 512), torch.nn.Linear(512, 2048)
                self.k, self.o = torch.nn.Linear(2048, 512), torch.nn.Linear(512, 30000, bias=False)

            def forward(self, x):
                return self.o(self.k(torch.tanh(self.h(self.e(x)))))
        model, data = Model().cuda(), torch.randint(0, 900, (50000,))
        forward = model
    else:
        from datasets import load_dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer
        text = "\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"])
        data = torch.tensor(AutoTokenizer.from_pretrained(a.model)(text)["input_ids"])
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).cuda()
        forward = lambda x: model(input_ids=x, use_cache=False).logits
    model.train()
    names = list(model.named_parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01, fused=True)
    params = sum(p.numel() for _, p in names)
    count = 0

    def backward():
        nonlocal count
        count += 1
        opt.zero_grad(set_to_none=True)
        micros = 4 if a.variant == "accum4" else 1
        for micro in range(micros):
            at = np.random.default_rng([count, micro]).integers(0, len(data) - a.seq - 1, a.batch)
            x = torch.stack([data[i:i + a.seq + 1] for i in at.tolist()]).cuda(non_blocking=True)
            with contextlib.nullcontext() if a.variant == "fp32" else torch.autocast("cuda", torch.bfloat16):
                logits = forward(x[:, :-1])
            (torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), x[:, 1:].flatten()) / micros).backward()
        if a.variant == "clip":
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.25)

    def digest():
        s = opt.state
        return {n: [t.detach().cpu().numpy().copy() for t in (p, s[p]["exp_avg"], s[p]["exp_avg_sq"], s[p]["step"])]
                for n, p in names}

    def block(step, steps):
        torch.cuda.synchronize()
        t, host = now(), 0.0
        for _ in range(steps):
            backward()
            s = now()
            step()
            host += now() - s
        torch.cuda.synchronize()
        return (now() - t) / steps * 1e3, host / steps * 1e3

    for _ in range(a.warm):
        backward()
        opt.step()
    res(stage="setup", torch=torch.__version__, gpu=torch.cuda.get_device_name(0), params=params, variant=a.variant, mode=a.mode,
        batch=a.batch, seq=a.seq, steps=a.steps, blocks=a.blocks, work=a.work)
    rows, work = [], Path(a.work)
    for b in range(a.blocks):
        torch.cuda.reset_peak_memory_stats()
        plain, plain_host = block(opt.step, a.steps)
        vram = torch.cuda.max_memory_allocated()
        if a.mode == "none":
            other, other_host = block(opt.step, a.steps)
            after = block(opt.step, a.steps)[0]
            rows.append(((plain + after) / 2, other))
            res(stage="block", plain_ms=plain, plain_after_ms=after, other_ms=other)
            continue
        path = work / ("run%d" % b)
        shutil.rmtree(path, ignore_errors=True)
        run = R.Replay.create(path, opt, names, level="adaptive", checkpoint_interval=0)
        with (run.gpu_writer(gradient=a.mode == "gpu") if a.mode in ("gpu", "light") else run.async_writer()) as writer:
            for _ in range(3):                           # the first step takes the CPU path, the second plans the ranks
                backward()
                writer.record()
            writer.flush()
            if a.profile and a.mode == "gpu" and b == a.blocks - 1:
                launch, spent = writer._kernels, {}

                def timed(name, *args, **k):
                    torch.cuda.synchronize()
                    t = now()
                    launch(name, *args, **k)
                    torch.cuda.synchronize()
                    spent.setdefault(name, []).append((now() - t) * 1e3)
                parts = {}
                for method in ("_vectors", "_scan", "_prepare", "_update", "_tables"):
                    def wrap(f, method=method):
                        def g(*args, **k):
                            torch.cuda.synchronize()
                            t = now()
                            out = f(*args, **k)
                            torch.cuda.synchronize()
                            parts.setdefault(method, []).append((now() - t) * 1e3)
                            return out
                        return g
                    setattr(writer, method, wrap(getattr(writer, method)))
                step = opt.step

                def stepped(*args, **k):
                    torch.cuda.synchronize()
                    t = now()
                    step(*args, **k)
                    torch.cuda.synchronize()
                    parts.setdefault("optimizer", []).append((now() - t) * 1e3)
                writer._kernels, opt.step = timed, stepped
                block(writer.record, 6)
                writer.flush()
                writer._kernels, opt.step = launch, step
                for method in ("_vectors", "_scan", "_prepare", "_update", "_tables"):
                    delattr(writer, method)
                res(stage="profile", kernels_ms={k: float(np.median(v)) for k, v in spent.items()},
                    parts_ms={k: float(np.median(v)) for k, v in parts.items()}, ranks={names[i][0]: r for i, r in writer._rank.items()})
            torch.cuda.reset_peak_memory_stats()
            other, other_host = block(writer.record, a.steps)
            t = now()
            writer.flush()
            drain = now() - t
            want = {run.step: digest()} if b == a.blocks - 1 and a.mode != "light" else {}
            misses = getattr(writer, "_misses", None)
        extra = torch.cuda.max_memory_allocated() - vram
        after = block(opt.step, a.steps)[0]
        rows.append(((plain + after) / 2, other))
        sizes = [f.stat().st_size for f in sorted(run._store.objects.glob("*.mlrs"))][-a.steps:]
        res(stage="block", plain_ms=plain, plain_after_ms=after, recorded_ms=other, added_percent=100 * (2 * other / (plain + after) - 1), call_ms=other_host, optimizer_call_ms=plain_host,
            drain_s=drain, bytes_per_param=float(np.mean(sizes)) / params, misses=misses,
            extra_vram_mb=extra / 1e6)
        for step, state in want.items():
            t = now()
            got = R.Replay.open(path).restore(step)
            took = now() - t
            bad = sum(got[n][k].tobytes() != x.tobytes() for n, d in state.items() for k, x in zip(("w", "m", "v", "step"), d))
            res(stage="restore", step=step, exact=bad == 0, seconds=took)
        run = None
        shutil.rmtree(path, ignore_errors=True)
    ratio = [100 * (y / x - 1) for x, y in rows]
    res(stage="summary", mode=a.mode, variant=a.variant, plain_ms=float(np.median([x for x, _ in rows])),
        other_ms=float(np.median([y for _, y in rows])), added_percent=ratio, median_percent=float(np.median(ratio)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", required=True)
    p.add_argument("--package", default=str(Path(__file__).resolve().parents[1]))
    p.add_argument("--mode", choices=("gpu", "light", "async", "none"), default="gpu")
    p.add_argument("--variant", choices=("bf16", "clip", "accum4", "fp32"), default="bf16")
    p.add_argument("--model", default="EleutherAI/pythia-160m")
    for name, value in (("batch", 8), ("seq", 512), ("warm", 10), ("steps", 10), ("blocks", 3)):
        p.add_argument("--" + name, type=int, default=value)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--tiny", action="store_true")
    main(p.parse_args())
