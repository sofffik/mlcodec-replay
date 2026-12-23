"""Time to return to a recorded step: the GPU applies the steps, the CPU applies them, or the model trains them again.

    python going_back.py --work DIR [--tiny] [--steps 24]         needs a CUDA device; downloads Pythia-160m and WikiText-2

All three start from the same full state and must end in the same bits. Times are for the whole call, for two lengths, so that
their difference is the cost of one more step. Every result is one line "RES {json}".
"""
import argparse
import json
from pathlib import Path
import shutil
import statistics
import sys
import time
import warnings

import numpy as np

now = time.perf_counter


def res(**k):
    print("RES " + json.dumps(k), flush=True)


def main(a):
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, a.package)
    import mlcodec_replay as R
    from mlcodec_replay._gpu import _reader
    warnings.simplefilter("error", RuntimeWarning)       # a silent change to the CPU would spoil the times
    torch.manual_seed(0)
    if a.tiny:
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.e, self.o = torch.nn.Embedding(4000, 512), torch.nn.Linear(512, 4000, bias=False)
                self.h = torch.nn.ModuleList(torch.nn.Linear(512, 512) for _ in range(12))

            def forward(self, x):
                h = self.e(x)
                for f in self.h:
                    h = h + F.gelu(f(F.layer_norm(h, h.shape[-1:])))
                return self.o(h)
        model, data = Model().cuda(), torch.randint(0, 900, (50000,))
        forward = lambda x: model(x)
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

    def train(step, update):
        opt.zero_grad(set_to_none=True)
        at = np.random.default_rng([step, 0]).integers(0, len(data) - a.seq - 1, a.batch)
        x = torch.stack([data[i:i + a.seq + 1] for i in at.tolist()]).cuda()
        with torch.autocast("cuda", torch.bfloat16):
            logits = forward(x[:, :-1])
        F.cross_entropy(logits.float().flatten(0, 1), x[:, 1:].flatten()).backward()
        update()

    def live():
        return {n: [t.detach().cpu().numpy().tobytes() for t in (p, opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"],
                                                                 opt.state[p]["step"])] for n, p in names}
    for step in range(2):
        train(step, opt.step)
    path = Path(a.work) / "history"
    shutil.rmtree(path, ignore_errors=True)
    run = R.Replay.create(path, opt, names, level="adaptive", checkpoint_interval=0, start_step=2)
    short, full = 2 + max(3, a.steps // 4), 2 + a.steps
    want = {}
    with run.gpu_writer() as writer:
        for step in range(2, full):
            train(step, writer.record)
            if step + 1 in (short, full):
                want[step + 1] = live()
    count = sum(p.numel() for _, p in names)
    sizes = [f.stat().st_size for f in run._store.objects.glob("*.mlrs")]
    res(stage="recorded", steps=a.steps, params=count, mb_per_step=sum(sizes) / len(sizes) / 1e6, torch=torch.__version__,
        gpu=torch.cuda.get_device_name(0))
    torch.cuda.empty_cache()

    # The kernel alone
    kernel, launch = [], _reader.Slice.apply

    def timed(self, job):
        torch.cuda.synchronize()
        launch(self, job)
        t = now()
        torch.cuda.synchronize()
        kernel.append(now() - t)
    for device, repeats in (("cuda", 3), ("cpu", 1)):
        spent = {}
        for target in (short, full):
            took = []
            for _ in range(repeats):
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
                t = now()
                run.restore(target, device=device)
                torch.cuda.synchronize()
                took.append(now() - t)
                extra = torch.cuda.max_memory_allocated() - before
            spent[target] = statistics.median(took)
            res(stage="restore", device=device, steps=target - 2, seconds=spent[target], all=took, extra_gb=extra / 1e9,
                exact=live() == want[target])
        res(stage="one more step", device=device, seconds=(spent[full] - spent[short]) / (full - short))
    room, total = _reader.free_chunks, sum(-(-p.numel() // _reader.CHUNK) for _, p in names)
    for slices in (1, 2, 4, 8):                      # as if the card had room for a part of the state only
        _reader.free_chunks, spent = lambda device: -(-total // slices), {}
        for target in (short, full):
            took = []
            for _ in range(3):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
                t = now()
                run.restore(target, device="cuda")
                torch.cuda.synchronize()
                took.append(now() - t)
                extra = torch.cuda.max_memory_allocated() - before
            spent[target] = statistics.median(took)
        res(stage="slices", slices=slices, seconds=spent[full], one_more_step=(spent[full] - spent[short]) / (full - short),
            extra_gb=extra / 1e9, exact=live() == want[full])
    _reader.free_chunks = room
    torch.cuda.empty_cache()                         # another tensor takes the card, but for the given number of GB
    for left in (0.75, 0.05) if not a.tiny else ():
        other = torch.empty(torch.cuda.mem_get_info()[0] - int(left * 1e9), dtype=torch.uint8, device="cuda")
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            t = now()
            run.restore(full, device="cuda")
            torch.cuda.synchronize()
        res(stage="full card", gb_left=left, seconds=now() - t, exact=live() == want[full], warnings=[str(w.message)[:200] for w in seen])
        del other
        torch.cuda.empty_cache()
    _reader.Slice.apply = timed
    run.restore(full, device="cuda")
    _reader.Slice.apply = launch
    res(stage="upload and kernel", ms=1000 * statistics.median(kernel), steps=len(kernel))
    t = now()
    report = run.verify()
    res(stage="verify", device="cuda", steps=len(report) - 1, seconds=now() - t, valid=all(x["valid"] for x in report))
    run.restore(2)
    torch.cuda.synchronize()
    t = now()
    for step in range(2, full):
        train(step, opt.step)
    torch.cuda.synchronize()
    res(stage="train again", steps=a.steps, seconds_per_step=(now() - t) / a.steps, exact=live() == want[full])
    shutil.rmtree(path)

    # The same steps without their gradients: train_step computes them again, every state is compared
    run = R.Replay.create(path, opt, names, level="adaptive", checkpoint_interval=0, start_step=full)
    with run.gpu_writer(gradient=False) as writer:
        for step in range(full, full + a.steps):
            train(step, writer.record)
    want = live()
    sizes = [f.stat().st_size for f in run._store.objects.glob("*.mlrs")][1:]
    t = now()
    run.recompute(full, train_step=train)
    start = now() - t
    t = now()
    run.recompute(train_step=lambda number: train(number - 1, lambda: None))
    torch.cuda.synchronize()
    res(stage="recompute", steps=a.steps, seconds=now() - t, of_it_the_start=start, bytes_per_step=float(np.median(sizes)), exact=live() == want)
    shutil.rmtree(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--work", required=True)
    p.add_argument("--package", default=str(Path(__file__).resolve().parents[1]))
    p.add_argument("--model", default="EleutherAI/pythia-160m")
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seq", type=int, default=512)
    p.add_argument("--tiny", action="store_true")
    main(p.parse_args())
