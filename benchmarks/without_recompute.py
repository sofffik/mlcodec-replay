"""What a recorded history gives and "snapshot plus recomputation" does not. Each claim is a check that can fail.

    python without_recompute.py --work DIR [--tiny]         needs a CUDA device; downloads Pythia-160m and WikiText-2

1. A few steps are recorded from the GPU. The same steps are recomputed from the first state: as they were, and with one
   changed condition each (the batch split in two, another attention kernel, the CPU instead of the GPU, one token of the
   data changed). Reported: is the result bit-exact.
2. A new process that sees no GPU, has no model code and no data restores the last step from the history alone, and reads
   the exact gradient of one tensor. Reported: is it bit-exact, how long it takes.
Every result is one line "RES {json}".
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

now = time.perf_counter


def res(**k):
    print("RES " + json.dumps(k), flush=True)


def digest(state):
    h = hashlib.sha256()
    for name in sorted(state):
        for part in ("w", "m", "v"):
            h.update(np.ascontiguousarray(state[name][part]).tobytes())
    return h.hexdigest()


READER = """
import hashlib, json, os, sys, time
sys.path.insert(0, sys.argv[1])
import numpy as np
import mlcodec_replay as R
from mlcodec_replay import _step
t = time.perf_counter()
run = R.Replay.open(sys.argv[2])
state = run.restore()
took = time.perf_counter() - t
h = hashlib.sha256()
for name in sorted(state):
    for part in ("w", "m", "v"):
        h.update(np.ascontiguousarray(state[name][part]).tobytes())
file = sorted(run._store.objects.glob("*.mlrs"))[-1]
grad = {}
def look(kind, sc, t, prev, g):
    if t["name"] == sys.argv[3]:
        grad["sha"] = hashlib.sha256(np.ascontiguousarray(g).tobytes()).hexdigest()
_step._decode_step(file, run.restore(run.head - 1), None, look)
print(json.dumps(dict(seconds=took, step=run.head, state=h.hexdigest(), gradient=grad["sha"], torch="torch" in sys.modules,
                      transformers="transformers" in sys.modules, gpu=os.environ.get("CUDA_VISIBLE_DEVICES"))))
"""


def main(a):
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, a.package)
    import mlcodec_replay as R
    torch.manual_seed(0)
    if a.tiny:
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.e, self.q = torch.nn.Embedding(4000, 128), torch.nn.Linear(128, 384)
                self.o = torch.nn.Linear(128, 4000, bias=False)

            def forward(self, x):
                h = self.e(x)
                q, k, v = self.q(h).view(*x.shape, 3, 4, 32).permute(2, 0, 3, 1, 4)
                return self.o(h + F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).flatten(2))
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

    def backward(step, device="cuda", split=1, changed=False):
        opt.zero_grad(set_to_none=True)
        at = np.random.default_rng([step, 0]).integers(0, len(data) - a.seq - 1, a.batch)
        x = torch.stack([data[i:i + a.seq + 1] for i in at.tolist()])
        if changed:
            x[0, 0] = (x[0, 0] + 1) % 900
        for part in x.to(device).chunk(split):
            with torch.autocast(device, torch.bfloat16):
                logits = forward(part[:, :-1])
            (F.cross_entropy(logits.float().flatten(0, 1), part[:, 1:].flatten()) / split).backward()

    def state():
        return {n: {"w": p.detach().cpu().numpy(), "m": opt.state[p]["exp_avg"].cpu().numpy(),
                    "v": opt.state[p]["exp_avg_sq"].cpu().numpy()} for n, p in names}

    for step in range(3):
        backward(step)
        opt.step()
    path = Path(a.work) / "history"
    shutil.rmtree(path, ignore_errors=True)
    run = R.Replay.create(path, opt, names, level="adaptive", checkpoint_interval=0, start_step=3)
    start = {n: [t.clone() for t in (p.detach(), opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"], opt.state[p]["step"])]
             for n, p in names}
    big = max(names, key=lambda x: x[1].numel())[0]
    with run.gpu_writer() as writer:
        for step in range(3, 3 + a.steps):
            backward(step)
            gradient = hashlib.sha256(dict(names)[big].grad.cpu().numpy().tobytes()).hexdigest()
            writer.record()
    want = digest(state())
    res(stage="recorded", steps=a.steps, params=sum(p.numel() for _, p in names), torch=torch.__version__,
        gpu=torch.cuda.get_device_name(0))

    def rewind():
        with torch.no_grad():
            for n, p in names:
                for t, old in zip((p, opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"], opt.state[p]["step"]), start[n]):
                    t.copy_(old)
    kernels = torch.nn.attention.sdpa_kernel
    for name, options, context in (("the same", {}, None), ("batch split in two", {"split": 2}, None),
                                   ("another attention kernel", {}, torch.nn.attention.SDPBackend.MATH),
                                   ("one token changed", {"changed": True}, None)):
        rewind()
        t = now()
        with kernels(context) if context is not None else torch.enable_grad():
            for step in range(3, 3 + a.steps):
                backward(step, **options)
                opt.step()
        torch.cuda.synchronize()
        res(stage="recompute", condition=name, exact=digest(state()) == want, seconds=now() - t)
    # One step on the CPU: the gradient alone shows whether the step could be exact.
    rewind()
    backward(3)
    gpu = {n: p.grad.cpu().numpy().tobytes() for n, p in names}
    model.cpu()
    backward(3, "cpu")
    same = sum(p.grad.numpy().tobytes() == gpu[n] for n, p in names)
    res(stage="recompute", condition="on the CPU, gradients of one step", exact=same == len(names), equal_tensors=same, of=len(names))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", HF_HOME=str(Path(a.work) / "empty"))
    out = subprocess.run([sys.executable, "-c", READER, a.package, str(path), big], capture_output=True, text=True, env=env)
    if out.returncode:
        raise RuntimeError(out.stderr[-2000:])
    d = json.loads(out.stdout)
    res(stage="restore without model, data and GPU", exact=d.pop("state") == want, gradient_exact=d.pop("gradient") == gradient, **d)
    shutil.rmtree(path, ignore_errors=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", required=True)
    p.add_argument("--package", default=str(Path(__file__).resolve().parents[1]))
    p.add_argument("--model", default="EleutherAI/pythia-160m")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seq", type=int, default=512)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--tiny", action="store_true")
    main(p.parse_args())
