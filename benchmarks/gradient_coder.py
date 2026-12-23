"""Size and speed of the gradient coder on full gradients of a real model (CPU is enough).

    python gradient_coder.py capture --out DIR [--tiny]      Pythia-160m on WikiText-2: one step per kind of gradient
    python gradient_coder.py code --data DIR --package PATH  encode and decode with the mlcodec_replay found in PATH
    python gradient_coder.py tensors --data DIR              every tensor against zstd, and where the time of the coder goes
    python gradient_coder.py others --data DIR               zstd and pcodec on the same gradients

Kinds: bf16 (autocast), clip (the same gradient after clip_grad_norm_), accum4 (four batches added), fp32.
Every result is one line "RES {json}".
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

now = time.perf_counter


def res(**k):
    print("RES " + json.dumps(k), flush=True)


def capture(a):
    import torch
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() and not a.tiny else "cpu"
    if a.tiny:
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.e, self.h = torch.nn.Embedding(4000, 64), torch.nn.Linear(64, 256)
                self.k, self.o = torch.nn.Linear(256, 64), torch.nn.Linear(64, 4000, bias=False)

            def forward(self, x):
                return self.o(self.k(torch.tanh(self.h(self.e(x)))))
        model, data = Model(), torch.randint(0, 900, (50000,))
        forward = model
    else:
        from datasets import load_dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer
        text = "\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"])
        data = torch.tensor(AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")(text)["input_ids"])
        model = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-160m", dtype=torch.float32).to(device)
        forward = lambda x: model(input_ids=x, use_cache=False).logits
    model.train()
    names = list(model.named_parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01, foreach=device == "cpu", fused=device != "cpu")

    def backward(step, micros=1, autocast=True):
        opt.zero_grad(set_to_none=True)
        for micro in range(micros):
            at = np.random.default_rng([step, micro]).integers(0, len(data) - 513, a.batch)
            x = torch.stack([data[i:i + 513] for i in at.tolist()]).to(device)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=autocast):
                logits = forward(x[:, :-1])
            (torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), x[:, 1:].flatten()) / micros).backward()

    def state():
        return {n: {"w": p.detach().cpu().numpy().copy(), "m": opt.state[p]["exp_avg"].cpu().numpy().copy(),
                    "v": opt.state[p]["exp_avg_sq"].cpu().numpy().copy()} for n, p in names}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t = now()
    for step in range(1, a.warm + 1):
        backward(step)
        opt.step()
    start = state()
    np.savez(out / "prev.npz", **{n + "|" + k: v for n, d in start.items() for k, v in d.items()})
    res(stage="capture", params=sum(p.numel() for _, p in names), warm=a.warm, batch=a.batch, torch=torch.__version__, device=device)
    for kind in ("bf16", "accum4", "fp32"):
        backward(a.warm + 1, 4 if kind == "accum4" else 1, kind != "fp32")
        np.savez(out / (kind + ".npz"), **{n: p.grad.cpu().numpy() for n, p in names})
        if kind == "bf16":
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.25)
            np.savez(out / "clip.npz", **{n: p.grad.cpu().numpy() for n, p in names})
            res(stage="clip", norm=float(norm))
    res(stage="captured", seconds=now() - t, step=a.warm)


def code(a):
    sys.path.insert(0, a.package)
    from mlcodec_replay import _step as S
    from mlcodec_replay._native import replay, scalars
    import mlcodec_replay
    data = Path(a.data)
    prev = {}
    with np.load(data / "prev.npz") as z:
        for key in z.files:
            name, part = key.split("|")
            prev.setdefault(name, {})[part] = z[key]
    kind = "adamw_fused32"
    sc = scalars(kind, {"lr": 1e-4, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.01}, a.warm + 1)
    for d in prev.values():
        d["step"] = np.array([a.warm], np.float32)
    n = sum(d["w"].size for d in prev.values())
    for variant in a.kinds.split(","):
        with np.load(data / (variant + ".npz")) as z:
            grads = {name: z[name] for name in z.files}
        new = {}
        for name, p in prev.items():
            q = replay(kind, sc, p, grads[name])
            new[name] = {k: v.reshape(p["w"].shape) for k, v in q.items()}
            new[name]["step"] = p["step"] + 1
        groups = [{"scalars": sc, "names": list(prev)}]
        enc, dec = [], []
        for _ in range(3):
            t = now()
            blob = S.encode_step(kind, groups, prev, grads, new, level="adaptive")
            enc.append(now() - t)
            t = now()
            got = S.load_step(blob, prev)
            dec.append(now() - t)
        exact = all(got[name][k].tobytes() == new[name][k].tobytes() for name in new for k in "wmv")
        info = S.step_info(blob)
        ranks, sizes = {}, {"input table": [0, 0], "output table": [0, 0], "rest": [0, 0]}
        for t in info["tensors"]:
            where = "input table" if "embed_in" in t["name"] else "output table" if "embed_out" in t["name"] else "rest"
            sizes[where][0] += t["parts"]["g"][1]
            sizes[where][1] += t["n"]
            c = t["codecs"]["g"]
            if c == "stream":
                c += str(blob[S._parse(blob)[2] + t["parts"]["g"][0] + 1])
            ranks[c] = ranks.get(c, 0) + 1
        res(stage="code", package=a.package, version=getattr(mlcodec_replay, "__version__", None), variant=variant,
            bpp=len(blob) / n, enc_s=enc, dec_s=dec, exact=exact, codecs=ranks, threads=os.cpu_count(),
            grad_types=sorted({t["grad_dtype"] for t in info["tensors"]}),
            parts={k: x[0] / x[1] for k, x in sizes.items() if x[1]})


def tensors(a):
    import zstandard
    sys.path.insert(0, a.package)
    from mlcodec_replay import _adaptive as A, _stream as M
    c = zstandard.ZstdCompressor(level=1, threads=-1)
    spent = {}

    def timed(module, name):
        f = getattr(module, name)

        def g(*x, **k):
            t = now()
            out = f(*x, **k)
            spent[name] = spent.get(name, 0) + now() - t
            return out
        setattr(module, name, g)
    for name in ("unscale", "choose", "checksum", "_payload", "vectors"):       # _payload and vectors also run inside choose
        timed(M, name)
    for variant in a.kinds.split(","):
        spent.clear()
        groups, lost, total, factor = {}, [], 0, None
        with np.load(Path(a.data) / (variant + ".npz")) as z:
            for name in sorted(z.files, key=lambda k: -z[k].size):
                g = z[name]
                rows, x = len(g) if g.ndim > 1 else 0, np.ascontiguousarray(g).reshape(-1)
                planes = x.view(np.uint8).reshape(-1, 4)
                rival = sum(len(c.compress(np.ascontiguousarray(planes[:, i]))) for i in range(4))
                t = now()
                words = x.view(np.uint32)
                if not (np.bitwise_or.reduce(words) & 0xFFFF):
                    x = M.as_bf16((words >> 16).astype(np.uint16))
                elif x.size >= 4096:
                    found = M.unscale(x, factor, None)
                    if found:
                        x, factor = M.as_bf16(found[0]), found[1]
                codec, blob = A.gradient(x, None, rows)
                total += now() - t
                part = name.split(".")
                where = ".".join(k for k in part if not k.isdigit())
                entry = groups.setdefault(where, [0, 0, 0, {}])
                entry[0] += len(blob)
                entry[1] += rival
                entry[2] += x.size
                kind = codec + (str(blob[1]) if codec == "stream" else "")
                entry[3][kind] = entry[3].get(kind, 0) + 1
                if len(blob) > rival:
                    lost.append([name, x.size, len(blob), rival])
        res(stage="tensors", variant=variant, seconds=total, inside={k: round(v, 3) for k, v in spent.items()},
            smaller_percent=100 * (1 - sum(e[0] for e in groups.values()) / sum(e[1] for e in groups.values())),
            groups={k: [round(e[0] / e[2], 4), round(e[1] / e[2], 4), e[2], e[3]] for k, e in groups.items()},
            larger_than_zstd=len(lost), lost=sorted(lost, key=lambda r: r[3] - r[2])[:12])


def others(a):
    import zstandard
    for variant in a.kinds.split(","):
        with np.load(Path(a.data) / (variant + ".npz")) as z:
            g = np.concatenate([z[name].reshape(-1) for name in z.files])
        planes = g.view(np.uint8).reshape(-1, 4)
        for level in map(int, a.levels.split(",")):
            c = zstandard.ZstdCompressor(level=level, threads=-1)
            t = now()
            size = sum(len(c.compress(np.ascontiguousarray(planes[:, i]))) for i in (3, 2, 1, 0))
            res(stage="others", variant=variant, name="planes+zstd%d" % level, bpp=size / g.size, enc_s=now() - t)
        try:
            from pcodec import ChunkConfig, ModeSpec, standalone
        except ImportError:
            continue
        for name, mode in (("pcodec auto", ModeSpec.auto()), ("pcodec classic", ModeSpec.classic())):
            t = now()
            blob = standalone.simple_compress(g, ChunkConfig(mode_spec=mode))
            t = now() - t
            exact = standalone.simple_decompress(blob).tobytes() == g.tobytes()
            res(stage="others", variant=variant, name=name, bpp=len(blob) / g.size, enc_s=t, exact=exact)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("capture", "code", "tensors", "others"))
    p.add_argument("--out")
    p.add_argument("--data")
    p.add_argument("--package", default=str(Path(__file__).resolve().parents[1]))
    p.add_argument("--kinds", default="bf16,clip,accum4,fp32")
    p.add_argument("--levels", default="1,3", help="of zstd, for the stage others")
    p.add_argument("--warm", type=int, default=20)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--tiny", action="store_true")
    args = p.parse_args()
    {"capture": capture, "code": code, "tensors": tensors, "others": others}[args.stage](args)
