"""GPU comparison of Replay with other ways to keep every optimizer step. One stage per process.

    python replay_gpu.py size --variant bf16|clip|accum4|fp32
    python replay_gpu.py time --mode plain|sync-v1|sync-v2|async-v2|save|save-async|dcp-async|gradonly
    python replay_gpu.py recompute         (then the same with --check in a new process)
    python replay_gpu.py crash             (then crash --check in a new process)

Every result is one line "RES {json}". --tiny uses a small byte-level model on the repository's own documents, so the
whole path can be tested without downloading anything.
"""
import argparse, glob, hashlib, json, os, shutil, signal, sys, threading, time
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import mlcodec
from mlcodec import replay as R
from mlcodec.replay._torch import TorchStepRecorder

now = time.perf_counter
DEV = "cuda"

def res(**k):
    print("RES " + json.dumps(k), flush=True)

def has(module):
    import importlib.util
    try: return importlib.util.find_spec(module) is not None
    except ImportError: return False

def sync():
    torch.cuda.synchronize()

class Tiny(torch.nn.Module):
    def __init__(self, d=192, layers=3, vocab=256):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, d); self.pos = torch.nn.Embedding(512, d)
        layer = torch.nn.TransformerEncoderLayer(d, 6, 4 * d, 0.0, "gelu", batch_first=True, norm_first=True)
        self.enc = torch.nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = torch.nn.Linear(d, vocab, bias=False)
    def forward(self, x):
        n = x.shape[1]
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=x.device), 1)
        return self.out(self.enc(self.emb(x) + self.pos.weight[:n], mask=mask))

class Job:
    def __init__(self, a, lr=1e-4):
        self.a = a
        torch.manual_seed(0)
        if a.tiny:
            self.model = Tiny().to(DEV)
            text = b"".join(Path(p).read_bytes() for p in sorted(glob.glob(str(ROOT / "*.md"))))
            self.data = torch.frombuffer(bytearray(text), dtype=torch.uint8).long()
            self.fwd = self.model
        else:
            from transformers import AutoModelForCausalLM
            self.model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).to(DEV)
            self.model.train()
            self.data = torch.load(a.tokens)
            self.fwd = lambda x: self.model(input_ids=x, use_cache=False).logits
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01, fused=True)
        self.n = sum(p.numel() for p in self.model.parameters())
        self.names = list(self.model.named_parameters())
        self.coef = 1.0

    def batch(self, step, micro=0):
        b, s = self.a.batch, self.a.seq
        g = np.random.default_rng([step, micro])
        at = g.integers(0, len(self.data) - s - 1, b)
        x = torch.stack([self.data[i:i + s + 1] for i in at.tolist()]).to(DEV)
        return x[:, :-1], x[:, 1:]

    def backward(self, step, variant="bf16"):
        self.opt.zero_grad(set_to_none=True)
        k = 4 if variant == "accum4" else 1
        total = 0.0
        for micro in range(k):
            x, y = self.batch(step, micro)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=variant != "fp32"):
                logits = self.fwd(x)
            loss = torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), y.flatten()) / k
            loss.backward()
            total += loss.detach()
        return total

    def tensors(self):
        for name, p in self.names:
            s = self.opt.state[p]
            yield name, "w", p.detach()
            if s:
                yield name, "m", s["exp_avg"]; yield name, "v", s["exp_avg_sq"]; yield name, "step", s["step"]

    def digest(self):
        h = hashlib.sha256()
        for name, k, t in self.tensors():
            h.update((name + k).encode()); h.update(memoryview(t.cpu().contiguous().numpy()).cast("B"))
        return h.hexdigest()

    def state(self):
        return {"model": self.model.state_dict(), "opt": self.opt.state_dict()}

def warm(job, steps, variant="bf16"):
    for i in range(1, steps + 1):
        job.backward(i, variant); job.opt.step()
    sync()

# ---------------------------------------------------------------- size
def planes(a):                      # float32 -> bytes grouped by significance, most significant first
    b = a.view(np.uint8).reshape(-1, 4)
    return [np.ascontiguousarray(b[:, i]) for i in (3, 2, 1, 0)]

def zstd_size(chunks, level):
    try:
        import zstandard
    except ImportError:
        return None
    t = now(); c = zstandard.ZstdCompressor(level=level, threads=-1)
    n = sum(len(c.compress(x)) for x in chunks)
    return n, now() - t

def nv(chunks, algorithm):
    """nvCOMP through its Python package. Returns bytes, seconds on the GPU without the copies, exact."""
    from nvidia import nvcomp
    codec = nvcomp.Codec(algorithm=algorithm)
    size = 0; spent = 0.0; back = 0.0; ok = True
    for c in chunks:
        g = torch.from_numpy(c).to(DEV)
        arr = nvcomp.from_dlpack(torch.utils.dlpack.to_dlpack(g)); sync()
        t = now(); e = codec.encode(arr); n = e.buffer_size; sync(); spent += now() - t
        size += n
        t = now(); d = codec.decode(e, data_type="|u1"); sync(); back += now() - t
        ok &= bool(torch.equal(torch.utils.dlpack.from_dlpack(d.to_dlpack()).view(torch.uint8).flatten(), g))
        del g, arr, e, d
    return size, spent, back, ok

def size(a):
    v = a.variant
    job = Job(a); warm(job, a.warm, v)
    rec = TorchStepRecorder(job.opt, job.names, level="adaptive")
    N = job.n
    for step in range(a.warm + 1, a.warm + 1 + a.steps):
        loss = job.backward(step, v)
        raw = None
        if v == "clip":
            raw = {n: p.grad.detach().clone() for n, p in job.names}
            norm = torch.nn.utils.clip_grad_norm_(job.model.parameters(), 0.25)
            coef = torch.clamp(0.25 / (norm + 1e-6), max=1.0)
            same = all(torch.equal(raw[n] * coef, p.grad) for n, p in job.names)
            res(stage="size", variant=v, step=step, note="clip", norm=float(norm), coef=float(coef), raw_times_coef_exact=same)
        rec.before_step(); job.opt.step(); sync()
        prev, grads, meta = rec._before
        new = rec._snapshot(grads); groups = rec._groups(prev, grads, meta, new)
        out = {}
        for level in ("balanced", "adaptive"):
            t = now(); blob = R.encode_step(rec.kind, groups, prev, grads, new, level=level); enc = now() - t
            t = now(); got = R.load_step(blob, prev); dec = now() - t
            exact = all(np.array_equal(got[n][k].reshape(-1).view(np.uint32), new[n][k].reshape(-1).view(np.uint32))
                        for n in new for k in ("w", "m", "v"))
            st = R.step_stats(blob)
            out["replay-" + level] = dict(bpp=len(blob) / N, enc_s=enc, dec_s=dec, exact=exact,
                correction_bpp=st["correction_bytes"] / N, bf16_share=st["gradient_values"]["bfloat16"] / N)
            del got, blob
        if raw is not None:         # what the file would cost if the scale factor were kept apart
            out["clip-separated"] = dict(bpp=sum(len(mlcodec.compress(g.cpu().numpy().ravel())) for g in raw.values()) / N)
            raw = None
        t = now(); d = sum(len(mlcodec.compress(new[n][k], ref=prev[n][k])) for n in new for k in "wmv")
        out["mlcodec-delta"] = dict(bpp=d / N, enc_s=now() - t)
        cat = lambda S, k: np.concatenate([S[n][k].reshape(-1) for n in new])
        G = np.concatenate([grads[n].reshape(-1) for n in new]).astype(np.float32, copy=False)
        gp = planes(G)
        xp = []
        for k in "wmv":
            xp += planes((cat(new, k).view(np.uint32) ^ cat(prev, k).view(np.uint32)).view(np.float32))
        for lv in (1, 3):
            z = zstd_size(xp, lv)
            if z: out["xor-zstd%d" % lv] = dict(bpp=z[0] / N, enc_s=z[1])
            z = zstd_size(gp, lv)
            if z: out["grad-zstd%d" % lv] = dict(bpp=z[0] / N, enc_s=z[1])
        if step == a.warm + 1 and has("nvidia.nvcomp"):
            for alg in ("ANS", "Zstd", "GDeflate", "Bitcomp", "LZ4"):
                for label, ch in (("grad", gp), ("xor", xp)):
                    try:
                        s, t1, t2, ok = nv(ch, alg)
                        out["nvcomp-%s-%s" % (label, alg)] = dict(bpp=s / N, enc_s=t1, dec_s=t2, exact=ok)
                    except Exception as e:
                        out["nvcomp-%s-%s" % (label, alg)] = dict(error=repr(e)[:200])
        res(stage="size", variant=v, step=step, loss=float(loss), params=N, recipe=rec.kind, out=out)
        del prev, grads, new, G, gp, xp

# ---------------------------------------------------------------- time
def hwm():
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmHWM"): return int(line.split()[1]) / 1e6
    except OSError:
        return None

class AsyncSave:
    """Copy to pinned memory on the trainer, torch.save + fsync on a thread. One checkpoint in flight."""
    def __init__(self, job, path): self.job, self.path, self.buf, self.th = job, path, None, None
    def write(self):
        with open(self.path, "wb") as f:
            torch.save(self.buf, f); f.flush(); os.fsync(f.fileno())
    def __call__(self):
        self.wait()
        ts = {n + "." + k: t for n, k, t in self.job.tensors()}
        if self.buf is None:
            self.buf = {k: torch.empty(t.shape, dtype=t.dtype, pin_memory=True) for k, t in ts.items()}
        for k, t in ts.items(): self.buf[k].copy_(t, non_blocking=True)
        sync()
        self.th = threading.Thread(target=self.write); self.th.start()
    def wait(self):
        if self.th: self.th.join()

def timing(a):
    job = Job(a); warm(job, a.warm); opt = job.opt
    work = Path(a.work) / a.mode; shutil.rmtree(work, ignore_errors=True)
    ctx = None; drain = lambda: None; phases = []
    if a.mode.startswith(("sync", "async")):
        level = "adaptive" if a.mode.endswith("v2") else "balanced"
        run = R.Replay.create(work, opt, job.names, start_step=a.warm, checkpoint_interval=0, level=level)
        if a.mode.startswith("async"):
            ctx = run.async_writer(max_pending=2); w = ctx.__enter__(); act = w.record; drain = w.flush
        else:
            def act():
                run.record(profile=True); phases.append(run.last_record_ms)
    else:
        work.mkdir(parents=True)
        if a.mode == "plain": act = opt.step
        elif a.mode == "save":
            def act():
                opt.step()
                with open(work / "c.pt", "wb") as f:
                    torch.save(job.state(), f); f.flush(); os.fsync(f.fileno())
        elif a.mode == "save-async":
            s = AsyncSave(job, work / "c.pt"); drain = s.wait
            def act(): opt.step(); s()
        elif a.mode == "dcp-async":
            import torch.distributed.checkpoint as dcp
            box = [None, 0]
            def drain():
                if box[0] is not None: box[0].result()
            def act():
                opt.step(); drain(); shutil.rmtree(work / str(box[1] - 2), ignore_errors=True)
                box[0] = dcp.async_save(job.state(), checkpoint_id=str(work / str(box[1]))); box[1] += 1
        elif a.mode == "gpu":            # prototype encoder on the GPU, research/replay-gpu
            sys.path.insert(0, str(ROOT / "research" / "replay-gpu")); import recorder as G
            start = {n: [t.detach().clone().cpu() for t in (p, opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"])] for n, p in job.names}
            rec = G.GpuRecorder(opt, job.names, work, step=a.warm); drain = rec.flush
            act = lambda: rec.step(max_norm=0.25 if a.variant == "clip" else None)
        elif a.mode == "gradonly":   # the lower bound on the CPU: gradient copy + codec + fsync, no state, no check
            def act():
                gs = [p.grad.cpu().numpy().ravel() for _, p in job.names]; opt.step()
                with open(work / "g.bin", "wb") as f:
                    for g in gs:
                        u = g.view(np.uint32)
                        x = mlcodec.replay._backend.as_bf16((u >> 16).astype(np.uint16)) if not (np.bitwise_or.reduce(u) & 0xFFFF) else g
                        f.write(mlcodec.compress(x))
                    f.flush(); os.fsync(f.fileno())
    torch.cuda.reset_peak_memory_stats()
    fb, block = [], []; t_all = None; vram0 = torch.cuda.memory_allocated()
    for i in range(1, a.steps + 3):
        if i == 3: drain(); sync(); t_all = now()          # two unmeasured steps first
        sync(); t0 = now(); job.backward(a.warm + i, a.variant); sync(); t1 = now()
        act(); sync(); t2 = now()
        if i >= 3: fb.append((t1 - t0) * 1e3); block.append((t2 - t1) * 1e3)
    drain(); wall = now() - t_all
    if ctx: ctx.__exit__(None, None, None)
    med = lambda x: float(np.median(x))
    disk = sum(f.stat().st_size for f in work.rglob("*") if f.is_file())
    res(stage="time", mode=a.mode, variant=a.variant, work=a.work, vram_before_gb=vram0 / 1e9, params=job.n, steps=a.steps, fwd_bwd_ms=med(fb), step_call_ms=med(block),
        step_call_min=min(block), step_call_max=max(block), wall_ms_per_step=wall / a.steps * 1e3,
        vram_peak_gb=torch.cuda.max_memory_allocated() / 1e9, ram_peak_gb=hwm(), disk_bytes=disk, digest=job.digest(),
        phases_ms={k: med([p[k] for p in phases[2:]]) for k in phases[-1]} if phases else None)
    if a.mode == "gpu":
        rec.close(); files = sorted(work.glob("step-*.rg")); want = job.digest()
        step_bpp = [f.stat().st_size / job.n for f in files]
        cpu = {n: dict(zip("wmv", [t.numpy().ravel().copy() for t in x])) for n, x in start.items()}; G.lib(); tc = []
        for f in files[:3]: t = now(); cpu = G.cpu_advance(cpu, f); tc.append(now() - t)
        st = {n: [t.cuda() for t in x] for n, x in start.items()}; rd = G.GpuReader(); tg = []
        for f in files: sync(); t = now(); rd.advance(st, f); sync(); tg.append(now() - t)
        with torch.no_grad():
            for n, p in job.names:
                for x, y in zip((p, opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"]), st[n]): x.zero_(); x.copy_(y)
        res(stage="restore-gpu-format", variant=a.variant, bpp=step_bpp, full_snapshots=rec.bases, recipe=rec.kind, gpu_reader_s=float(np.median(tg)),
            c_reader_s=float(np.median(tc)), exact=job.digest() == want)
    if a.mode == "sync-v2":          # restore costs on the same history
        t = now(); run.restore(); t_tip = now() - t
        t = now(); run.restore(a.warm + 1); t_one = now() - t
        res(stage="restore", chain=a.steps + 2, tip_s=t_tip, first_delta_s=t_one, per_step_s=(t_tip - t_one) / (a.steps + 1))
        t = now(); cpu = {f"{n}.{k}": x.cpu() for n, k, x in job.tensors()}; pageable = now() - t
        pin = {k: torch.empty_like(x).pin_memory() for k, x in cpu.items()}
        t = now()
        for n, k, x in job.tensors(): pin[f"{n}.{k}"].copy_(x, non_blocking=True)
        sync(); pinned = now() - t
        res(stage="copy", bytes=sum(x.nbytes for x in cpu.values()), pageable_s=pageable, pinned_s=pinned)
    shutil.rmtree(work, ignore_errors=True)

# ---------------------------------------------------------------- recompute and crash
def recompute(a):
    """Alternative without Replay: a full checkpoint every K steps, then train the missing steps again."""
    work = Path(a.work) / "recompute"; ck, hs = work / "c.pt", work / "hashes.json"
    job = Job(a)
    if not a.check:
        shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)
        warm(job, a.warm); torch.save(job.state(), ck)
        d = {}; times = []
        for i in range(a.warm + 1, a.warm + a.steps + 1):
            sync(); t = now(); job.backward(i); job.opt.step(); sync(); times.append(now() - t); d[i] = job.digest()
        hs.write_text(json.dumps(d))
        # The other cheap variant: gradient only, torch's own optimizer as the replay
        gs = []
        prev = {f"{n}.{k}": x.clone() for n, k, x in job.tensors()}
        job.backward(a.warm + a.steps + 1); gs = [p.grad.clone() for _, p in job.names]; job.opt.step(); want = job.digest()
        with torch.no_grad():
            for n, k, x in job.tensors(): x.copy_(prev[f"{n}.{k}"])
        for (_, p), g in zip(job.names, gs): p.grad = g
        sync(); t = now(); job.opt.step(); sync()
        res(stage="gradonly-replay-on-gpu", exact=job.digest() == want, opt_ms=(now() - t) * 1e3)
    t = now(); s = torch.load(ck, map_location=DEV); job.model.load_state_dict(s["model"]); job.opt.load_state_dict(s["opt"]); sync()
    load = now() - t; want = json.loads(hs.read_text()); same = []; times = []
    for i in range(a.warm + 1, a.warm + a.steps + 1):
        sync(); t = now(); job.backward(i); job.opt.step(); sync(); times.append(now() - t); same.append(job.digest() == want[str(i)])
    res(stage="recompute", new_process=a.check, exact_steps=sum(same), of=len(same), first_bad=same.index(False) if False in same else None, last_hash=want[str(a.warm + a.steps)][:16],
        load_s=load, step_s=float(np.median(times)), deterministic_flag=torch.are_deterministic_algorithms_enabled())

def crash(a):
    work = Path(a.work) / "crash"; hs = Path(a.work) / "crash.json"; job = Job(a); end = a.warm + a.steps
    if not a.check:
        shutil.rmtree(work, ignore_errors=True); warm(job, a.warm); d = {}
        run = R.Replay.create(work, job.opt, job.names, start_step=a.warm, checkpoint_interval=0, level="adaptive")
        with run.async_writer(max_pending=2) as w:
            for i in range(a.warm + 1, end + 1):
                job.backward(i)
                if i == end: break
                w.record(); d[i] = job.digest(); hs.write_text(json.dumps(d))
            res(stage="crash", killed_in_step=end, accepted=w.step, committed=w.committed_step)
            job.opt.step(); d[end] = job.digest(); hs.write_text(json.dumps(d))
            sys.stdout.flush(); os.kill(os.getpid(), signal.SIGKILL if hasattr(signal, "SIGKILL") else signal.SIGTERM)
    want = json.loads(hs.read_text())
    t = now(); run = R.Replay.resume(work, job.opt, job.names); took = now() - t
    at = run.step; exact = at == a.warm or job.digest() == want[str(at)]; nxt = []
    for i in range(at + 1, end + 1):
        job.backward(i); run.record(); nxt.append(job.digest() == want[str(i)])
    bad = [r for r in run.verify() if not r["valid"]]
    res(stage="crash-resume", resumed_at=at, resume_s=took, state_exact=exact, following_exact=nxt, branch=run.name, invalid_steps=len(bad))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["size", "time", "recompute", "crash"])
    p.add_argument("--variant", default="bf16"); p.add_argument("--mode", default="plain")
    p.add_argument("--model", default="EleutherAI/pythia-160m"); p.add_argument("--tokens", default="tokens.pt")
    p.add_argument("--batch", type=int, default=8); p.add_argument("--seq", type=int, default=512)
    p.add_argument("--warm", type=int, default=20); p.add_argument("--steps", type=int, default=8)
    p.add_argument("--work", default="work"); p.add_argument("--tiny", action="store_true"); p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.tiny: a.batch, a.seq, a.warm = 4, 128, 5
    {"size": size, "time": timing, "recompute": recompute, "crash": crash}[a.stage](a)
