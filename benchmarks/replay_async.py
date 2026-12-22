"""Compare plain AdamW, synchronous Replay and a bounded background writer.

    python benchmarks/replay_async.py --steps 12 --width 1024 --device cuda
    python benchmarks/replay_async.py --steps 4 --width 32 --threads 1

Wall time includes input generation, forward/backward, updates, queue stalls,
flush and writer shutdown. It excludes model and history creation and independent
verification. CUDA synchronizes around each update in all three runs to measure
caller latency. An async call can return before its step is durable.
"""
import argparse
from contextlib import nullcontext
import os
from pathlib import Path
from statistics import median
import sys
import tempfile
from time import perf_counter

import numpy as np


def verify(model, opt, state, step):
    """Compare each decoded array directly with an independent plain optimizer."""
    if set(state) != set(dict(model.named_parameters())):
        raise AssertionError(f"unexpected parameters at step {step}")
    for name, p in model.named_parameters():
        s = opt.state[p]
        expected = {"w": p, "m": s["exp_avg"], "v": s["exp_avg_sq"], "step": s["step"]}
        if state[name].keys() != expected.keys():
            raise AssertionError(f"unexpected state at step {step} for {name}")
        for key, tensor in expected.items():
            ref = tensor.detach().cpu().numpy().reshape(-1)
            got = state[name][key]
            if (ref.shape != got.shape or ref.dtype != got.dtype
                    or ref.tobytes() != got.tobytes() or not np.isfinite(ref).all()):
                raise AssertionError(f"invalid or different bits at step {step} for {name}/{key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--max-pending", type=int, default=2)
    parser.add_argument("--threads", type=int, help="PyTorch CPU and Replay codec thread limits")
    parser.add_argument("--seed", type=int, default=731)
    args = parser.parse_args()
    if min(args.steps, args.width, args.batch, args.max_pending) < 1 or (
            args.threads is not None and args.threads < 1):
        parser.error("steps, dimensions, max-pending and threads must be positive")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    root = Path(__file__).resolve().parents[1]
    if (root / "mlcodec_replay").is_dir():
        sys.path.insert(0, str(root))
    import mlcodec_replay as replay

    cuda = args.device == "cuda"
    if cuda and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    w = args.width

    def make():
        torch.manual_seed(args.seed)
        model = torch.nn.Sequential(torch.nn.Linear(w, w), torch.nn.GELU(),
                                    torch.nn.Linear(w, w)).to(args.device)
        return model, torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.1, fused=cuda)

    def backward(model, opt):
        x = torch.randn(args.batch, w, device=args.device)
        opt.zero_grad(set_to_none=True)
        torch.nn.functional.mse_loss(model(x), x.tanh()).backward()

    def barrier():
        if cuda:
            torch.cuda.synchronize()

    # Initialize PyTorch kernels on a disposable model before the measured runs.
    model, opt = make()
    backward(model, opt)
    opt.step()
    barrier()
    count = sum(p.numel() for p in model.parameters())
    device = torch.cuda.get_device_name() if cuda else "CPU"
    print(f"{device} | torch {torch.__version__} | FP32 | {count:,} parameters | steps {args.steps}"
          f" | batch {args.batch} | max_pending {args.max_pending} | seed {args.seed}"
          f" | torch threads {torch.get_num_threads()} | codec threads {args.threads or 'auto'}")
    print("mode      wall_s   steps/s    call_p50_ms   drain_ms   step_B/param   history_MiB")
    with tempfile.TemporaryDirectory() as tmp:
        paths = {mode: Path(tmp) / mode for mode in ("sync", "async")}
        wall = {}
        for mode in ("plain", "sync", "async"):
            model, opt = make()
            run = None if mode == "plain" else replay.Replay.create(
                paths[mode], opt, model.named_parameters(), checkpoint_interval=0, threads=args.threads)
            calls = []
            barrier()
            start = perf_counter()
            with (run.async_writer(max_pending=args.max_pending) if mode == "async"
                  else nullcontext(run)) as writer:
                update = opt.step if writer is None else writer.record
                for _ in range(args.steps):
                    backward(model, opt)
                    barrier()
                    begin = perf_counter()
                    update()
                    barrier()
                    calls.append(1000 * (perf_counter() - begin))
                end_loop = perf_counter()
                if mode == "async" and writer.flush() != args.steps:
                    raise AssertionError("async flush did not commit every step")
            end = perf_counter()
            wall[mode] = end - start
            drain = 1000 * (end - end_loop) if mode == "async" else 0.0
            size = "-"
            if run is None:
                plain = model, opt
            else:
                path = paths[mode]
                reader = replay.Replay.open(path, threads=args.threads)
                if reader.head != args.steps:
                    raise AssertionError(f"{mode} index is incomplete")
                final = reader.restore()
                verify(model, opt, final, args.steps)
                verify(*plain, final, args.steps)
                del final
                steps = sum(f.stat().st_size for f in (path / "objects").glob("*.mlrs"))
                total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
                size = f"{steps / (count * args.steps):12.4f}   {total / 2**20:11.3f}"
            print(f"{mode:6s}  {wall[mode]:7.3f}  {args.steps / wall[mode]:8.2f}  "
                  f"{median(calls):13.3f}  {drain:9.2f}   {size}")

        # The two fresh, unbranched histories each contain one base and ordered
        # deltas. Replay each once, keeping only the latest decoded states in RAM.
        del plain
        model, opt = make()
        states, files = {}, {}
        for mode, path in paths.items():
            objects = path / "objects"
            base, = objects.glob("*.npz")
            states[mode] = replay.load_base(base)
            files[mode] = sorted(objects.glob("*.mlrs"))
            if len(files[mode]) != args.steps:
                raise AssertionError(f"{mode} step count differs")
        for step in range(1, args.steps + 1):
            backward(model, opt)
            opt.step()
            for mode in paths:
                states[mode] = replay.load_step(files[mode][step - 1], states[mode], threads=args.threads)
                verify(model, opt, states[mode], step)
        print(f"Both histories matched plain AdamW bit for bit ({args.steps}/{args.steps}).")
        print(f"Sync wall time / async wall time including drain = {wall['sync'] / wall['async']:.3f}x")


if __name__ == "__main__":
    main()
