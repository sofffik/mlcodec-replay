"""Record and verify a chain of full FP32 AdamW updates on a seeded synthetic MLP.

From a checkout with the native libraries built and PyTorch installed, run
    python benchmarks/replay_training.py --steps 10 --width 512 --batch 64
    python benchmarks/replay_training.py --device cuda --fused --bf16

The optional --bf16 flag enables autocast for the forward pass. State remains FP32.
The initial weights stay in memory. Step sizes exclude that base. Delta and raw
sizes count only w/m/v. Timings include the first step and use cached file I/O
without fsync. This measures parameter and optimizer recovery, with no scheduler,
RNG or data-loader checkpoint. Memory scales with width squared and batch * width.
"""
import argparse
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import numpy as np


def verify(model, opt, state, step):
    """Compare with live PyTorch tensors independently of the recorder."""
    if state.keys() != dict(model.named_parameters()).keys():
        raise AssertionError(f"step {step} parameter names differ")
    for name, p in model.named_parameters():
        s = opt.state[p]
        expected = {"w": p, "m": s["exp_avg"], "v": s["exp_avg_sq"], "step": s["step"]}
        if state[name].keys() != expected.keys():
            raise AssertionError(f"step {step} missing or extra state for {name}")
        for key, tensor in expected.items():
            want = tensor.detach().cpu().numpy()
            got = state[name][key]
            if want.dtype != got.dtype or want.tobytes() != got.tobytes():
                raise AssertionError(f"step {step} bit mismatch in {name}/{key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--fused", action="store_true", help="request PyTorch's fused CUDA AdamW kernel")
    parser.add_argument("--bf16", action="store_true", help="run the forward pass with bfloat16 autocast")
    args = parser.parse_args()
    if min(args.steps, args.batch, args.width) < 1:
        parser.error("steps, batch size and width must be positive")
    if args.fused and args.device != "cuda":
        parser.error("--fused requires --device cuda for this benchmark")
    try:
        import torch
    except ImportError:
        parser.error("install PyTorch to run this benchmark")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    if args.device == "cuda" and args.bf16 and not torch.cuda.is_bf16_supported():
        parser.error("this GPU does not support bfloat16")

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import mlcodec_replay as R
    from mlcodec_replay import _backend

    torch.manual_seed(0)
    w = args.width

    def make():
        net = torch.nn.Sequential(torch.nn.Linear(w, w), torch.nn.GELU(), torch.nn.Linear(w, w)).to(args.device)
        kwargs = {"fused": True} if args.fused else {}
        optimizer = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.1, **kwargs)
        return net, optimizer

    def backward(net, optimizer, x):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.bf16):
            prediction = net(x)
        torch.nn.functional.mse_loss(prediction.float(), x.tanh()).backward()

    model, opt = make()
    rec = R.TorchStepRecorder(opt, model.named_parameters(), level=1)
    prev = rec.state()
    count = sum(p.numel() for p in model.parameters())
    print(f"Synthetic MLP | torch {torch.__version__} | {args.device} | bf16 autocast {args.bf16} | {count} parameters | batch {args.batch}")
    file_bytes = delta_bytes = 0
    capture = write = restore = 0.0
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "step.mlrs"
        for step in range(1, args.steps + 1):
            backward(model, opt, torch.randn(args.batch, w, device=args.device))
            if args.device == "cuda":
                torch.cuda.synchronize()
            start = perf_counter()
            rec.before_step()
            capture += perf_counter() - start
            opt.step()
            if args.device == "cuda":
                torch.cuda.synchronize()
            start = perf_counter()
            rec.save(path)
            write += perf_counter() - start
            file_bytes += path.stat().st_size
            start = perf_counter()
            state = R.load_step(path, prev)
            restore += perf_counter() - start
            verify(model, opt, state, step)
            for name, parts in state.items():
                for key in ("w", "m", "v"):
                    ref = prev[name].get(key)
                    if ref is None:
                        ref = np.zeros_like(parts[key])
                    delta_bytes += len(_backend.compress(parts[key], ref=ref, level=1))
            prev = state

    fresh, fresh_opt = make()
    R.apply_state(fresh_opt, prev, fresh.named_parameters())
    verify(fresh, fresh_opt, prev, args.steps)
    batch = torch.randn(args.batch, w, device=args.device)
    for net, optimizer in ((model, opt), (fresh, fresh_opt)):
        backward(net, optimizer, batch)
        optimizer.step()
    verify(fresh, fresh_opt, rec.state(), args.steps + 1)

    n = count * args.steps
    ms = 1000 / args.steps
    print(f"{rec.kind} | {args.steps} steps and next update after restore matched bit for bit")
    print(f"Bytes/parameter/step | replay file {file_bytes/n:.4f} | delta streams {delta_bytes/n:.4f} | raw 12")
    print(f"Mean ms/step | before_step {capture*ms:.2f} | save {write*ms:.2f} | load_step {restore*ms:.2f}")


if __name__ == "__main__":
    main()
