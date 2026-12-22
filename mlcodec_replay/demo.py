"""Try MLCodec Replay on a tiny CPU model without downloading data."""
import argparse
from pathlib import Path
import tempfile

from . import Replay, TorchStepRecorder


def _verify(actual, expected):
    for name, parts in expected.items():
        if set(actual[name]) != set(parts):
            raise AssertionError("different optimizer state for %s" % name)
        for key, want in parts.items():
            got = actual[name][key]
            if (got.dtype, got.shape, got.tobytes()) != (want.dtype, want.shape, want.tobytes()):
                raise AssertionError("bit mismatch in %s/%s" % (name, key))


def run(path, steps):
    import torch

    torch.manual_seed(731)
    torch.set_num_threads(1)
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 3))
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    recorder = TorchStepRecorder(opt, model.named_parameters())
    interval = 100
    history = Replay.create(path, opt, model.named_parameters(), checkpoint_interval=interval, threads=1)

    def update(batch):
        opt.zero_grad(set_to_none=True)
        torch.nn.functional.mse_loss(model(batch), batch[:, :3].sin()).backward()
        return history.record()

    samples = {}
    for i in range(1, steps + 1):
        batch = torch.randn(32, 8)
        update(batch)
        if i in (1, steps // 2, steps - 1, steps):
            samples[i] = recorder.state()
        if i % 1000 == 0:
            print("Recorded", i, "updates", flush=True)

    history = Replay.open(path, opt, model.named_parameters(), threads=1)
    for number, state in samples.items():
        _verify(history.restore(step=number), state)
        _verify(recorder.state(), state)
    change = history.diff(steps - 1, steps)
    print("Changed weights in the last step:", change["changed"], "of", change["parameters"])

    # Full checkpoint steps have no gradient. Preview the preceding update then.
    probe = steps if steps % interval else steps - 1
    _verify(history.what_if(step=probe, lr=0.002), samples[probe])
    preview = history.what_if(step=probe, lr=0.0001)
    moved = sum(int((preview[n]["w"] != parts["w"]).sum()) for n, parts in samples[probe].items())
    print("Predicted weight differences at step", probe, "with lr=0.0001", moved)
    _verify(recorder.state(), samples[steps])

    history.branch(step=steps - 1, name="low-lr")
    opt.param_groups[0]["lr"] = 0.0001
    update(batch)
    alternate = history.diff(steps, steps, other_branch="main")
    print("Different weights after changing the learning rate:", alternate["changed"])
    backup = history.rollback()
    _verify(recorder.state(), samples[steps - 1])
    update(batch)  # same batch, original learning rate
    _verify(recorder.state(), samples[steps])
    print("Original update reproduced bit for bit. Alternative saved as", backup)
    print(history.branches())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--path", type=Path, help="keep history in this new or empty directory")
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("--steps must be at least 2")
    if args.path is not None:
        run(args.path, args.steps)
    else:
        with tempfile.TemporaryDirectory() as directory:
            run(directory, args.steps)


if __name__ == "__main__":
    main()
