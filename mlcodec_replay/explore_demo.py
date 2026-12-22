"""Compare four learning rates from the same CPU checkpoint without downloading data."""
import argparse
from pathlib import Path
import tempfile

from . import Replay


def run(path, horizon):
    import torch

    torch.manual_seed(731)
    torch.set_num_threads(1)
    model = torch.nn.Sequential(torch.nn.Linear(32, 32), torch.nn.GELU(), torch.nn.Linear(32, 32))
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.1)
    history = Replay.create(path, opt, model.named_parameters(), threads=1)
    probe = torch.randn(512, 32, generator=torch.Generator().manual_seed(13857))
    target = probe.tanh()

    def train_step(step):
        # Each branch gets the same batch at the same absolute step.
        x = torch.randn(64, 32, generator=torch.Generator().manual_seed(100000 + step))
        torch.nn.functional.mse_loss(model(x), x.tanh()).backward()

    @torch.no_grad()
    def evaluate():
        return torch.nn.functional.mse_loss(model(probe), target).item()

    for step in range(1, 13):
        opt.zero_grad(set_to_none=True)
        train_step(step)
        history.record()

    initial = evaluate()
    print(f"main at step 12 · validation MSE {initial:.7f}")
    result = history.explore(
        step=12, learning_rates=[0.001, 0.002, 0.004, 0.006], horizon=horizon,
        train_step=train_step, evaluate=evaluate,
    )
    for trial in result.trials:
        print(f"lr {trial.lr:.3f} · MSE {trial.score:.7f} · {trial.branch}")

    if (history.name, history.step, history.head) != ("main", 12, 12) or evaluate() != initial:
        raise AssertionError("exploration changed the source run")
    history.checkout(result.best_branch)
    if history.step != 12 + horizon or evaluate() != result.best_score:
        raise AssertionError("the selected branch did not reproduce its validation score")
    print(f"Selected lr {result.best_lr:.3f} at step {history.step} · main remains at step 12")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=int, default=100, help="updates per candidate")
    parser.add_argument("--path", type=Path, help="keep all branches in this new or empty directory")
    args = parser.parse_args()
    if args.horizon < 1:
        parser.error("--horizon must be positive")
    if args.path is not None:
        run(args.path, args.horizon)
    else:
        with tempfile.TemporaryDirectory() as directory:
            run(directory, args.horizon)


if __name__ == "__main__":
    main()
