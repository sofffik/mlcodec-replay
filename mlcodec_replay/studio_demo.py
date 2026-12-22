"""Create a CPU history with a clean restart and six scored training branches.

Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""


def _demand(torch, size, seed):
    """Synthetic normalized electricity use from weather, occupancy and time of day."""
    rng = torch.Generator().manual_seed(seed)
    hour, temperature, humidity, activity = torch.rand(4, size, generator=rng)
    angle = 2 * torch.pi * hour
    temperature = 2 * temperature - 1
    occupied = ((hour > 0.30) & (hour < 0.82) & (activity > 0.2)).float()
    features = torch.stack((angle.sin(), angle.cos(), temperature, humidity, occupied), dim=1)
    demand = (0.18 + 0.45 * occupied + 0.5 * temperature.square()
              + 0.12 * temperature.relu() * humidity + 0.08 * angle.cos()
              + 0.02 * torch.randn(size, generator=rng))
    return features, demand[:, None]


def run(path, *, advanced=False, level="balanced"):
    """Train in a new or empty directory and return the selected Replay handle."""
    import torch

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return _experiment(path, torch, advanced, level)
    finally:
        torch.set_num_threads(threads)


def _experiment(path, torch, advanced, level):
    from . import Replay, TrainingState

    def build():
        nn = torch.nn
        net = nn.Sequential(nn.Linear(5, 32), nn.BatchNorm1d(32), nn.GELU(), nn.Dropout(0.1),
                            nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 1))
        return net, torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.01)

    torch.random.default_generator.manual_seed(731)
    model, opt = build()
    history = Replay.create(path, opt, model.named_parameters(), training=TrainingState(model),
                            checkpoint_interval=10, threads=1, adaptive=advanced, level=level)
    probe, target = _demand(torch, 1024, 8851)

    @torch.no_grad()
    def evaluate():
        model.eval()
        try:
            return torch.nn.functional.mse_loss(model(probe), target).item()
        finally:
            model.train()

    def train_step(number):
        # Both metrics describe the model immediately before this update.
        validation = evaluate()
        x, y = _demand(torch, 128, 100000 + number)
        loss = torch.nn.functional.mse_loss(model(x), y)
        loss.backward()
        return {"loss": loss.item(), "val_loss": validation}

    def record_until(end):
        for number in range(history.step + 1, end + 1):
            opt.zero_grad(set_to_none=True)
            history.record(metrics=train_step(number))

    record_until(23)
    # Recreate both objects to check that neither model buffers nor the dropout
    # generator silently restart from their initial state.
    rng = torch.get_rng_state()
    snapshot = {k: v.clone() for k, v in model.state_dict().items()}
    model, opt = build()
    history = Replay.resume(path, opt, model.named_parameters(), training=TrainingState(model),
                            threads=1)
    if (history.step != 23 or not torch.equal(rng, torch.get_rng_state())
            or any(not torch.equal(snapshot[k], v) for k, v in model.state_dict().items())):
        raise AssertionError("the fresh model did not recover step 23")
    print("Resumed step 23 with matching parameters, buffers and Torch CPU RNG")

    record_until(40)
    main_score = evaluate()
    print(f"main at step 40 · validation MSE {main_score:.7f}")
    options = {}
    rates = [0.0005, 0.004, 0.02]
    if advanced:
        # Isolate the fault injection. No invalid tensor ever enters the source branch.
        history.branch(32, name="fault-injection")
        guard = history.guard()
        opt.zero_grad(set_to_none=True)
        metrics = train_step(33)
        next(model.parameters()).grad.fill_(float("inf"))
        rejected = guard.record(metrics=metrics)
        if rejected.accepted or rejected.step != 32 or rejected.reason != "nonfinite_gradient":
            raise AssertionError("guard did not intercept the injected fault")
        opt.zero_grad(set_to_none=True)
        if not guard.record(metrics=train_step(33)).accepted:
            raise AssertionError("guard did not accept a clean retry")
        print(f"Rejected an infinite gradient and retried step 33 on {history.name}")
        history.checkout("main")
        rates = [0.0005, 0.001, 0.004, 0.01, 0.02, 0.05]
        options = dict(strategy="bayes", seed=17, max_trials=6, prune_every=5, prune_margin=0.001)
    result = history.optimize(
        step=32, horizon=20, search_space={"lr": rates, "weight_decay": [0., 0.1]},
        train_step=train_step, evaluate=evaluate, **options,
    )
    if (history.name, history.step, history.head) != ("main", 40, 40) or evaluate() != main_score:
        raise AssertionError("optimization changed the original model")
    for trial in result.trials:
        if trial.pruned:
            print(f"Pruned {trial.params} at step {history.branches()[trial.branch]}")
            continue
        label = " · best" if trial.branch == result.best_branch else ""
        print(f"lr {trial.params['lr']:.4f} · weight decay {trial.params['weight_decay']:.1f}"
              f" · validation MSE {trial.score:.7f}{label}")
    history.checkout(result.best_branch)
    if history.step != 52 or evaluate() != result.best_score:
        raise AssertionError("the winning branch did not reproduce its validation score")
    print(f"Selected {history.name} at step 52 · validation MSE {result.best_score:.7f}")
    return history
