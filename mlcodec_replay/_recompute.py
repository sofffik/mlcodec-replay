"""Going back by training again, with a proof that every step came out the same.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
import json

from ._backend import DecodeError
from ._metadata import annotation
from ._step import light_sums, load_step
from ._store import digest_of


class NotRepeatable(RuntimeError):
    """Training a recorded step again gave other bits. step: the first such step. tensors: "name/part" that differ."""

    def __init__(self, step, tensors):
        self.step, self.tensors = step, tensors
        super().__init__("step %d does not repeat exactly: %d arrays differ, first %s. Record such training with its gradients"
                         % (step, len(tensors), tensors[0]))


def _options(run, settings):
    for group, saved in zip(run._rec.opt.param_groups, json.loads(settings)):
        group.update({k: tuple(v) if k == "betas" else v for k, v in saved.items()})


def recompute(run, step, train_step):
    if run._rec is None:
        raise RuntimeError("recompute() needs a live optimizer")
    if not callable(train_step):
        raise TypeError("train_step must be callable")
    run._check_layout()
    store, name, opt = run._store, run.name, run._rec.opt
    with store.transaction() as db:
        step, target = store._target(db, name, step)
        rows = list(store._chain(db, name, step, target))
        sums = {node: light_sums(store._path(node, False)) for _, node, base in rows if not base}
        ready = next((i for i, (_, node, _) in enumerate(rows) if sums.get(node) is not None), len(rows)) - 1
        nodes = {number: db.execute("SELECT digest,settings FROM nodes WHERE id=?", (node,)).fetchone()
                 for number, node, _ in rows[ready + 1:]}
        extra = {number: annotation(db, node) for number, node, _ in rows[ready + 1:]}
        start = store.read(db, name, rows[ready][0], run._threads)
        run._select(name, start, db=db)
    names, params, now = [n for n, _ in run._names], [p for _, p in run._names], ()
    try:
        for number, node, _ in rows[ready + 1:]:
            digest, settings = nodes[number]
            if sums[node] is None:                   # its gradient was kept: no need to train
                run._apply(load_step(store._path(node, False), run._rec.state(), run._threads), settings)
                now = None
            else:
                from ._gpu import live_sums
                _options(run, extra[number].update_settings or settings)
                opt.zero_grad(set_to_none=True)
                train_step(number)
                opt.step()
                _options(run, settings)
                now = [[*x[:2], list(x[2]), *x[3:]] for x in live_sums(names, params, opt)]
                if digest_of(number, settings, sums[node]) != digest:
                    raise DecodeError("damaged checksums of step %d" % number)
                if now != sums[node]:
                    known = {(x[0], x[1]): x for x in sums[node]}
                    raise NotRepeatable(number, ["%s/%s" % (x[0], x[1]) for x in now if known.get((x[0], x[1])) != x])
            if run._training is not None:
                run._training.restore(extra[number].training)
        opt.zero_grad(set_to_none=True)
        if now is None:                              # the last step was not checked on the way
            store._checked(run._rec.state(), step, target)
    except BaseException:
        with store.transaction() as db:
            run._select(name, store.read(db, name, rows[ready][0], run._threads), db=db)
        raise
    run._cursor, run._cache = (step, target["node"]), None
    if run._training is not None:
        run._training_blob = extra[step].training if step in extra else run._training_blob
    return step
