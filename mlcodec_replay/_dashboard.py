"""Read-only visual projection of a Replay index. No tensor values are embedded.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
import json
import math

from ._backend import DecodeError
from ._diff import diff_states
from ._metadata import has_table
from ._recovery import _scan
from ._step import step_stats
from ._view import PAGE


def _numbers(raw):
    try:
        return {key: val for key, val in json.loads(raw or "{}").items()
                if type(val) in (float, int) and math.isfinite(val)}
    except (TypeError, ValueError, AttributeError, OverflowError):
        return {}


def _lineage(branches):
    """Derive a tree of shared prefixes, without inferring who created a branch.

    A trie node links one full prefix to its first visible representative. Use
    main first, then earlier node IDs to put related experiments next to one
    another even when branch names sort in a different order.
    """
    prefixes = {}
    order = sorted(range(len(branches)), key=lambda i: (branches[i]["name"] != "main", branches[i]["steps"]))
    for lane, i in enumerate(order):
        branch = branches[i]
        prefix = 0
        branch.update(shared_with=None, shared_step=None, lane=lane)
        for step, node in branch["steps"]:
            key = prefix, step, node
            if key in prefixes:
                prefix, owner = prefixes[key]
                branch.update(shared_with=owner, shared_step=step)
            else:
                prefix = len(prefixes) + 1
                prefixes[key] = prefix, i


def _trials(db, endpoints):
    if not has_table(db, "trials"):
        return []
    fields, join = "'grid',0,t.horizon", ""
    if has_table(db, "trial_details"):
        fields = "coalesce(d.strategy,'grid'),coalesce(d.pruned,0),coalesce(d.target_horizon,t.horizon)"
        join = "LEFT JOIN trial_details d ON t.node=d.node"
    query = """SELECT t.node,t.study,t.params,t.score,t.mode,t.horizon,%s
               FROM trials t %s ORDER BY t.node DESC""" % (fields, join)
    trials = []
    for node, study, params, score, mode, horizon, strategy, pruned, target in db.execute(query):
        if node not in endpoints:
            continue
        name, step = endpoints[node]
        if pruned or score is None or not math.isfinite(score):
            score = None
        trials.append(dict(branch=name, step=step, study=study, score=score, mode=mode,
                           params=json.loads(params), horizon=horizon, strategy=strategy,
                           pruned=bool(pruned), target_horizon=target))
    return trials


def _inspect(run, db, name, cursor):
    """Use the verification pass for the heatmap, keeping only one extra state."""
    errors = {}
    previous = heat = None
    for step, entry, reason in _scan(run, db, name):
        if reason is not None:
            errors[step] = reason
        if step == cursor - 1 and entry is not None:
            previous = entry[1]
        if step >= cursor and previous is not None:
            if step == cursor and entry is not None:
                heat = diff_states(previous, entry[1])
            previous = None
    return errors, heat


def snapshot(run, verify=False, *, layers=False):
    """Summarize each shared object once. Verification and index share a read transaction."""
    from ._storage import storage

    optimizer, groups = json.loads(run._layout)
    parameters = sum(math.prod(shape) for names, _ in groups for _, shape in names)
    branches, nodes = [], {}
    active, cursor = run.name, run.step
    incidents = run.events()
    heat = None
    with run._store.transaction() as db:
        names = [r[0] for r in db.execute(
            "SELECT DISTINCT branch FROM history ORDER BY branch!='main',branch")]
        annotated = has_table(db, "annotations")
        fields = "a.metrics,a.training IS NOT NULL,a.update_settings" if annotated else "NULL,0,NULL"
        join = "LEFT JOIN annotations a ON a.node=h.node" if annotated else ""
        query = """SELECT h.step,h.node,n.base,n.settings,%s FROM history h
                   LEFT JOIN nodes n ON n.id=h.node %s WHERE branch=? ORDER BY step""" % (fields, join)
        endpoints = {}
        for name in names:
            steps, errors = [], {}
            if verify:
                errors, comparison = _inspect(run, db, name, cursor if name == active else -1)
                if comparison is not None:
                    heat = comparison
            for step, node, base, settings, metrics, context, used in db.execute(query, (name,)):
                if node not in nodes:
                    try:
                        size = run._store._path(node, base == step).stat().st_size
                    except FileNotFoundError:
                        size = None
                    try:
                        lr = json.loads(used or settings)[0].get("lr")
                        if type(lr) not in (int, float) or not math.isfinite(lr):
                            lr = None
                    except (AttributeError, KeyError, IndexError, TypeError, ValueError, OverflowError):
                        lr = None
                    nodes[node] = dict(base=step == base, size=size, lr=lr,
                                       metrics=_numbers(metrics), context=bool(context))
                    # Ordinary browsing stays metadata-only. A verified report can
                    # also show the encoding breakdown for each shared delta once.
                    if verify and run._store.version == 2 and step != base and size is not None:
                        try:
                            stats = step_stats(run._store._path(node, False))
                        except (DecodeError, OSError):
                            pass  # The verifier reports a damaged step separately.
                        else:
                            nodes[node]["codecs"] = stats.get("codec_bytes", {})
                steps.append([step, node])
                # Prefer the trial's own branch over a later fork inheriting its endpoint.
                if node not in endpoints or name.startswith(("optimize-", "explore-")):
                    endpoints[node] = (name, step)
            branches.append(dict(name=name, steps=steps, errors=errors))
        trials = _trials(db, endpoints)
        usage = storage(run, db=db)
        if layers and not verify and cursor > 0:
            try:
                pair = run._store.read_pair(db, active, cursor - 1, active, cursor, run._threads)
                heat = diff_states(*pair)
            except (DecodeError, ValueError):
                # A damaged history or the initial checkpoint still has useful metadata.
                pass
    _lineage(branches)
    return dict(active=active, cursor=cursor, optimizer=optimizer, parameters=parameters,
                branches=branches, nodes=nodes, trials=trials, size=usage["disk_bytes"], verified=verify,
                storage=usage, events=incidents, layers=heat, history_version=run._store.version)


def render(run, verify=False, live=False):
    info = snapshot(run, verify=verify, layers=not live)
    # Keep user-defined names out of HTML parsing, including closing script tags.
    payload = json.dumps(info, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    return PAGE.replace("/*LIVE*/false", "true" if live else "false").replace("/*SNAPSHOT*/null", payload)
