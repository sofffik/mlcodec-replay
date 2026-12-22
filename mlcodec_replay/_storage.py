"""History size accounting and parallel read-only snapshots.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
import json
import math
from concurrent.futures import ThreadPoolExecutor

from ._metadata import has_table
from ._store import check_number


def _bytes(path):
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return 0


def storage(run, db=None):
    """Count distinct inodes, including orphaned objects left by an interrupted writer."""
    if db is None:
        with run._store.transaction() as conn:
            return storage(run, conn)
    store = run._store
    index = _bytes(store.index)
    objects = links = 0
    seen = set()
    if store.objects.is_dir():
        for path in store.objects.iterdir():
            try:
                stat = path.lstat()
            except FileNotFoundError:
                continue
            key = (stat.st_dev, stat.st_ino) if stat.st_ino else path
            if key in seen:
                links += stat.st_size
            else:
                objects += stat.st_size
                seen.add(key)
    optimizer, groups = json.loads(run._layout)
    parameters = sum(math.prod(shape) for names, _ in groups for _, shape in names)
    historical = parameters * (12 if optimizer.startswith("Adam") else 4)
    counts = db.execute("""SELECT count(*),sum(n>1),sum(n-1) FROM
                           (SELECT count(*) AS n FROM history GROUP BY node)""").fetchone()
    nodes, shared, aliases = counts
    raw = measured = 0
    if has_table(db, "replay_sizes"):
        measured, amount = db.execute("""SELECT count(*), sum(raw_bytes) FROM replay_sizes
            WHERE node IN (SELECT node FROM history)""").fetchone()
        raw = amount or 0
    raw += (nodes - measured) * historical
    total = objects + index
    return dict(disk_bytes=total, index_bytes=index, object_bytes=objects, raw_bytes=raw,
                estimated=measured != nodes, unique_nodes=nodes, shared_nodes=shared or 0,
                shared_references=aliases or 0, hardlink_bytes=links, ratio=raw / total if total else None)


def restore_many(run, steps, *, branch, workers):
    """Parallelize across independent bases, decoding a shared prefix only once."""
    if type(workers) is not int or workers <= 0:
        raise ValueError("workers must be a positive integer")
    numbers = list(dict.fromkeys(check_number(i) for i in steps))
    name = run.name if branch is None else branch
    store = run._store
    groups = {}
    with store.transaction() as db:
        for number in numbers:
            _, row = store._target(db, name, number)
            groups.setdefault(row["base"], {})[number] = row
        tasks = []
        for targets in groups.values():
            last = max(targets)
            tasks.append((targets, list(store._chain(db, name, last, targets[last]))))

    def decode(task):
        targets, rows = task
        state, snapshots = None, {}
        for row in rows:
            state = store._decode(name, row, state, 1 if len(tasks) > 1 and workers > 1 else run._threads)
            number = row[0]
            if number in targets:
                store._checked(state, number, targets[number])
                # Inactive tensors can be shared even by non-adjacent steps.
                snapshots[number] = {k: {p: a.copy() for p, a in parts.items()} for k, parts in state.items()}
        return snapshots

    if workers == 1 or len(tasks) < 2:
        results = [decode(task) for task in tasks]
    else:
        with ThreadPoolExecutor(max_workers=min(len(tasks), workers)) as pool:
            results = list(pool.map(decode, tasks))
    states = {key: value for group in results for key, value in group.items()}
    return {n: states[n] for n in numbers}
