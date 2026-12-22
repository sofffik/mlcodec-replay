"""Bounded standalone suffixes and explicitly owned rolling histories.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

from ._backend import DecodeError
from ._metadata import annotation, has_table, save_annotation
from ._step import _atomic_write
from ._store import Store, check_number, real_path, tip


def _destination(run, destination, keep_last, max_bytes):
    for limit in (keep_last, max_bytes):
        if limit is not None and not check_number(limit):
            raise ValueError("retention limits must be positive")
    target = Path(destination)
    if os.path.lexists(target):
        raise FileExistsError("retention needs a new destination: %s" % target)
    target = real_path(target)
    if run._store.root in target.parents:
        raise ValueError("destination must be outside the source history")
    return target


def _sync(directory):
    if os.name == "posix":
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _annotation(run, db, node):
    item = annotation(db, node)
    if run._tracks_training and item.training is None:
        raise DecodeError("missing TrainingState at node %s" % node)
    return item


def _plan(run, source, branch, start, end, folder):
    """Build the new index and initial base. Defer copying payloads until the budget fits."""
    store = Store(folder, version=run._store.version)
    store.load_policy(source)
    cursor, state, settings = run._store.read(source, branch, start, run._threads)
    original = cursor[1]
    first = _annotation(run, source, original)
    parent, _ = store.initialize(start, run._interval, run._layout, state, settings, first.training)
    del state
    anchor = start
    original_base = run._store._target(source, branch, start)[1]["base"]
    size = store._path(parent, True).stat().st_size
    files = []
    source_sizes = has_table(source, "replay_sizes")
    chain = 0
    with store.transaction(write=True) as out:
        if first.metrics is not None or first.update_settings is not None:
            if first.training is not None:
                out.execute("DELETE FROM annotations WHERE node=?", (parent,))
            save_annotation(out, parent, *first)
        rows = source.execute("""SELECT h.step,h.node,n.parent,n.base,n.digest,n.settings
                               FROM history h JOIN nodes n ON h.node=n.id
                               WHERE h.branch=? AND h.step>? ORDER BY h.step""", (branch, start))
        expected = start + 1
        for step, node, previous, base, digest, options in rows:
            full = step == base
            if expected != step or previous != original or (not full and base != original_base):
                raise DecodeError("broken history before step %d" % step)
            expected += 1
            if full:
                anchor = step
            saved = out.execute("INSERT INTO nodes(parent,base,digest,settings) VALUES(?,?,?,?)",
                                (parent, anchor, digest, options)).lastrowid
            out.execute("INSERT INTO history VALUES ('main',?,?)", (step, saved))
            save_annotation(out, saved, *_annotation(run, source, node))
            path = run._store._path(node, full)
            length = path.stat().st_size
            size += length
            chain = 0 if full else chain + length
            if source_sizes:
                raw = source.execute("SELECT raw_bytes FROM replay_sizes WHERE node=?", (node,)).fetchone()
                if raw:
                    out.execute("INSERT INTO replay_sizes VALUES (?,?,?,?)", (saved, raw[0], length, chain))
            files.append((path, store._path(saved, full)))
            original, original_base, parent = node, base, saved
        if expected != end + 1:
            raise DecodeError("incomplete history suffix")
    return store, files, size + store.index.stat().st_size


def _fit(run, source, branch, folder, keep_last, max_bytes):
    end, _ = tip(source, branch)
    upper = min(keep_last or end + 1, end - run._start + 1)
    if max_bytes is not None:
        # All objects except the first survive unchanged. Bound the number
        # of rows we need to rebuild even for a very long source history.
        remaining = max_bytes
        rows = source.execute("""SELECT step,node,base FROM history JOIN nodes ON node=id
                                 WHERE branch=? ORDER BY step DESC LIMIT ?""", (branch, upper - 1))
        for i, (step, node, base) in enumerate(rows, 1):
            remaining -= run._store._path(node, step == base).stat().st_size
            if remaining <= 0:
                upper = i
                break
    lower, candidate = 0, upper
    while candidate:
        result = _plan(run, source, branch, end - candidate + 1, end, folder)
        if max_bytes is None or result[2] <= max_bytes:
            if candidate == upper:
                return result
            lower = candidate
        else:
            upper = candidate - 1
        # This directory is private staging space inside TemporaryDirectory.
        shutil.rmtree(folder)
        candidate = (lower + upper + 1) // 2
    raise ValueError("max_bytes cannot accommodate a verified history ending at step %d" % end)


def compact(run, destination, *, keep_last=None, max_bytes=None, branch=None):
    """Export a verified suffix as a new main and return an unbound Replay reader."""
    run._require_idle()
    target = _destination(run, destination, keep_last, max_bytes)
    branch = run.name if branch is None else branch
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=".replay-build-") as temp:
        folder = Path(temp) / "history"
        with run._store.transaction() as source:
            store, files, _ = _fit(run, source, branch, folder, keep_last, max_bytes)
            for src, dst in files:
                with src.open("rb") as reader, dst.open("xb") as writer:
                    shutil.copyfileobj(reader, writer)
                    writer.flush()
                    os.fsync(writer.fileno())
        _sync(store.objects)
        _sync(folder)
        reader = type(run).open(folder, threads=run._threads)
        for entry in reader.verify():
            if not entry["valid"]:
                raise DecodeError("invalid retained step %d: %s" % (entry["step"], entry["reason"]))
        if max_bytes is not None and _size(store) > max_bytes:
            raise ValueError("retained history exceeds max_bytes")
        # Reserve the destination exclusively and publish its index last.
        target.mkdir()
        store.objects.rename(target / "objects")
        store.index.rename(target / "history.sqlite3")
        _sync(target)
        _sync(target.parent)
    return type(run).open(target, threads=run._threads)


def _size(store):
    return store.index.stat().st_size + sum(p.stat().st_size for p in store.objects.iterdir())


def _current(directory):
    token = (directory / "CURRENT").read_text(encoding="ascii")
    if not re.fullmatch(r"run-[0-9a-f]{32}", token):
        raise DecodeError("invalid rolling history pointer")
    path = directory / token
    if path.is_symlink() or not path.is_dir():
        raise DecodeError("missing rolling generation")
    return path


class RollingWriter:
    """Continue on a private single-branch copy, rotating it after synchronous updates."""

    def __init__(self, run, destination, *, keep_last=None, max_bytes=None):
        run._require_idle()
        run._before_update()
        if keep_last is None and max_bytes is None:
            raise ValueError("supply keep_last or max_bytes for a rolling history")
        with run._store.transaction() as db:
            run._parent(db)
        self._root = _destination(run, destination, keep_last, max_bytes)
        self._root.mkdir(parents=True)
        self._limits = dict(keep_last=keep_last, max_bytes=max_bytes)
        self.rotations = 0
        self._closed = False
        try:
            self._rotate(run)
        except BaseException:
            # An impossible byte limit should leave the path available for a retry.
            if not any(self._root.iterdir()):
                self._root.rmdir()
            raise

    @classmethod
    def open(cls, destination, optimizer=None, names=None, **kwargs):
        """Open the latest generation as a normal Replay history."""
        from ._history import Replay
        return Replay.open(_current(Path(destination)), optimizer, names, **kwargs)

    @property
    def path(self):
        """Directory of the current copy."""
        return self._run._store.root

    @property
    def step(self):
        """Latest committed step."""
        return self._run.step

    def _rotate(self, old):
        folder = self._root / ("run-" + uuid4().hex)
        new = compact(old, folder, **self._limits)
        with old._store.transaction() as db:
            old._parent(db)
        if new.step != old.step:
            raise RuntimeError("source moved during rotation")
        # Reuse the live binding. Reopening with an optimizer would reset
        # gradients, random streams and possibly pending group settings.
        new._rec, new._names = old._rec, old._names
        new._training, new._training_blob = old._training, old._training_blob
        with _atomic_write(self._root / "CURRENT", fsync=True) as f:
            f.write(folder.name.encode("ascii"))
        _sync(self._root)
        self._run = new
        if old._store.root.parent == self._root:
            self.rotations += 1
            self._retire(old)

    @staticmethod
    def _retire(old):
        """Delete only the files of our own preceding, unmodified generation."""
        store = old._store
        if store.root.is_symlink() or store.objects.is_symlink() or store.index.is_symlink():
            raise RuntimeError("rolling directory changed")
        with store.transaction() as db:
            old._parent(db)
            files = {store._path(node, step == base) for node, step, base in db.execute(
                "SELECT node,step,base FROM history JOIN nodes ON node=id WHERE branch='main'")}
            if (db.execute("SELECT 1 FROM history WHERE branch!='main'").fetchone()
                    or set(store.objects.iterdir()) != files
                    or set(store.root.iterdir()) != {store.index, store.objects}):
                raise RuntimeError("unexpected files or branches in rolling directory")
        for path in files:
            path.unlink()
        store.objects.rmdir()
        store.index.unlink()
        store.root.rmdir()

    def record(self, **kwargs):
        """Call in place of optimizer.step(). Return the committed step."""
        if self._closed:
            raise RuntimeError("rolling writer is closed")
        if _current(self._root) != self.path or self._run.branches() != {"main": self.step}:
            raise RuntimeError("rolling history was changed by another writer")
        number = self._run.record(**kwargs)
        count, budget = self._limits["keep_last"], self._limits["max_bytes"]
        try:
            if ((count is not None and number - self._run._start + 1 > count)
                    or (budget is not None and _size(self._run._store) > budget)):
                self._rotate(self._run)
        except Exception as exc:
            self._closed = True
            raise RuntimeError("step %d committed, rotation failed. Reopen the latest history" % number) from exc
        return number

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self._closed = True
