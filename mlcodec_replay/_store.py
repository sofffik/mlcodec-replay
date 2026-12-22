"""Local history index. Branches share immutable payload files and copy only index entries.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
import hashlib
import json
import os
import sqlite3
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from itertools import zip_longest
from pathlib import Path

import numpy as np

from ._backend import DecodeError, _MAXBLK
from ._metadata import has_table, save_annotation
from ._base import load_base, save_base
from ._step import NeedsRecompute, _write_parts, load_step
from ._stream import checksum

_PARALLEL_BYTES = 8 << 20
_GPU_STEPS = 2                # shorter chains are not worth moving the state to the GPU


def _can_overlap(state, threads):
    """Use a spare worker only when the codec cannot already occupy it."""
    workers = threads or os.cpu_count() or 1
    if workers < 2:
        return False
    size = 0
    for parts in state.values():
        if parts["w"].size > (workers - 1) * _MAXBLK:
            return False
        size += sum(a.nbytes for a in parts.values())
    return size >= _PARALLEL_BYTES


def fingerprint(state, step=None, settings=None):
    """Also cover untouched parameters and Adam counters, which aren't in MLRSTEP1."""
    digest = hashlib.sha256(json.dumps([step, settings]).encode())
    for name in sorted(state):
        for key, a in sorted(state[name].items()):
            digest.update(json.dumps([name, key, a.shape, a.dtype.str]).encode())
            digest.update(memoryview(a).cast("B"))
    return digest.digest()


def quick_fingerprint(state, step=None, settings=None, threads=None):
    """The same coverage with a 64-bit checksum per array, which many threads or a GPU can compute.

    It finds damage and mistakes. Like the SHA-256 form, which sits next to the data, it is no protection from forgery.
    """
    items = [(name, key, a) for name in sorted(state) for key, a in sorted(state[name].items())]
    sums = []
    for name, key, a in items:
        plain = np.ascontiguousarray(a).reshape(-1)
        value = checksum(plain.view(np.uint32), threads) if a.dtype.itemsize == 4 else plain.tobytes().hex()
        sums.append([name, key, a.shape, a.dtype.str, value])
    return digest_of(step, settings, sums)


def digest_of(step, settings, sums):
    """sums: [name, key, shape, dtype, checksum] of every array, sorted by name and key."""
    return hashlib.sha256(json.dumps([step, settings, sums]).encode()).digest()


def check_number(n):
    if type(n) is not int or not 0 <= n < 2**63:
        raise ValueError("expected a nonnegative 64-bit step number")
    return n


def tip(db, branch):
    row = db.execute("SELECT step, node FROM history WHERE branch=? ORDER BY step DESC LIMIT 1",
                     (branch,)).fetchone()
    if row is None:
        raise ValueError("unknown branch %r" % branch)
    return tuple(row)


def real_path(path):
    """Path.resolve(), made safe on Windows while another process creates the directory.

    There it can fail for a moment, or return the \\\\?\\ form, which is not a valid SQLite URI.
    """
    for attempt in range(20):
        try:
            text = str(Path(path).resolve())
            break
        except OSError:
            if os.name != "nt" or attempt == 19:
                raise
            time.sleep(0.01)
    if os.name == "nt" and text.startswith("\\\\?\\"):
        text = "\\\\" + text[8:] if text[4:8].upper() == "UNC\\" else text[4:]
    return Path(text)


def copy_branch(db, source, target, step):
    if not isinstance(target, str) or not target.strip() or "\0" in target:
        raise ValueError("expected a nonempty branch name")
    if db.execute("SELECT 1 FROM history WHERE branch=? LIMIT 1", (target,)).fetchone():
        raise ValueError("branch %r already exists" % target)
    db.execute("INSERT INTO history SELECT ?,step,node FROM history WHERE branch=? AND step<=?",
               (target, source, step))


class Store:
    def __init__(self, path, *, version=1):
        self.root = real_path(path)
        self.index = self.root / "history.sqlite3"
        self.objects = self.root / "objects"
        # Declare the required reader even if the current tip is a full base.
        self.version = version
        self.adaptive = False
        self.max_chain_bytes = None
        self.device = None                           # a CUDA device that applies steps when reading, or None

    def fingerprint(self, state, step, settings, threads=None):
        if self.version < 3:
            return fingerprint(state, step, settings)
        return quick_fingerprint(state, step, settings, threads)

    def load_policy(self, db):
        if has_table(db, "storage_policy"):
            row = db.execute("SELECT max_chain_bytes, adaptive FROM storage_policy").fetchone()
            if (row is None or row[1] not in (0, 1) or (row[0] is not None and
                    (type(row[0]) is not int or row[0] < 1))):
                raise DecodeError("invalid history storage policy")
            self.max_chain_bytes, self.adaptive = row[0], bool(row[1])

    @contextmanager
    def transaction(self, write=False):
        if not self.index.is_file():
            raise FileNotFoundError(self.index)
        # Even the first read after a process crash may need SQLite journal recovery.
        mode = "rw" if write or os.access(self.index, os.W_OK) else "ro"
        with closing(sqlite3.connect(self.index.as_uri() + "?mode=" + mode, uri=True)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield db

    def initialize(self, start, interval, layout, state, settings, training=None):
        self.root.mkdir(parents=True, exist_ok=True)
        if any(self.root.iterdir()):
            raise FileExistsError("use an empty directory or Replay.open() for an existing history")
        self.objects.mkdir()
        self.index.touch(exist_ok=False)
        try:
            return self._initialize_index(start, interval, layout, state, settings, training)
        except BaseException:
            # No other operation can create a second history in this directory.
            # Remove only the files reserved for our failed first snapshot.
            self._path(1, True).unlink(missing_ok=True)
            self.index.unlink(missing_ok=True)
            self.objects.rmdir()
            raise

    def _initialize_index(self, start, interval, layout, state, settings, training=None):
        with self.transaction(write=True) as db:
            db.execute("CREATE TABLE config(version INTEGER, start INTEGER, interval INTEGER, layout TEXT)")
            db.execute("INSERT INTO config VALUES (?,?,?,?)", (self.version, start, interval, layout))
            db.execute("""CREATE TABLE nodes(
                id INTEGER PRIMARY KEY, parent INTEGER REFERENCES nodes(id),
                base INTEGER NOT NULL, digest BLOB NOT NULL, settings TEXT NOT NULL)""")
            db.execute("""CREATE TABLE history(
                branch TEXT NOT NULL, step INTEGER NOT NULL, node INTEGER REFERENCES nodes(id),
                PRIMARY KEY(branch,step)) WITHOUT ROWID""")
            if self.adaptive or self.max_chain_bytes is not None:
                db.execute("CREATE TABLE storage_policy(max_chain_bytes INTEGER, adaptive INTEGER NOT NULL)")
                db.execute("INSERT INTO storage_policy VALUES (?,?)",
                           (self.max_chain_bytes, int(self.adaptive)))
            node, digest = self.append(db, "main", start, None, start, state, settings)
            if training is not None:
                # Readers without PyTorch must also notice a missing annotation.
                db.execute("CREATE TABLE training_config(version INTEGER NOT NULL)")
                db.execute("INSERT INTO training_config VALUES (?)", (2 if self.adaptive else 1,))
            save_annotation(db, node, training=training)
            return node, digest

    def _path(self, node, base):
        return self.objects / ("%016x.%s" % (node, "npz" if base else "mlrs"))

    def append(self, db, branch, step, parent, base, state, settings, encode_delta=None,
               threads=None, timer=None, prepared=None, *, sync_directory=True):
        # Only private CPU snapshots cross threads. Finish both operations
        # before creating a file. A queued delta may already be encoding.
        if prepared is not None:
            digest = self.fingerprint(state, step, settings, threads)
            payload = prepared.result()
        elif self.version < 3 and base != step and _can_overlap(state, threads):
            with ThreadPoolExecutor(max_workers=1) as pool:
                waiting = pool.submit(self.fingerprint, state, step, settings)
                payload = encode_delta()
                digest = waiting.result()
        else:
            digest = self.fingerprint(state, step, settings, threads)
            if base != step:
                payload = encode_delta()
        if timer:
            # Add only the wait and setup outside encode_delta, never count overlap twice.
            timer.mark("checksum_outside_encode")
        raw = sum(a.nbytes for parts in state.values() for a in parts.values())
        node = self.insert(db, branch, step, parent, base, digest, settings, state, payload if base != step else None,
                           raw=raw, timer=timer, sync_directory=sync_directory)
        return node, digest

    def chain_bytes(self, db, node):
        row = (db.execute("SELECT chain_bytes FROM replay_sizes WHERE node=?", (node,)).fetchone()
               if has_table(db, "replay_sizes") else None)
        return row[0] if row else 0

    def insert(self, db, branch, step, parent, base, digest, settings, state, payload, *, raw, timer=None,
               sync_directory=True):
        """Store one step: a full state if base equals step, else the encoded payload. Return its node.

        state may be None for a payload whose size the caller has already checked against max_chain_bytes.
        """
        db.execute("""CREATE TABLE IF NOT EXISTS replay_sizes(
                      node INTEGER PRIMARY KEY REFERENCES nodes(id), raw_bytes INTEGER NOT NULL,
                      object_bytes INTEGER NOT NULL, chain_bytes INTEGER NOT NULL)""")
        chain = 0
        if base != step:
            chain = self.chain_bytes(db, parent) + sum(map(len, payload))
            if self.max_chain_bytes is not None and chain > self.max_chain_bytes and state is not None:
                base, chain = step, 0
        # Never reuse a dangling ID after recovery from a damaged index.
        db.execute("CREATE INDEX IF NOT EXISTS replay_history_nodes ON history(node)")
        cur = db.execute("""INSERT INTO nodes(id,parent,base,digest,settings)
                         SELECT max(coalesce((SELECT max(id) FROM nodes),0),
                                    coalesce((SELECT max(node) FROM history),0))+1,?,?,?,?""",
                         (parent, base, digest, settings))
        node = cur.lastrowid
        path = self._path(node, base == step)
        if base == step:
            size = save_base(path, state, fsync=True, adaptive=True) if self.adaptive else save_base(
                path, state, fsync=True)
        elif self.adaptive and self._share_delta(db, base, digest, node, path, payload):
            size = sum(map(len, payload))
        else:
            size = _write_parts(path, payload, fsync=True)
        db.execute("INSERT INTO replay_sizes VALUES(?,?,?,?)", (node, raw, size, chain))
        # Each file is already durable. One directory sync covers all
        # renames and links preceding publication of the same transaction.
        if sync_directory:
            self.sync_objects()
        if timer:
            timer.mark("write")
        db.execute("INSERT INTO history VALUES (?,?,?)", (branch, step, node))
        return node

    def sync_objects(self):
        if os.name == "posix":
            fd = os.open(self.objects, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)

    def _share_delta(self, db, base, digest, node, path, payload):
        # Same resulting state alone is insufficient. what_if needs the exact
        # original gradient. Compare the entire encoded recipe before linking.
        db.execute("CREATE INDEX IF NOT EXISTS replay_identical ON nodes(digest)")
        candidates = db.execute("""SELECT id FROM nodes
            WHERE base=? AND digest=? AND id<>?""", (base, digest, node))
        for (other,) in candidates:
            src = self._path(other, False)
            try:
                with src.open("rb") as f:
                    if not all(f.read(len(p)) == p for p in payload) or f.read(1):
                        continue
                os.link(src, path)
                return True
            except OSError:
                # Normal write on filesystems without hard links, or an orphaned target.
                continue
        return False

    def _target(self, db, branch, step):
        if step is None:
            step = tip(db, branch)[0]
        check_number(step)
        target = db.execute("""SELECT node, parent, base, digest, settings FROM history
                              JOIN nodes ON node=id WHERE branch=? AND step=?""", (branch, step)).fetchone()
        if target is None:
            first, last = db.execute("SELECT min(step),max(step) FROM history WHERE branch=?", (branch,)).fetchone()
            if first is not None and first <= step <= last:
                raise DecodeError("missing history entry at step %d" % step)
            raise ValueError("step %d is unavailable on branch %r" % (step, branch))
        return step, target

    def _chain(self, db, branch, step, target):
        """Check every index entry, even when another branch shares its files."""
        base = target["base"]
        rows = db.execute("""SELECT step, node, parent, base FROM history JOIN nodes ON node=id
                            WHERE branch=? AND step BETWEEN ? AND ? ORDER BY step""", (branch, base, step))
        previous = None
        expected = base
        for number, node, parent, anchor in rows:
            if number != expected or anchor != base or (number != base and parent != previous):
                raise DecodeError("broken history before step %d" % number)
            yield number, node, number == base
            previous = node
            expected += 1
        if expected != step + 1 or previous != target["node"]:
            raise DecodeError("broken history at step %d" % step)

    def _decode(self, branch, row, state, threads):
        number, node, is_base = row
        path = self._path(node, is_base)
        try:
            return load_base(path) if is_base else load_step(path, state, threads=threads)
        except (DecodeError, FileNotFoundError) as e:
            raise (NeedsRecompute if isinstance(e, NeedsRecompute) else DecodeError)("cannot read step %d on %r: %s" % (number, branch, e)) from e

    def _follow(self, branch, rows, state, threads):
        from ._gpu._reader import StepFailed, explain, follow
        paths = [self._path(node, False) for _, node, _ in rows[1:]]
        try:
            return follow(state, paths, self.device, threads)
        except StepFailed as exc:
            position = exc.position
            explain(state, paths, position, self.device, threads,
                    lambda before: self._decode(branch, rows[position + 1], before, threads))

    def _name_damage(self, db, branch, rows, state, threads):
        """The GPU cannot check single steps that the CPU wrote. After a wrong final state, find the damaged one."""
        from ._gpu._reader import inspect
        entries = [(number, *db.execute("SELECT digest, settings FROM nodes WHERE id=?", (node,)).fetchone()) for number, node, _ in rows]
        reasons = inspect(state, entries, [self._path(node, False) for _, node, _ in rows[1:]], self.device, threads,
                          lambda i, before: self._decode(branch, rows[i], before, threads))
        for reason in reasons:
            if reason is not None and reason.startswith("cannot read step"):
                raise DecodeError(reason)

    def _checked(self, state, step, target):
        if self.fingerprint(state, step, target["settings"]) != target["digest"]:
            raise DecodeError("history checksum mismatch at step %d" % step)
        return (step, target["node"]), state, target["settings"]

    def read(self, db, branch, step, threads):
        """Decode at most one checkpoint interval. Reject holes and broken parent links."""
        step, target = self._target(db, branch, step)
        rows = list(self._chain(db, branch, step, target))
        state = self._decode(branch, rows[0], None, threads)
        if self.device is not None and self.version >= 3 and len(rows) > _GPU_STEPS:
            try:
                after = self._follow(branch, rows, state, threads)
                try:
                    return self._checked(after, step, target)
                except DecodeError:
                    self._name_damage(db, branch, rows, state, threads)
                    raise
            except DecodeError:                      # damaged data, confirmed by the CPU
                raise
            except Exception as exc:                 # no video memory, for example
                warnings.warn("Replay: going back on the GPU failed (%s: %s). The CPU repeats it."
                              % (type(exc).__name__, exc), RuntimeWarning, stacklevel=4)
        for row in rows[1:]:
            state = self._decode(branch, row, state, threads)
        return self._checked(state, step, target)

    def read_pair(self, db, left, first, right, second, threads):
        """Decode common ancestors once. load_step never mutates its input."""
        first, a = self._target(db, left, first)
        second, b = self._target(db, right, second)
        rows = self._chain(db, left, first, a)
        others = self._chain(db, right, second, b)
        before = after = None
        for x, y in zip_longest(rows, others):
            if x == y and before is after:
                before = after = self._decode(left, x, before, threads)
            else:
                if x is not None:
                    before = self._decode(left, x, before, threads)
                if y is not None:
                    after = self._decode(right, y, after, threads)
        self._checked(before, first, a)
        if before is not after:
            self._checked(after, second, b)
        return before, after
