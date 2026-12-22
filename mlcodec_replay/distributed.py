"""Coordinated checkpoints for replicated, CPU data-parallel optimizers.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
import hashlib
import json
from pathlib import Path
import struct
from uuid import uuid4

from ._history import Replay
from ._recovery import Recovery, _check_finite, _scan


class DistributedReplayError(RuntimeError):
    """All participants must resume before recording any further steps."""


def _group():
    import torch.distributed as dist
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("initialize the torch.distributed process group first")
    if dist.get_backend() == "nccl":
        raise ValueError("DistributedReplay requires a CPU collective backend such as Gloo")
    return dist.get_rank(), dist.get_world_size()


def _exchange(data):
    """Communicate only fixed-size bytes, never models or pickled Python objects."""
    import torch
    import torch.distributed as dist
    # All phases use the same shape, even if one rank enters the wrong
    # operation. The length distinguishes IDs, agreement and recovery.
    frame = bytes([len(data)]) + data.ljust(48, b"\0")
    packet = torch.tensor(list(frame), dtype=torch.uint8, device="cpu")
    peers = [torch.empty_like(packet) for _ in range(dist.get_world_size())]
    dist.all_gather(peers, packet)
    received = [bytes(t.tolist()) for t in peers]
    if any(row[0] != len(data) for row in received):
        raise DistributedReplayError("ranks entered different Replay operations")
    return [row[1:1 + len(data)] for row in received]


def _agree(stage, operation):
    """Turn local Python exceptions into a collective failure before returning."""
    failure = None
    try:
        result, identity = operation()
        signature = hashlib.sha256(json.dumps([stage, identity]).encode()).digest()
        status = b"\x01" + signature
    except Exception as exc:
        failure = exc
        status = bytes(33)
    peers = _exchange(status)
    errors = [i for i, value in enumerate(peers) if not value[0]]
    if errors:
        detail = " (%s)" % failure if failure is not None else ""
        raise DistributedReplayError("%s failed on ranks %s%s" % (stage, errors, detail)) from failure
    if len(set(peers)) != 1:
        raise DistributedReplayError("replicas disagree during %s" % stage)
    return result


def _committed(run):
    # Synchronous recording and create() keep the private CPU snapshot with
    # its digest, including moments, update counters, group settings and step.
    cursor, digest, _, state = run._cache
    if cursor != run._cursor:
        raise RuntimeError("stale snapshot")
    _check_finite(state, run.step)
    return digest.hex()


def _replica_path(root, rank):
    return Path(root) / ("rank-%05d" % rank)


def _survey(path, branch, rank, size, threads, training, level):
    reader = Replay.open(path, branch=branch, threads=threads, level=level)
    if reader._tracks_training != (training is not None):
        raise ValueError("supply the same training context as at creation")
    with reader._store.transaction() as db:
        session, saved_rank, saved_size = db.execute(
            "SELECT session,rank,world_size FROM distributed_replay").fetchone()
        if (saved_rank, saved_size) != (rank, size):
            raise ValueError("different rank or world size")
        digests = dict(db.execute(
            "SELECT step,digest FROM history JOIN nodes ON node=id WHERE branch=?", (branch,)))
        valid = [(step, digests[step]) for step, entry, _ in _scan(reader, db, branch)
                 if entry is not None]
    return (reader, valid, session), [session, reader._layout, branch, reader._tracks_training, reader._store.version]


def _common(valid, head):
    """Intersect verified steps from newest to oldest without sending the full index."""
    packet = struct.Struct(">qq32s")
    while True:
        step, digest = valid[-1] if valid else (-1, b"")
        peers = [packet.unpack(row) for row in _exchange(packet.pack(head, step, digest))]
        limit = min(row[1] for row in peers)
        if limit < 0:
            raise DistributedReplayError("no common verified optimizer state")
        if all(row[1] == limit for row in peers):
            if len({row[2] for row in peers}) == 1:
                return limit, digest, max(row[0] for row in peers)
            limit -= 1  # Different optimizer states at an otherwise valid step.
        while valid and valid[-1][0] > limit:
            valid.pop()


class DistributedReplay:
    """Call create, record and resume in the same order on every rank.

    DDP synchronizes gradients when the caller invokes loss.backward().
    Each rank keeps its own ordinary history, including local RNG and sampler
    state when a TrainingState is provided.
    """

    def __init__(self, local, session):
        self.local = local
        self._session = session
        self._step, self._branch = local.step, local.name
        self._failed = False

    @classmethod
    def create(cls, path, optimizer, names=None, *, training=None, **options):
        """Initialize a new history for each rank in the default process group."""
        rank, size = _group()
        session = _exchange(uuid4().bytes)[0].hex()

        def create():
            local = Replay.create(_replica_path(path, rank), optimizer, names, training=training, **options)
            with local._store.transaction(write=True) as db:
                db.execute("CREATE TABLE distributed_replay(session TEXT, rank INTEGER, world_size INTEGER)")
                db.execute("INSERT INTO distributed_replay VALUES(?,?,?)", (session, rank, size))
            return local, [session, local._layout, local._tracks_training, local._store.version, _committed(local)]

        return cls(_agree("create", create), session)

    @classmethod
    def resume(cls, path, optimizer, names=None, *, branch="main", training=None,
               level=None, threads=None):
        """Resume the newest finite step with matching verified optimizer bits on every rank."""
        rank, size = _group()

        def survey():
            if optimizer is None:
                raise ValueError("a live optimizer is required")
            return _survey(_replica_path(path, rank), branch, rank, size, threads, training, level)

        reader, valid, session = _agree("verify", survey)
        step, digest, highest = _common(valid, reader.step)
        target = branch
        if highest > step:
            target = "ddp-recovery-" + _exchange(uuid4().bytes)[0].hex()[:12]

        def restore():
            if target != branch:
                reader.branch(step, name=target)
            local = Replay.open(reader._store.root, optimizer, names, branch=target, training=training,
                                level=level, threads=threads)
            with local._store.transaction() as db:
                actual = local._parent(db)["digest"]
            if local.step != step or actual != digest:
                raise RuntimeError("history changed during recovery")
            reason = "replicas incomplete, invalid or divergent" if highest > step else None
            local.recovery = Recovery(branch, target, highest, step, reason)
            return local, [session, target, step, actual.hex()]

        return cls(_agree("restore", restore), session)

    @property
    def step(self):
        """Last update acknowledged by every participant."""
        return self._step

    @property
    def name(self):
        """Active branch name."""
        return self._branch

    @property
    def recovery(self):
        """The result of resume(), or None."""
        return self.local.recovery

    def record(self, *, metrics=None, after_step=None):
        """Commit one synchronized update and check exact replica agreement."""
        if self._failed:
            raise DistributedReplayError("recording stopped, resume all replicas first")

        def commit():
            local = self.local
            if (local.step, local.name) != (self._step, self._branch):
                raise RuntimeError("local cursor changed independently")
            step = local.record(metrics=metrics, after_step=after_step)
            return step, [self._session, self._branch, step, _committed(local)]

        self._failed = True
        self._step = _agree("record", commit)
        self._failed = False
        return self._step
