"""Optional per-node metadata. Existing optimizer-only histories need no migration.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
import hashlib
import json
import math
import zlib
from collections.abc import Mapping
from numbers import Real
from typing import NamedTuple, Optional

from ._backend import DecodeError


class Annotation(NamedTuple):
    metrics: Optional[str] = None
    training: Optional[bytes] = None
    update_settings: Optional[str] = None


def prepare_metrics(metrics, after_step):
    if after_step is not None and not callable(after_step):
        raise TypeError("after_step must be callable")
    if metrics is None:
        return None
    if not isinstance(metrics, Mapping):
        raise TypeError("metrics must be a mapping")
    result = {}
    for key, value in metrics.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("metric names must be non-empty strings")
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError("metrics must be finite scalar numbers")
        result[key] = float(value)
    return json.dumps(result, separators=(",", ":"), allow_nan=False)


def _digest(node, fields):
    h = hashlib.sha256(str(node).encode())
    for value in fields:
        data = value.encode() if isinstance(value, str) else value
        h.update((-1 if data is None else len(data)).to_bytes(8, "big", signed=True))
        if data is not None:
            h.update(data)
    return h.digest()


_CHUNK = 8 * 1024
_PACKED = b"MLTRREF2"


def _pack_training(db, data):
    """Independent hash-addressed blocks keep restoration independent of earlier steps."""
    db.execute("""CREATE TABLE IF NOT EXISTS training_chunks(
                  digest BLOB PRIMARY KEY, compressed INTEGER NOT NULL, body BLOB NOT NULL)""")
    blocks = []
    # Separate the typed JSON header from frequently changing tensors. A
    # single BatchNorm counter must not invalidate a mostly constant header.
    boundary = min(len(data), 12 + int.from_bytes(data[8:12], "little"))
    for start, stop in ((0, boundary), (boundary, len(data))):
        for i in range(start, stop, _CHUNK):
            block = data[i:min(i + _CHUNK, stop)]
            key = hashlib.sha256(block).digest()
            blocks.append(key)
            row = db.execute("SELECT compressed,body FROM training_chunks WHERE digest=?", (key,)).fetchone()
            if row is not None:
                if _unpack_block(row, key) != block:
                    raise DecodeError("inconsistent training block")
                continue
            packed = zlib.compress(block, 1)
            smaller = len(packed) + 16 < len(block)
            db.execute("INSERT INTO training_chunks VALUES(?,?,?)",
                       (key, int(smaller), packed if smaller else block))
    return _PACKED + b"".join(blocks)


def _unpack_block(row, key):
    if row is None or row[0] not in (0, 1) or not isinstance(row[1], bytes):
        raise DecodeError("missing or invalid training block")
    block = row[1]
    if row[0]:
        reader = zlib.decompressobj()
        try:
            block = reader.decompress(block, _CHUNK + 1)
        except zlib.error as exc:
            raise DecodeError("invalid compressed training block") from exc
        if not reader.eof or reader.unused_data:
            raise DecodeError("truncated or oversized training block")
    if not 0 < len(block) <= _CHUNK or hashlib.sha256(block).digest() != key:
        raise DecodeError("training block checksum mismatch")
    return block


def _unpack_training(db, data):
    if (len(data) - len(_PACKED)) % 32 or len(data) == len(_PACKED) or not has_table(db, "training_chunks"):
        raise DecodeError("invalid training block index")
    parts = []
    for i in range(len(_PACKED), len(data), 32):
        key = data[i:i + 32]
        row = db.execute("SELECT compressed,body FROM training_chunks WHERE digest=?", (key,)).fetchone()
        parts.append(_unpack_block(row, key))
    return b"".join(parts)


def save_annotation(db, node, metrics=None, training=None, update_settings=None):
    if (training is not None and has_table(db, "training_config")
            and db.execute("SELECT version FROM training_config").fetchone()[0] == 2):
        training = _pack_training(db, training)
    fields = Annotation(metrics, training, update_settings)
    if fields == Annotation():
        return
    db.execute("""CREATE TABLE IF NOT EXISTS annotations(
        node INTEGER PRIMARY KEY REFERENCES nodes(id), metrics TEXT,
        training BLOB, update_settings TEXT, digest BLOB NOT NULL)""")
    db.execute("INSERT INTO annotations VALUES(?,?,?,?,?)", (node, *fields, _digest(node, fields)))


def has_table(db, name):
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def annotation(db, node):
    if has_table(db, "annotations"):
        row = db.execute("SELECT metrics,training,update_settings,digest FROM annotations WHERE node=?",
                         (node,)).fetchone()
        if row is not None:
            fields = Annotation(*row[:3])
            if (any(v is not None and not isinstance(v, t) for v, t in zip(fields, (str, bytes, str)))
                    or _digest(node, fields) != row[3]):
                raise DecodeError("invalid Replay metadata for node %s" % node)
            if fields.training and fields.training.startswith(_PACKED):
                fields = fields._replace(training=_unpack_training(db, fields.training))
            return fields
    return Annotation()
