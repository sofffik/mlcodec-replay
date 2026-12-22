"""Opt-in group commit for short synchronous runs on a single training thread.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
from contextlib import contextmanager
from copy import copy
from threading import current_thread

from ._metadata import prepare_metrics
from ._store import check_number


class GroupWriter:
    """Steps become visible together on successful exit, never in the middle of a group."""

    def __init__(self, run, db):
        self._work = copy(run)  # private cursor and cache, shared optimizer
        self._db = db
        self._owner = current_thread()
        self._busy = self._failed = False
        self._original = None

    @property
    def step(self):
        """Latest step of the open group."""
        return self._work.step

    def record(self, *, metrics=None, after_step=None):
        """Update once and return the step number. It is stored when the group ends."""
        if self._db is None or self._failed or self._busy or current_thread() is not self._owner:
            raise RuntimeError("group writer is inactive, failed, reentrant or owned by another thread")
        self._busy = True
        try:
            run, db = self._work, self._db
            values = prepare_metrics(metrics, after_step)
            settings = run._before_update()
            number = check_number(run.step + 1)
            row = run._parent(db)
            prev, grads, meta = run._capture_update(
                run._cached_parent(row), run.step, row["settings"], row["digest"])
            if self._original is None:
                self._original = prev, settings, run._training_blob
            update = run._advance(prev, grads, meta, metrics=values, after_step=after_step)
            node, digest = run._append(db, row["base"], number, *update, sync_directory=False)
            run._cursor = (number, node)
            run._cache = (run._cursor, digest, update.settings, update.state)
            run._training_blob = update.training
            return number
        except BaseException:
            self._failed = True
            raise
        finally:
            self._busy = False


@contextmanager
def grouped_writer(run):
    if not run._writer_lock.acquire(blocking=False):
        raise RuntimeError("another operation is already active on this history")
    writer = None
    try:
        run._before_update()
        run.last_record_ms = None
        with run._store.transaction(write=True) as db:
            run._parent(db)
            writer = GroupWriter(run, db)
            yield writer
            if writer._failed:
                raise RuntimeError("a failed record invalidated the entire commit group")
            if writer._original is not None:
                run._store.sync_objects()
    except BaseException:
        if writer is not None and writer._original is not None:
            run._undo(*writer._original)
        raise
    else:
        work = writer._work
        run._cursor, run._cache = work._cursor, work._cache
        run._training_blob = work._training_blob
    finally:
        if writer is not None:
            writer._db = writer._original = None
            writer._work._cache = writer._work._training_blob = None
        run._writer_lock.release()
