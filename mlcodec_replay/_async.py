"""One training thread and one ordered writer for private CPU snapshots.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from itertools import islice
from threading import Condition, Event, Thread, current_thread

from ._backend import DecodeError
from ._metadata import prepare_metrics
from ._store import _can_overlap, check_number


class AsyncWriter:
    """Use Replay.async_writer() to create and drain a writer."""

    def __init__(self, run, limit, parent, commit_every):
        self._run = run
        self._limit = limit
        self._owner = current_thread()
        self._step = run.step
        self._committed = run.step
        self._commit_every = commit_every
        self._flush_to = run.step
        self._settings = parent["settings"]
        self._digest = parent["digest"]
        self._last = run._cached_parent(parent)
        self._extra = run._training_blob
        self._jobs = deque()
        self._encoder = None
        self._cleanup_error = None
        self._condition = Condition()
        self._finished = Event()
        self._closing = False
        self._failure = None
        self._reported = False
        self._recording = False
        self._thread = Thread(target=self._write, name="mlcodec-replay", daemon=True)
        self._thread.start()

    @property
    def step(self):
        """Latest accepted update. It may still be in memory."""
        return self._step

    @property
    def committed_step(self):
        """Latest step committed by this writer, or its starting point."""
        with self._condition:
            return self._committed

    @property
    def pending(self):
        """Updates awaiting commit, including the active write."""
        with self._condition:
            return len(self._jobs)

    def _write(self):
        try:
            self._write_loop()
        finally:
            try:
                if self._encoder is not None:
                    self._encoder.shutdown(wait=True)
            except BaseException as exc:
                self._cleanup_error = exc
            finally:
                self._finished.set()

    def _commit(self, jobs):
        # Advance only a private cursor inside the transaction. A checkpoint
        # (including a byte-limit checkpoint) can fall anywhere in the group.
        run = self._run
        work = copy(run) if len(jobs) > 1 else run
        with run._store.transaction(write=True) as db:
            for index, (number, _, update, prepared) in enumerate(jobs):
                parent = work._parent(db)
                if not index and (parent["digest"], parent["settings"]) != (self._digest, self._settings):
                    raise DecodeError("the recorded parent changed during background writing")
                last = index + 1 == len(jobs)
                node, digest = work._append(db, parent["base"], number, *update, prepared=prepared,
                                            sync_directory=last)
                if not last:
                    work._cursor = (number, node)
        return node, digest

    def _write_loop(self):
        # Active jobs count against the queue limit through SQLite commit.
        run = self._run
        while True:
            try:
                with self._condition:
                    self._condition.wait_for(lambda: self._closing or self._flush_to > self._committed
                                             or len(self._jobs) >= self._commit_every)
                    if not self._jobs:
                        return
                    jobs = list(islice(self._jobs, min(len(self._jobs), self._commit_every)))
                node, digest = self._commit(jobs)
            except BaseException as exc:
                with self._condition:
                    # The first parent is the last durable state, including
                    # when a later member has already written a payload.
                    self._failure = exc, self._jobs[0][1] if self._jobs else self._last
                    for _, _, _, future in self._jobs:
                        if future is not None:
                            future.cancel()
                    self._jobs.clear()
                    self._condition.notify_all()
                return
            with self._condition:
                number, update = jobs[-1][0], jobs[-1][2]
                run._cursor = (number, node)
                run._training_blob = update.training
                self._committed = number
                self._settings = update.settings
                self._digest = digest
                for _ in range(len(jobs)):
                    self._jobs.popleft()
                del jobs, update
                self._condition.notify_all()

    def _recover(self):
        """Only the owner may restore live tensors and clear gradients."""
        exc, state = self._failure
        self._reported = True
        self._failure = None
        self._last = None
        self._step = self._committed
        try:
            self._run._undo(state, self._settings, self._run._training_blob)
        except BaseException as recovery:
            raise recovery from exc
        raise exc

    def _wait(self, limit, *, flush=False):
        if current_thread() is not self._owner:
            raise RuntimeError("use the async writer on its training thread")
        if self._closing or self._reported:
            raise RuntimeError("async writer is closed or failed")
        if self._recording:
            raise RuntimeError("cannot record or flush inside an optimizer update")
        with self._condition:
            if flush and self._jobs:
                self._flush_to = self._step
                self._condition.notify_all()
            self._condition.wait_for(lambda: len(self._jobs) < limit or self._failure is not None)
            failed = self._failure is not None
        if failed:
            self._recover()

    def record(self, *, metrics=None, after_step=None):
        """Wait for capacity, update once and return the queued step number."""
        self._wait(self._limit)
        self._recording = True
        try:
            return self._record(prepare_metrics(metrics, after_step), after_step)
        finally:
            self._recording = False

    def _record(self, metrics, after_step):
        run = self._run
        number = check_number(self.step + 1)
        settings = run._before_update()
        prev, grads, meta = run._capture_update(self._last, self.step, self._settings, self._digest)
        try:
            update = run._advance(prev, grads, meta, metrics=metrics, after_step=after_step)
            if self._submit(number, prev, update):
                return number
        except BaseException:
            if self._step != number:
                run._undo(prev, settings, self._extra)
            raise
        # A previous write failed while the trainer was computing this update.
        self._recover()

    def _submit(self, number, prev, update):
        with self._condition:
            if self._failure is not None:
                return False
            # Interruption under the lock can still undo the submission.
            # After release the worker owns the update.
            last, extra = self._last, self._extra
            prepared = job = None
            try:
                # Reuse a spare CPU worker for large deltas. It can start the
                # next compression while the writer syncs the preceding file.
                # Only the writer can publish, strictly in submission order.
                if (self._limit > 1 and not self._run._checkpoint(number)
                        and _can_overlap(update.state, self._run._threads)):
                    if self._encoder is None:
                        self._encoder = ThreadPoolExecutor(max_workers=1, thread_name_prefix="replay-encode")
                    prepared = self._encoder.submit(update.encode)
                job = (number, prev, update, prepared)
                self._jobs.append(job)
                self._last, self._extra = update.state, update.training
                self._step = number
                self._condition.notify_all()
            except BaseException:
                if prepared is not None:
                    prepared.cancel()
                if self._jobs and self._jobs[-1] is job:
                    self._jobs.pop()
                self._last, self._extra, self._step = last, extra, number - 1
                raise
            return True

    def flush(self):
        """Wait for all accepted steps to commit. Propagate any background error."""
        self._wait(1, flush=True)
        return self.committed_step

    def _close(self):
        with self._condition:
            self._closing = True
            self._condition.notify_all()
        try:
            # Keep the history reserved even if Ctrl+C interrupts this wait.
            self._finished.wait()
        finally:
            self._thread.join()
            self._last = None
            try:
                if self._failure is not None:
                    self._recover()
                if self._cleanup_error is not None and not self._reported:
                    raise self._cleanup_error
            finally:
                self._run = None
