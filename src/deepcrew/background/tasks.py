"""Tasks that keep running while the agent does something else."""

from __future__ import annotations

import asyncio
import builtins
import contextlib
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Literal

from deepcrew.exceptions import BackgroundTaskError
from deepcrew.logging_config import get_logger

log = get_logger("background")

TaskStatus = Literal["running", "completed", "failed", "stopped", "timed_out"]
TaskListener = Callable[["BackgroundTask"], None]


@dataclass
class BackgroundTask:
    """One tool call running, or run, apart from the turn that started it."""

    id: str
    tool: str
    description: str = ""
    tool_call_id: str = ""
    status: TaskStatus = "running"
    result: str = ""
    started_at: float = field(default_factory=time.time)
    ended_at: float | None = None
    max_output_chars: int = 30_000
    # False while a turn is still waiting on the call.
    background: bool = True
    notified: bool = False
    reported: bool = False
    error: BaseException | None = field(default=None, repr=False)
    # Longest it may run once in the background.
    timeout: float | None = None
    limit: asyncio.Timeout | None = field(default=None, repr=False)
    _output: str = field(default="", repr=False)
    _dropped: int = field(default=0, repr=False)
    _read: int = field(default=0, repr=False)
    runner: asyncio.Task[None] | None = field(default=None, repr=False)
    detach_requested: asyncio.Event = field(default_factory=asyncio.Event, repr=False)

    @property
    def running(self) -> bool:
        """Still going."""
        return self.status == "running"

    @property
    def duration_ms(self) -> float:
        """How long it has run, or ran."""
        return round(((self.ended_at or time.time()) - self.started_at) * 1000, 1)

    @property
    def output(self) -> str:
        """Progress output kept so far; the oldest is dropped past the limit."""
        return self._output

    def append(self, text: str) -> None:
        """Add progress output."""
        combined = self._output + text
        excess = max(len(combined) - self.max_output_chars, 0)
        self._dropped += excess
        self._output = combined[excess:]

    def read_new(self) -> str:
        """Output produced since the last read."""
        start = max(self._read - self._dropped, 0)
        self._read = self._dropped + len(self._output)
        return self._output[start:]


Job = Callable[[BackgroundTask], Awaitable[str]]


class BackgroundTasks:
    """
    The background tasks of one run or conversation.

    Tasks live in this process: they do not survive a restart. Call
    :meth:`close` when done, or use ``async with``.
    """

    def __init__(
        self,
        *,
        max_running: int = 8,
        max_output_chars: int = 30_000,
        max_finished: int = 100,
    ) -> None:
        self.max_running = max_running
        self.max_output_chars = max_output_chars
        self.max_finished = max_finished
        self._tasks: dict[str, BackgroundTask] = {}
        self._count = 0
        self._finished = asyncio.Event()
        self._listeners: list[TaskListener] = []

    async def __aenter__(self) -> BackgroundTasks:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    def start(
        self,
        job: Job,
        *,
        tool: str,
        description: str = "",
        tool_call_id: str = "",
        timeout: float | None = None,
        background: bool = True,
    ) -> BackgroundTask:
        """
        Start ``job``; it receives the task so it can append output.

        ``timeout`` bounds the time spent in the background, from the start or
        from when a waiting call moves there.
        """
        if background:
            self._check_capacity()
        self._count += 1
        task = BackgroundTask(
            id=f"task_{self._count}",
            tool=tool,
            description=description,
            tool_call_id=tool_call_id,
            max_output_chars=self.max_output_chars,
            background=background,
            timeout=timeout,
        )
        self._tasks[task.id] = task
        task.runner = asyncio.create_task(self._run(task, job))
        self._prune()
        return task

    async def foreground(self, task: BackgroundTask, after: float | None = None) -> bool:
        """
        Wait on a task started with ``background=False``.

        True if it finished and was removed; False if it moved to the background,
        because :meth:`detach` was called or ``after`` seconds passed.
        """
        runner = task.runner
        if runner is None:
            return True
        detach = asyncio.create_task(task.detach_requested.wait())
        try:
            while True:
                await asyncio.wait(
                    {runner, detach}, timeout=after, return_when=asyncio.FIRST_COMPLETED
                )
                if runner.done():
                    self._tasks.pop(task.id, None)
                    return True
                if task.background or self._promote(task):
                    return False
                after = None  # no room in the background: keep waiting
        except asyncio.CancelledError:
            await self._cancel(task)
            raise
        finally:
            detach.cancel()

    def get(self, task_id: str) -> BackgroundTask:
        """The task, or BackgroundTaskError."""
        task = self._tasks.get(task_id)
        if task is None:
            raise BackgroundTaskError(f"No background task {task_id!r}.")
        return task

    def list(self) -> builtins.list[BackgroundTask]:
        """Background tasks, oldest first."""
        return [t for t in self._tasks.values() if t.background]

    def detach(self, tool_call_id: str | None = None) -> int:
        """
        Move calls a turn is waiting on to the background, so it can continue.

        Returns how many were moved, which ``max_running`` may limit.
        ``tool_call_id`` limits it to one call.
        """
        waiting = [
            t
            for t in self._tasks.values()
            if not t.background and t.running and tool_call_id in (None, t.tool_call_id)
        ]
        moved = [task for task in waiting if self._promote(task)]
        for task in moved:
            task.detach_requested.set()
        return len(moved)

    async def stop(self, task_id: str) -> BackgroundTask:
        """Cancel a task. Stopping a finished one changes nothing."""
        task = self.get(task_id)
        if task.running:
            task.notified = True  # whoever stopped it already knows
            await self._cancel(task)
        return task

    async def wait(
        self,
        task_id: str | None = None,
        timeout: float | None = None,  # noqa: ASYNC109 - part of the public API
    ) -> BackgroundTask | None:
        """
        Wait for one task, or without an id for any finished one not yet reported.

        Returns None if there is nothing to wait for or the time ran out. A task
        named by id is returned even if it is still running.
        """
        if task_id is not None:
            task = self.get(task_id)
            if task.running and task.runner:
                await asyncio.wait({task.runner}, timeout=timeout)
            return task
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(timeout):
                return await self._next_finished()
        return None

    def has_finished(self) -> bool:
        """Whether a finished task is still waiting to be reported."""
        return any(t.background and not t.running and not t.notified for t in self._tasks.values())

    def has_outstanding(self) -> bool:
        """Whether anything is still running or waiting to be reported."""
        return self.has_finished() or any(t.background and t.running for t in self._tasks.values())

    def take_finished(self) -> builtins.list[BackgroundTask]:
        """Finished tasks not yet reported, marking them as reported."""
        done = [t for t in self.list() if not t.running and not t.notified]
        for task in done:
            task.notified = True
        return done

    def subscribe(self, listener: TaskListener) -> Callable[[], None]:
        """Call ``listener`` when a background task ends; returns an unsubscribe."""
        self._listeners.append(listener)
        return lambda: self._listeners.remove(listener)

    async def close(self) -> None:
        """Stop everything still running."""
        for task in list(self._tasks.values()):
            if task.running:
                await self._cancel(task)

    def _check_capacity(self) -> None:
        if self._full():
            raise BackgroundTaskError(
                f"{self.max_running} background tasks are already running; "
                "stop one or wait for it."
            )

    def _full(self) -> bool:
        return sum(1 for t in self.list() if t.running) >= self.max_running

    def _promote(self, task: BackgroundTask) -> bool:
        """Move a waiting call to the background, if there is room, and start its clock."""
        if self._full():
            return False
        task.background = True
        if task.limit and task.timeout is not None:
            task.limit.reschedule(asyncio.get_running_loop().time() + task.timeout)
        return True

    async def _next_finished(self) -> BackgroundTask | None:
        while True:
            self._finished.clear()
            for task in self.list():
                if not task.running and not task.notified:
                    return task
            if not any(t.background and t.running for t in self._tasks.values()):
                return None
            await self._finished.wait()

    async def _run(self, task: BackgroundTask, job: Job) -> None:
        limit = asyncio.timeout(task.timeout if task.background else None)
        task.limit = limit
        try:
            async with limit:
                task.result = await job(task)
            task.status = "completed"
        except asyncio.CancelledError:
            task.status = "stopped"
            raise
        except Exception as exc:  # pylint: disable=broad-exception-caught  # any tool may fail
            task.error = exc
            task.status = "timed_out" if limit.expired() else "failed"
            task.result = f"Stopped after {task.timeout}s." if limit.expired() else f"Error: {exc}"
        finally:
            self._ended(task)

    async def _cancel(self, task: BackgroundTask) -> None:
        if task.runner:
            task.runner.cancel()
            await asyncio.gather(task.runner, return_exceptions=True)
        if task.running:  # cancelled before it ever ran
            task.status = "stopped"
            self._ended(task)

    def _ended(self, task: BackgroundTask) -> None:
        task.ended_at = time.time()
        self._finished.set()
        if not task.background:
            return
        log.info(
            "background task ended",
            event="background_task_done",
            task_id=task.id,
            tool=task.tool,
            status=task.status,
            duration_ms=task.duration_ms,
        )
        for listener in list(self._listeners):
            try:
                listener(task)
            except Exception:  # pylint: disable=broad-exception-caught  # user code
                log.warning("background task listener raised", exc_info=True)

    def _prune(self) -> None:
        reported = [t.id for t in self._tasks.values() if not t.running and t.notified]
        for task_id in reported[: max(len(reported) - self.max_finished, 0)]:
            del self._tasks[task_id]
