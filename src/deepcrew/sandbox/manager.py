"""Sandboxes that outlive a single run, one per key, closed when idle."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field

from deepcrew.logging_config import get_logger
from deepcrew.sandbox.base import Sandbox

log = get_logger("sandbox.manager")


@dataclass
class _Entry:
    sandbox: Sandbox
    in_use: int = 0
    last_used: float = field(default_factory=time.monotonic)


class SandboxManager:
    """
    Keeps one sandbox per key (for example a conversation id).

    A sandbox unused for ``idle_timeout`` seconds is closed. Call
    :meth:`close_all` when the application shuts down, or use ``async with``.
    """

    def __init__(self, factory: Callable[[], Sandbox], *, idle_timeout: float = 900.0) -> None:
        self.factory = factory
        self.idle_timeout = idle_timeout
        self._entries: dict[str, _Entry] = {}
        self._reaper: asyncio.Task[None] | None = None

    async def __aenter__(self) -> SandboxManager:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close_all()

    @contextlib.asynccontextmanager
    async def use(self, key: str) -> AsyncIterator[Sandbox]:
        """The key's sandbox, protected from idle cleanup while in the block."""
        entry = self._entries.get(key)
        if entry is None:
            entry = self._entries[key] = _Entry(self.factory())
        if self._reaper is None or self._reaper.done():
            self._reaper = asyncio.create_task(self._reap_forever())
        entry.in_use += 1
        try:
            yield entry.sandbox
        finally:
            entry.in_use -= 1
            entry.last_used = time.monotonic()

    async def close(self, key: str) -> None:
        """Close and forget one sandbox."""
        entry = self._entries.pop(key, None)
        if entry:
            try:
                await entry.sandbox.close()
            except Exception:  # pylint: disable=broad-exception-caught  # keep closing others
                log.warning("closing a sandbox failed", key=key, exc_info=True)

    async def reap(self) -> None:
        """Close every sandbox that has been idle too long."""
        now = time.monotonic()
        idle = [
            key
            for key, entry in self._entries.items()
            if not entry.in_use and now - entry.last_used >= self.idle_timeout
        ]
        for key in idle:
            await self.close(key)

    async def close_all(self) -> None:
        """Close everything and stop the cleanup task."""
        if self._reaper:
            self._reaper.cancel()
            await asyncio.gather(self._reaper, return_exceptions=True)
            self._reaper = None
        for key in list(self._entries):
            await self.close(key)

    async def _reap_forever(self) -> None:
        while True:
            await asyncio.sleep(max(self.idle_timeout / 4, 1.0))
            await self.reap()
