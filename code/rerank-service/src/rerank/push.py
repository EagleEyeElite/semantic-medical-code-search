"""Push this service's status to the search-service over a WebSocket it hosts.

Nobody polls this service for its startup. It opens ONE connection outward,
to the search-service (`SEARCH_SERVICE_PUSH_URL`, a wss:// URL the deployment
gives the job, plus `GPU_PUSH_TOKEN`), and sends a frame whenever it has
something: every change of its startup (a step begun, completed, reworded),
every change of a model or a card, four times a second while a model loads
(the bytes the running step has downloaded or read), and every three
seconds otherwise as a heartbeat carrying the cards' figures. The search-
service keeps the latest frame and fans every frame out to the browsers
holding its /ws/gpu, so a page sees a step the moment it happens and never
asks for it.

The connection is reconnected with backoff when it drops or cannot be made
(the search-service redeploys, the route blinks); the service keeps loading
and answering whatever the push does. Unset URL: nothing is pushed, nothing
is logged twice a second, the /events stream and /healthz still say it all.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Callable

log = logging.getLogger("rerank.push")

#: Cadence while the service is still loading and once it serves. Seconds.
#: Every CHANGE is a frame at once (a step begun or completed, a model's
#: state, a card): the interval only paces what has no event of its own --
#: the measured progress of a running load (bytes downloaded, bytes of
#: weights read; load_progress.py) and the cards' sampled figures. Four a second is as fast as a
#: reader can follow a bar; the serving cadence is what the cards page asked
#: for (every three seconds).
LOADING_INTERVAL = 0.25
SERVING_INTERVAL = 3.0
#: Reconnect backoff, seconds, capped.
BACKOFF_START = 1.0
BACKOFF_MAX = 15.0


def configured_url() -> str | None:
    url = os.environ.get("SEARCH_SERVICE_PUSH_URL", "").strip()
    return url or None


def push_url(base: str, token: str | None) -> str:
    """The wss URL with the token as a query parameter (a header cannot be
    set on every WebSocket client; the search-service accepts either)."""
    if not token:
        return base
    return f"{base}{'&' if '?' in base else '?'}token={token}"


class Pusher:
    """One outward connection, fed by `poke()` from any thread."""

    def __init__(
        self,
        url: str,
        token: str | None,
        frame: Callable[[], dict],
        ready: Callable[[], bool],
    ) -> None:
        self._url = push_url(url, token)
        self._frame = frame
        self._ready = ready
        self._wake: asyncio.Event | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self.sent = 0

    def poke(self) -> None:
        """Something changed: send a frame now. Safe from a worker thread."""
        loop, wake = self._loop, self._wake
        if loop is None or wake is None:
            return
        loop.call_soon_threadsafe(wake.set)

    async def run(self) -> None:
        import websockets

        self._loop = asyncio.get_running_loop()
        self._wake = asyncio.Event()
        backoff = BACKOFF_START
        while True:
            try:
                async with websockets.connect(self._url, open_timeout=10, ping_interval=20) as ws:
                    log.info("pushing status to %s", self._url.split("?")[0])
                    backoff = BACKOFF_START
                    while True:
                        # Built on a worker thread, never on the event loop: a
                        # frame reads the cards and the loads' smaps, which
                        # during a startup held every request to this service
                        # until the load was over (606784: /healthz 3.8 s).
                        frame = await asyncio.to_thread(self._frame)
                        await ws.send(json.dumps(frame))
                        self.sent += 1
                        interval = SERVING_INTERVAL if self._ready() else LOADING_INTERVAL
                        try:
                            await asyncio.wait_for(self._wake.wait(), timeout=interval)
                        except asyncio.TimeoutError:
                            pass
                        self._wake.clear()
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - the push is never the service's problem
                log.warning("status push to %s: %s; retrying in %.0fs", self._url.split("?")[0], e, backoff)
                await asyncio.sleep(backoff)
                backoff = min(BACKOFF_MAX, backoff * 2)
