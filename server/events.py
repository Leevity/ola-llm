"""SSE 事件总线。

每个 run 一份环形缓冲（最近 2000 条）+ ``events.jsonl`` 追加落盘。``seq`` 单调递增，
客户端带 ``Last-Event-ID`` 重连时从下一条开始补发，因此刷新页面不丢消息。
"""

from __future__ import annotations

import asyncio
import json
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from core import paths

BUFFER = 2000


class EventBus:
    def __init__(self) -> None:
        self._seq: dict[str, int] = defaultdict(int)
        self._buffer: dict[str, deque[dict]] = defaultdict(lambda: deque(maxlen=BUFFER))
        self._subs: dict[str, set[asyncio.Queue]] = defaultdict(set)
        self._lock = asyncio.Lock()

    # -- 写入 -------------------------------------------------------------- #
    def publish(self, run_id: str, event: dict[str, Any]) -> dict:
        self._seq[run_id] += 1
        seq = self._seq[run_id]
        payload = {**event, "seq": seq, "ts": time.time()}
        self._buffer[run_id].append(payload)
        self._append_disk(run_id, payload)
        for queue in list(self._subs.get(run_id, ())):
            try:
                queue.put_nowait(payload)
            except asyncio.QueueFull:
                pass
        return payload

    def publish_threadsafe(self, run_id: str, event: dict[str, Any], loop: asyncio.AbstractEventLoop) -> None:
        """训练线程里发事件：切回事件循环。"""
        loop.call_soon_threadsafe(self.publish, run_id, event)

    def _append_disk(self, run_id: str, payload: dict) -> None:
        try:
            path = paths.run_dir(run_id) / "events.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except OSError:
            pass

    # -- 读取 -------------------------------------------------------------- #
    def history(self, run_id: str, after: int = 0) -> list[dict]:
        if after <= 0:
            return list(self._buffer.get(run_id, ()))
        return [e for e in self._buffer.get(run_id, ()) if e["seq"] > after]

    def seed(self, run_id: str, events: list[dict]) -> None:
        """从 events.jsonl 恢复历史（服务重启后仍能重放）。"""
        if self._buffer.get(run_id):
            return
        buf = self._buffer[run_id]
        for event in events[-BUFFER:]:
            buf.append(event)
            self._seq[run_id] = max(self._seq[run_id], int(event.get("seq", 0)))

    # -- 订阅 -------------------------------------------------------------- #
    def subscribe(self, run_id: str) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=1024)
        self._subs[run_id].add(queue)
        return queue

    def unsubscribe(self, run_id: str, queue: asyncio.Queue) -> None:
        self._subs.get(run_id, set()).discard(queue)


def load_events(run_id: str) -> list[dict]:
    path = paths.run_dir(run_id) / "events.jsonl"
    if not path.exists():
        return []
    out: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out
