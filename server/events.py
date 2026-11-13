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
        """返回 ``seq > after`` 的事件；内存环形缓冲被截断时自动从磁盘补齐缺口。

        旧实现只在「缓冲里一条都没有」时才读磁盘，若断点落在被淘汰的 2000 条之前，
        会静默漏掉中间所有事件 —— 长训练重连时日志会缺一大段。
        """
        buf = list(self._buffer.get(run_id, ()))
        if after <= 0:
            return buf
        head_seq = int(buf[0].get("seq", 0)) if buf else None
        if head_seq is not None and head_seq <= after + 1:
            return [e for e in buf if int(e.get("seq", 0)) > after]

        merged: dict[int, dict] = {}
        for event in load_events(run_id):
            seq = int(event.get("seq", 0))
            if seq > after:
                merged[seq] = event
        for event in buf:
            seq = int(event.get("seq", 0))
            if seq > after:
                merged[seq] = event
        return [merged[key] for key in sorted(merged)]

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
