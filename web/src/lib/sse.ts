import { getToken } from "./api";
import type { StreamEvent } from "./api";

export interface StreamHandlers {
  onEvent: (event: StreamEvent) => void;
  onState?: (state: "connecting" | "open" | "closed" | "error") => void;
  onRaw?: (line: string) => void;
}

/**
 * SSE 订阅：断线自动重连，用 ``Last-Event-ID`` 续传，因此刷新页面也不丢事件。
 */
export function subscribeRun(runId: string, handlers: StreamHandlers, afterSeq = 0): () => void {
  let closed = false;
  let lastSeq = afterSeq;
  let controller: AbortController | null = null;
  let retry = 0;

  const connect = async () => {
    if (closed) return;
    controller = new AbortController();
    handlers.onState?.("connecting");
    try {
      const headers: Record<string, string> = { Accept: "text/event-stream" };
      if (lastSeq > 0) headers["Last-Event-ID"] = String(lastSeq);
      const token = getToken();
      if (token) headers["Authorization"] = `Bearer ${token}`;

      const response = await fetch(`/api/runs/${runId}/events`, {
        headers,
        signal: controller.signal,
        cache: "no-store",
      });
      if (!response.ok || !response.body) {
        throw new Error(`SSE ${response.status}`);
      }
      handlers.onState?.("open");
      retry = 0;

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      while (!closed) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let index = buffer.indexOf("\n\n");
        while (index >= 0) {
          const chunk = buffer.slice(0, index);
          buffer = buffer.slice(index + 2);
          index = buffer.indexOf("\n\n");
          if (chunk.startsWith(":")) continue;
          let data = "";
          for (const line of chunk.split("\n")) {
            if (line.startsWith("id:")) lastSeq = Math.max(lastSeq, Number(line.slice(3).trim()) || 0);
            else if (line.startsWith("data:")) data += line.slice(5).trim();
          }
          if (!data) continue;
          try {
            const event = JSON.parse(data) as StreamEvent;
            if (event.seq) lastSeq = Math.max(lastSeq, event.seq);
            if (event.t === "end") {
              handlers.onEvent(event);
              handlers.onState?.("closed");
              return;
            }
            handlers.onEvent(event);
          } catch {
            handlers.onRaw?.(data);
          }
        }
      }
      if (!closed) scheduleReconnect();
    } catch (error) {
      if (closed) return;
      handlers.onState?.("error");
      scheduleReconnect();
    }
  };

  const scheduleReconnect = () => {
    retry += 1;
    const delay = Math.min(8000, 500 * 2 ** Math.min(retry, 4));
    window.setTimeout(() => {
      if (!closed) void connect();
    }, delay);
  };

  void connect();

  return () => {
    closed = true;
    controller?.abort();
    handlers.onState?.("closed");
  };
}
