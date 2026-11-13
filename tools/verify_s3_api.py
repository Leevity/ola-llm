"""S3 API 契约冒烟：只用 TestClient，不跑训练、不依赖 GPU。"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MINIMIND_STUDIO_HOME", str(ROOT / ".devhome"))

from fastapi.testclient import TestClient  # noqa: E402

from server.app import create_app  # noqa: E402

FAILED: list[str] = []


def check(name: str, condition: bool, extra: str = "") -> None:
    mark = "ok  " if condition else "FAIL"
    print(f"  {mark} {name} {extra}")
    if not condition:
        FAILED.append(name)


def envelope(response) -> tuple[bool, dict]:
    body = response.json()
    return bool(body.get("ok")), body


def main() -> int:
    app = create_app()
    with TestClient(app) as client:
        print("[系统]")
        ok, body = envelope(client.get("/api/system"))
        check("GET /api/system", ok and body["data"]["version"], body["data"]["home"])
        ok, body = envelope(client.get("/api/env"))
        check("GET /api/env", ok and "groups" in body["data"])
        ok, body = envelope(client.get("/api/healthz"))
        check("GET /api/healthz", ok)

        print("[底座]")
        ok, body = envelope(client.get("/api/models"))
        check("GET /api/models", ok and isinstance(body["data"]["models"], list),
              f"{len(body['data']['models'])} 个")

        print("[任务]")
        ok, body = envelope(client.get("/api/tasks"))
        tasks = body["data"]["tasks"] if ok else []
        check("GET /api/tasks", ok, f"{len(tasks)} 个")
        if tasks:
            task_id = tasks[0]["id"]
            ok, body = envelope(client.get(f"/api/tasks/{task_id}"))
            data = body.get("data") or {}
            check(f"GET /api/tasks/{task_id}", ok and "yaml" in data and "tools" in data)
            ok, body = envelope(client.get(f"/api/tasks/{task_id}/dataset?limit=2"))
            check("GET dataset 分页", ok and len(body["data"]["rows"]) <= 2)
            ok, body = envelope(client.get(f"/api/tasks/{task_id}/review?limit=2"))
            check("GET review 分页", ok and "stats" in body["data"])

        print("[run]")
        ok, body = envelope(client.get("/api/runs"))
        runs = body["data"]["runs"] if ok else []
        check("GET /api/runs", ok, f"{len(runs)} 个")
        if runs:
            run_id = runs[0]["run_id"]
            ok, body = envelope(client.get(f"/api/runs/{run_id}"))
            data = body.get("data") or {}
            check("GET /api/runs/{id}", ok and data["run"]["run_id"] == run_id,
                  f"status={data['run']['status']}")
            ok, body = envelope(client.get(f"/api/runs/{run_id}/log?limit=100"))
            check("GET /api/runs/{id}/log", ok and "text" in body["data"])
            ok, body = envelope(client.get(f"/api/runs/{run_id}/exports"))
            check("GET /api/runs/{id}/exports", ok and len(body["data"]["formats"]) == 4)
            ok, body = envelope(client.get(f"/api/runs/{run_id}/manifest"))
            data = body.get("data") or {}
            check("GET manifest", ok and data["manifest"]["schema"].startswith("minimind-studio"),
                  f"problems={len(data.get('problems') or [])}")
            with client.stream("GET", f"/api/runs/{run_id}/events") as stream:
                check("GET /api/runs/{id}/events (SSE)", stream.status_code == 200,
                      stream.headers.get("content-type", ""))
                first = ""
                for line in stream.iter_lines():
                    if line:
                        first = line
                        break
                check("SSE 首行是 id 或 data", first.startswith(("id:", "data:", ":")), first[:40])

        print("[错误码]")
        r = client.get("/api/runs/does-not-exist-zzz")
        check("404 未知 run", r.status_code == 404 and r.json()["code"] == "NOT_FOUND")
        r = client.post("/api/runs/does-not-exist-zzz/cancel")
        check("409 取消未运行", r.status_code == 409)
        r = client.get("/api/runs")
        check("列表仍可用", r.json()["ok"])
        r = client.get("/api/nope")
        check("未知 API 走 404 而非 SPA", r.status_code in (404, 503))

    print()
    if FAILED:
        print(f"失败 {len(FAILED)} 项: {FAILED}")
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
