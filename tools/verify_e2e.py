"""端到端 HTTP 冒烟：起在 8741 的服务上验证 建 run / 幂等排队 / SSE / 取消 / 导出 / manifest。"""

from __future__ import annotations

import sys
import time

import httpx

BASE = "http://127.0.0.1:8741/api"
FAILED: list[str] = []


def check(name: str, ok: bool, extra: str = "") -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {name} {extra}")
    if not ok:
        FAILED.append(name)


def main() -> int:
    with httpx.Client(timeout=120) as client:
        print("[SSE 历史回放]")
        runs = client.get(f"{BASE}/runs").json()["data"]["runs"]
        done = next((r for r in runs if r["status"] == "done"), None)
        if done:
            with client.stream("GET", f"{BASE}/runs/{done['run_id']}/events", timeout=30) as stream:
                check("SSE 200", stream.status_code == 200)
                ids, datas = [], []
                for line in stream.iter_lines():
                    if line.startswith("id:"):
                        ids.append(int(line.split(":", 1)[1].strip()))
                    elif line.startswith("data:"):
                        datas.append(line)
                    if len(datas) >= 5:
                        break
                check("历史事件可补发", len(datas) > 0, f"{len(datas)} 条")
                check("事件带 id", len(ids) > 0, str(ids[:3]))

            first_seq = ids[0] if ids else 0
            # 带 Last-Event-ID 重新订阅：不应重复推同一 seq
            with client.stream(
                "GET",
                f"{BASE}/runs/{done['run_id']}/events",
                headers={"Last-Event-ID": str(first_seq)},
                timeout=30,
            ) as stream:
                for line in stream.iter_lines():
                    if line.startswith("id:"):
                        follow = int(line.split(":", 1)[1].strip())
                        check("Last-Event-ID 之后不重发", follow > first_seq, f"{first_seq} → {follow}")
                        break

        print("[创建 / 幂等复用与排队]")
        body = {"taskId": "ola-intent-router", "hyperparams": {"epochs": 1, "max_seq_len": 2900, "seed": 12345}}
        created = client.post(f"{BASE}/runs", json=body)
        check("创建 run", created.status_code == 200, created.text[:120])
        if created.status_code != 200:
            return 1
        run_id = created.json()["data"]["runId"]
        reused = created.json()["data"].get("reused")

        second = client.post(f"{BASE}/runs", json={**body, "hyperparams": {**body["hyperparams"], "seed": 54321}})
        if reused:
            # 第一条命中了已有 done run；换 seed 指纹就变了，应能再开一条而不是撞 409
            check("复用后换 seed 可开新 run", second.status_code == 200, str(second.status_code))
            if second.status_code == 200:
                extra = second.json()["data"]
                if extra.get("runId") and not extra.get("reused"):
                    # 别把这条测试 run 留在后台烧卡
                    client.post(f"{BASE}/runs/{extra['runId']}/cancel")
                    for _ in range(40):
                        state = client.get(f"{BASE}/runs/{extra['runId']}").json()["data"]["run"]
                        if state["status"] in {"cancelled", "failed", "done"}:
                            break
                        time.sleep(1)
                    check("测试 run 已清理", state["status"] in {"cancelled", "failed", "done"}, state["status"])
        else:
            # 服务端改成「指纹幂等复用 + 单 GPU 排队」后，重复提交不再返回 409
            check("重复提交不返回 409", second.status_code == 200, str(second.status_code))
            detail = second.json().get("data", {})
            check(
                "重复提交被复用或排队",
                bool(detail.get("reused") or detail.get("queued") or detail.get("runId")),
                str(detail)[:160],
            )
            if detail.get("runId") and not detail.get("reused"):
                client.post(f"{BASE}/runs/{detail['runId']}/cancel")

        print("[SSE 实时]")
        seen = set()
        deadline = time.time() + 90
        with client.stream("GET", f"{BASE}/runs/{run_id}/events", timeout=120) as stream:
            for line in stream.iter_lines():
                if not line.startswith("data:"):
                    continue
                import json

                event = json.loads(line[5:].strip())
                seen.add(event.get("t"))
                if event.get("t") in {"done", "error"} or time.time() > deadline:
                    break
        check("收到 stage 事件", "stage" in seen, str(sorted(seen))[:120])

        print("[取消]")
        state = client.get(f"{BASE}/runs/{run_id}").json()["data"]["run"]
        if state["status"] in {"preparing", "training", "evaluating", "queued"}:
            cancel = client.post(f"{BASE}/runs/{run_id}/cancel")
            check("取消请求被接受", cancel.status_code == 200, cancel.text[:100])
            for _ in range(40):
                state = client.get(f"{BASE}/runs/{run_id}").json()["data"]["run"]
                if state["status"] in {"cancelled", "failed", "done"}:
                    break
                time.sleep(1)
            check("状态落到终态", state["status"] in {"cancelled", "failed", "done"}, state["status"])
        else:
            check("run 已结束，无需取消", True, state["status"])

        print("[导出 / manifest]")
        exports = client.get(f"{BASE}/runs/{done['run_id']}/exports").json()["data"]
        check("返回四种格式", len(exports["formats"]) == 4)
        manifest = client.get(f"{BASE}/runs/{done['run_id']}/manifest").json()["data"]
        check("manifest 有 schema", manifest["manifest"]["schema"].startswith("minimind-studio"))
        check("manifest 校验通过", manifest["problems"] == [], str(manifest["problems"])[:120])
        archive = client.post(f"{BASE}/runs/{done['run_id']}/archive")
        check("打包 zip", archive.status_code == 200, archive.text[:120])

        print("[错误码]")
        check("409 取消未运行的 run", client.post(f"{BASE}/runs/{run_id}/cancel").status_code == 409)
        check("422 发布缺 token", client.post(
            f"{BASE}/runs/{done['run_id']}/publish",
            json={"target": "huggingface", "repo": "me/x", "tokenEnv": "NO_SUCH_TOKEN"},
        ).status_code in (400, 422))
        check("服务仍然健康", client.get(f"{BASE}/healthz").status_code == 200)

    print()
    if FAILED:
        print(f"失败 {len(FAILED)} 项: {FAILED}")
        return 1
    print("端到端 HTTP 全链路通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
