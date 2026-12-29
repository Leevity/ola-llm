#!/usr/bin/env python3
"""Compare fine-tuned local Qwen3.5 (0.8B / 2B) against a cloud LLM baseline.

Evaluates both endpoints on the exact same `golden_eval.jsonl` (Pass 1 tool recall,
parameter exact match, parse failure, negative false-positive rate, Pass 2 grounded
synthesis keyword recall, and latency), then writes Markdown + JSON reports with
per-sample error diffs.

Usage examples:
  # 1) Cloud baseline only (verify dataset & benchmark):
  CLOUD_BASE_URL=https://gz3.nbotu.com/v1 CLOUD_API_KEY=sk-... CLOUD_MODEL=deepseek-flash \
    python3 tools/eval_vs_cloud.py --dataset datasets/qwen35/mobile_0.8b/golden_eval.jsonl --cloud-only

  # 2) Local GGUF (via llama-server on :8080) vs Cloud baseline:
  CLOUD_BASE_URL=https://gz3.nbotu.com/v1 CLOUD_API_KEY=sk-... CLOUD_MODEL=deepseek-flash \
    python3 tools/eval_vs_cloud.py \
      --dataset datasets/qwen35/mobile_0.8b/golden_eval.jsonl \
      --local-base-url http://127.0.0.1:8080/v1 --local-model ola-mobile-0.8b
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{[\s\S]*?\})\s*</tool_call>", re.IGNORECASE)


def parse_tool_call(raw: str) -> tuple[str | None, dict[str, Any] | None, bool]:
    """Returns (tool_name, args_dict, parse_failed)."""
    m = TOOL_CALL_RE.search(raw or "")
    if not m:
        if "<tool_call>" in (raw or "").lower():
            return None, None, True
        return None, None, False
    try:
        obj = json.loads(m.group(1))
        if not isinstance(obj, dict):
            return None, None, True
        tool = obj.get("tool") or obj.get("name")
        args = obj.get("args") if "args" in obj else obj.get("arguments", {})
        if not isinstance(tool, str) or not tool.strip() or not isinstance(args, dict):
            return None, None, True
        return tool.strip(), args, False
    except Exception:
        return None, None, True


def call_openai_compat(base_url: str, api_key: str, model: str, messages: list[dict[str, str]], timeout: int = 45) -> tuple[str, int, str | None]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 256,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        ms = int((time.perf_counter() - t0) * 1000)
        content = data["choices"][0]["message"].get("content") or ""
        return content, ms, None
    except Exception as e:
        ms = int((time.perf_counter() - t0) * 1000)
        return "", ms, str(e)


def normalize_args(args: dict[str, Any]) -> dict[str, str]:
    return {str(k).strip().lower(): str(v).strip().lower() for k, v in (args or {}).items() if str(v).strip() != ""}


def evaluate_endpoint(
    label: str,
    base_url: str,
    api_key: str,
    model: str,
    samples: list[dict[str, Any]],
) -> dict[str, Any]:
    p1_total = p1_tool_hit = p1_param_exact = p1_parse_fail = 0
    neg_total = neg_fp = 0
    p2_total = p2_hit = 0
    latencies: list[int] = []
    errors: list[dict[str, Any]] = []

    for idx, row in enumerate(samples):
        msgs = row["messages"][:2]  # system + user
        meta = row.get("meta", {})
        kind = meta.get("kind", "pass1_tool")
        raw, ms, err = call_openai_compat(base_url, api_key, model, msgs)
        latencies.append(ms)

        if err:
            errors.append({"idx": idx, "kind": kind, "user": msgs[1]["content"], "error": err})
            if kind == "pass1_tool":
                p1_total += 1
                p1_parse_fail += 1
            elif kind == "pass2_synth":
                p2_total += 1
            else:
                neg_total += 1
            continue

        pred_tool, pred_args, parse_failed = parse_tool_call(raw)

        if kind == "pass1_tool":
            p1_total += 1
            exp_tool = meta.get("expected_tool")
            exp_args = meta.get("expected_args") or {}
            if parse_failed:
                p1_parse_fail += 1
            tool_ok = (pred_tool == exp_tool)
            param_ok = tool_ok and (normalize_args(pred_args or {}) == normalize_args(exp_args))
            if tool_ok:
                p1_tool_hit += 1
            if param_ok:
                p1_param_exact += 1
            if not param_ok:
                errors.append({
                    "idx": idx,
                    "kind": kind,
                    "user": msgs[1]["content"],
                    "expected": {"tool": exp_tool, "args": exp_args},
                    "predicted": {"tool": pred_tool, "args": pred_args, "raw": raw[:240]},
                })
        elif kind == "pass2_synth":
            p2_total += 1
            kws = meta.get("expected_keywords") or []
            lower_raw = raw.lower()
            no_tool_leak = "<tool_call>" not in lower_raw
            kw_ok = no_tool_leak and all(k.lower() in lower_raw for k in kws)
            if kw_ok:
                p2_hit += 1
            else:
                errors.append({
                    "idx": idx,
                    "kind": kind,
                    "user": msgs[1]["content"][:120],
                    "expected_keywords": kws,
                    "predicted_raw": raw[:240],
                })
        else:
            neg_total += 1
            if pred_tool is not None or parse_failed:
                neg_fp += 1
                errors.append({
                    "idx": idx,
                    "kind": kind,
                    "user": msgs[1]["content"],
                    "expected": "no_tool_call",
                    "predicted_raw": raw[:240],
                })

    def pct(n: int, d: int) -> float:
        return round(100.0 * n / d, 2) if d > 0 else 0.0

    return {
        "label": label,
        "model": model,
        "total_samples": len(samples),
        "metrics": {
            "pass1_tool_recall_pct": pct(p1_tool_hit, p1_total),
            "pass1_param_exact_pct": pct(p1_param_exact, p1_total),
            "pass1_parse_fail_pct": pct(p1_parse_fail, p1_total),
            "pass2_synth_hit_pct": pct(p2_hit, p2_total),
            "negative_false_positive_pct": pct(neg_fp, neg_total),
            "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
        },
        "counts": {"pass1": p1_total, "pass2": p2_total, "negative": neg_total, "errors": len(errors)},
        "errors": errors,
    }


def render_markdown(results: list[dict[str, Any]], dataset_path: str) -> str:
    lines = [
        f"# Ola Butler Eval vs Cloud Report",
        "",
        f"- Dataset: `{dataset_path}`",
        "",
        "| Model | Pass1 Tool Recall | Pass1 Param Exact | Parse Fail | Pass2 Synth Hit | Neg False Positive | Avg Latency |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        m = r["metrics"]
        lines.append(
            f"| {r['label']} (`{r['model']}`) | {m['pass1_tool_recall_pct']}% | {m['pass1_param_exact_pct']}% | "
            f"{m['pass1_parse_fail_pct']}% | {m['pass2_synth_hit_pct']}% | {m['negative_false_positive_pct']}% | {m['avg_latency_ms']} ms |"
        )
    for r in results:
        lines.append("")
        lines.append(f"## {r['label']} Errors ({len(r['errors'])})")
        for e in r["errors"][:25]:
            lines.append(f"- `#{e['idx']}` [{e['kind']}] `{e.get('user', '')}` -> `{json.dumps(e, ensure_ascii=False)}`")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="Path to golden_eval.jsonl")
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on number of samples")
    ap.add_argument("--cloud-only", action="store_true")
    ap.add_argument("--cloud-base-url", default=os.environ.get("CLOUD_BASE_URL", ""))
    ap.add_argument("--cloud-api-key", default=os.environ.get("CLOUD_API_KEY", ""))
    ap.add_argument("--cloud-model", default=os.environ.get("CLOUD_MODEL", "deepseek-flash"))
    ap.add_argument("--local-base-url", default=os.environ.get("LOCAL_BASE_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--local-api-key", default=os.environ.get("LOCAL_API_KEY", ""))
    ap.add_argument("--local-model", default=os.environ.get("LOCAL_MODEL", "local-gguf"))
    ap.add_argument("--out-prefix", default="eval_vs_cloud_report")
    args = ap.parse_args()

    samples = [json.loads(line) for line in Path(args.dataset).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit > 0:
        samples = samples[: args.limit]

    results: list[dict[str, Any]] = []
    if args.cloud_base_url:
        results.append(evaluate_endpoint("Cloud Baseline", args.cloud_base_url, args.cloud_api_key, args.cloud_model, samples))
    if not args.cloud_only:
        results.append(evaluate_endpoint("Local Fine-Tuned", args.local_base_url, args.local_api_key, args.local_model, samples))

    md = render_markdown(results, args.dataset)
    Path(f"{args.out_prefix}.md").write_text(md, encoding="utf-8")
    Path(f"{args.out_prefix}.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
