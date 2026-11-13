import { useMemo, useState } from "react";
import type { HealthReport } from "../lib/api";
import { LevelBadge } from "./ui";

const ORDER = { block: 0, warn: 1, pass: 2 } as const;

/**
 * 体检报告：每条检查都能落到「为什么阻断、怎么修」，block 项直接给出可复制的修复动作。
 */
export default function HealthReportView({
  health,
  onApplySeqLen,
  onApplyMinSamples,
}: {
  health: HealthReport;
  onApplySeqLen?: (value: number) => void;
  onApplyMinSamples?: (value: number) => void;
}) {
  const [showPass, setShowPass] = useState(false);
  const checks = useMemo(
    () => [...health.checks].sort((a, b) => ORDER[a.level] - ORDER[b.level]),
    [health.checks],
  );
  const visible = showPass ? checks : checks.filter((c) => c.level !== "pass");
  const counts = { block: 0, warn: 0, pass: 0 };
  for (const check of checks) counts[check.level] += 1;

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-3 text-sm">
        <LevelBadge level={health.verdict} />
        <span className="text-slate-500">
          {health.dataset_rows} 条样本 · 最长 {health.tokens_max} tokens · 当前 max_seq_len {health.max_seq_len}
        </span>
        <span className="text-slate-600">
          阻断 {counts.block} · 警告 {counts.warn} · 通过 {counts.pass}
        </span>
        <button className="btn ml-auto py-0.5 text-xs" onClick={() => setShowPass(!showPass)}>
          {showPass ? "只看问题" : "显示通过项"}
        </button>
      </div>

      {health.verdict === "block" && (
        <div className="rounded border border-rose-800 bg-rose-950/30 px-3 py-2 text-sm text-rose-300">
          体检未通过：<span className="font-mono">POST /api/runs</span> 会返回 422 且不创建 run。先修掉下面的阻断项。
        </div>
      )}

      <div className="space-y-2">
        {visible.length === 0 && <div className="text-sm text-slate-500">没有需要处理的问题。</div>}
        {visible.map((check) => (
          <div
            key={check.id}
            className={`rounded border px-3 py-2 ${
              check.level === "block"
                ? "border-rose-900/70 bg-rose-950/20"
                : check.level === "warn"
                  ? "border-amber-900/60 bg-amber-950/10"
                  : "border-ink-500"
            }`}
          >
            <div className="flex flex-wrap items-center gap-2">
              <LevelBadge level={check.level} />
              <span className="font-mono text-xs text-slate-400">{check.id}</span>
              <span className="text-sm text-slate-200">{check.message}</span>
            </div>

            {check.id === "length.budget" && health.suggested_max_seq_len > 0 && (
              <div className="mt-2 flex items-center gap-2 text-xs text-slate-400">
                <span>
                  建议 max_seq_len <span className="font-mono text-emerald-300">{health.suggested_max_seq_len}</span>
                  （当前 {health.max_seq_len}，最短需要 {health.required_len}）
                </span>
                {onApplySeqLen && (
                  <button className="btn py-0.5 text-xs" onClick={() => onApplySeqLen(health.suggested_max_seq_len)}>
                    应用建议
                  </button>
                )}
              </div>
            )}

            {check.id === "length.target" && (
              <div className="mt-2 text-xs text-slate-400">
                训练时 assistant 目标被整段截掉，loss 不会下降。把 max_seq_len 提到{" "}
                <span className="font-mono text-emerald-300">{health.suggested_max_seq_len}</span> 或缩短 system/tools 描述。
              </div>
            )}

            {check.id === "coverage.params" && (
              <div className="mt-2 space-y-1 text-xs text-slate-400">
                <div>
                  带齐参数的样本占比 {(Number(check.detail?.ratio ?? 0) * 100).toFixed(1)}%，评测的 param_exact 会直接反映它。
                </div>
                {Array.isArray(check.detail?.worst) && (check.detail!.worst as any[]).length > 0 && (
                  <div className="flex flex-wrap gap-1">
                    {(check.detail!.worst as any[]).slice(0, 8).map((row) => (
                      <span key={row.intent} className="rounded bg-ink-700 px-1.5 py-0.5 font-mono text-[11px]">
                        {row.intent} {row.complete}/{row.needed}
                      </span>
                    ))}
                  </div>
                )}
                <div className="text-slate-500">用「LLM 合成 + 审核」给这些意图补带参数的样本。</div>
              </div>
            )}

            {check.id === "coverage.intent" && onApplyMinSamples && (
              <div className="mt-2 flex items-center gap-2 text-xs text-slate-400">
                {(() => {
                  const detail = check.detail || {};
                  const thin = (detail.thin || {}) as Record<string, number>;
                  const missing = (detail.missing || []) as string[];
                  const entries = Object.entries(thin).slice(0, 4).map(([name, count]) => `${name}(${count})`);
                  const text = missing.length
                    ? `没有样本：${missing.slice(0, 6).join("、")}`
                    : entries.length
                      ? `样本最少：${entries.join("、")}`
                      : "";
                  return text ? <span>{text}</span> : null;
                })()}
                <button className="btn py-0.5 text-xs" onClick={() => onApplyMinSamples(1)}>
                  降低门槛
                </button>
              </div>
            )}

            {check.id === "conflict.duplicate" && Array.isArray(check.samples) && check.samples.length > 0 && (
              <div className="mt-2 max-h-40 space-y-1 overflow-auto text-xs">
                {check.samples.slice(0, 6).map((sample, index) => (
                  <div key={index} className="rounded bg-ink-900 px-2 py-1">
                    <div className="truncate text-slate-300">{sample.text}</div>
                    <div className="font-mono text-[11px] text-slate-500">
                      同句 {Array.isArray(sample.labels) ? sample.labels.join(" | ") : ""}
                    </div>
                  </div>
                ))}
              </div>
            )}

            {check.fix && <div className="mt-1 text-xs text-slate-500">建议：{check.fix}</div>}
          </div>
        ))}
      </div>
    </div>
  );
}
