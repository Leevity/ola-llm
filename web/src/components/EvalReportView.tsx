import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { api, type EvalReport, type SplitScore } from "../lib/api";
import { pct } from "../lib/format";
import { Metric, Section } from "./ui";

export default function EvalReportView({ report }: { report: EvalReport }) {
  const { overall, gate, per_intent, confusion, misclassified, generalization, holdout, holdout_gate, splits } = report;
  const [filter, setFilter] = useState<string>("");
  const [showRaw, setShowRaw] = useState<string | null>(null);

  const intents = useMemo(() => [...per_intent].sort((a, b) => a.accuracy - b.accuracy), [per_intent]);
  const list = filter ? misclassified.filter((m) => m.gt === filter) : misclassified;
  const legacy = (report.split_version ?? 0) === 0;
  const release = report.release_gate;
  const releasePassed = release?.passed === true;
  const releaseFailed = release?.failed ?? [];

  return (
    <div className="space-y-4">
      {legacy && (
        <div className="rounded border border-amber-900/60 bg-amber-950/20 px-3 py-2 text-xs text-amber-300">
          该 run 由旧版本评测：回测用的是全部训练集，没有留出集，指标虚高且不可与新版对比。如需可信指标请重训。
        </div>
      )}

      <div
        className={`rounded border px-3 py-2 text-xs ${
          releasePassed
            ? "border-emerald-900/60 bg-emerald-950/20 text-emerald-300"
            : "border-rose-900/60 bg-rose-950/20 text-rose-300"
        }`}
      >
        <strong>发布门禁 {releasePassed ? "通过" : "未通过"}</strong>
        {" · "}
        {releasePassed
          ? "留出集与泛化集均达标，可发布"
          : release
            ? `阻断原因：${releaseFailed.join("、") || "未提供三段评测报告"}`
            : "旧报告缺少 release_gate，发布接口会拒绝"}
        {" · 只看留出集与泛化集，训练集回测分数不作发布依据"}
        {report.evaluated_segments?.length ? ` · 实际评测：${report.evaluated_segments.join(" + ")}` : ""}
      </div>

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <Metric
          label="回测意图准确率"
          value={pct(overall.intent_accuracy)}
          tone={gate.passed ? "text-emerald-400" : "text-slate-100"}
          hint={`训练集 in-sample · 门槛 ${pct((gate.thresholds?.min_intent_accuracy ?? 0.9) as number, 0)}`}
        />
        <Metric
          label="留出集准确率"
          value={holdout.total > 0 ? pct(holdout.accuracy) : "-"}
          tone={holdout_gate.passed ? "text-emerald-400" : holdout.total > 0 ? "text-rose-400" : ""}
          hint={
            holdout.total > 0
              ? `${holdout.correct}/${holdout.total} · ${holdout_gate.passed ? "留出集达标" : `未达标：${holdout_gate.failed.join("、")}`}`
              : legacy
                ? "旧 run 未做 holdout"
                : "数据集太小，未切出 holdout"
          }
        />
        <Metric
          label="泛化集准确率"
          value={generalization.total > 0 ? pct(generalization.accuracy) : "-"}
          hint={generalization.total > 0 ? `${generalization.correct}/${generalization.total} 条新说法` : "没有 generalization.jsonl"}
        />
        <Metric
          label="参数完全匹配"
          value={pct(overall.param_exact)}
          tone={(overall.param_exact ?? 0) >= (gate.thresholds?.min_param_exact ?? 0.7) ? "text-emerald-400" : "text-amber-400"}
          hint={`解析失败率 ${pct(overall.parse_failure, 2)}`}
        />
      </div>

      <div className="flex flex-wrap gap-3 text-xs text-slate-500">
        <span>train {splits?.train ?? "-"}</span>
        <span>holdout {splits?.holdout ?? "-"}</span>
        <span>generalization {splits?.generalization ?? "-"}</span>
      </div>

      <Section title="逐意图表现（按准确率升序）">
        <div className="space-y-1">
          {intents.map((row) => (
            <button
              key={row.intent}
              onClick={() => setFilter(filter === row.intent ? "" : row.intent)}
              className="flex w-full items-center gap-3 rounded px-1 py-0.5 text-left hover:bg-ink-700"
            >
              <span className={`w-48 shrink-0 truncate font-mono text-xs ${filter === row.intent ? "text-emerald-300" : "text-slate-400"}`}>
                {row.intent}
              </span>
              <span className="h-2 flex-1 overflow-hidden rounded bg-ink-600">
                <span
                  className={`block h-full ${row.accuracy >= 0.9 ? "bg-emerald-500" : row.accuracy >= 0.6 ? "bg-amber-500" : "bg-rose-500"}`}
                  style={{ width: `${Math.max(2, row.accuracy * 100)}%` }}
                />
              </span>
              <span className="w-24 shrink-0 text-right text-xs text-slate-400">
                {row.correct}/{row.total} · {pct(row.accuracy, 0)}
              </span>
            </button>
          ))}
        </div>
      </Section>

      <Section
        title="错例（点击行看模型原始输出）"
        right={filter ? <button className="btn py-0.5 text-xs" onClick={() => setFilter("")}>清除过滤 {filter}</button> : null}
      >
        {list.length === 0 ? (
          <div className="text-sm text-slate-500">没有错例</div>
        ) : (
          <div className="max-h-96 space-y-1 overflow-auto">
            {list.slice(0, 80).map((item, index) => (
              <button
                key={`${item.text}-${index}`}
                onClick={() => setShowRaw(showRaw === `${item.text}-${index}` ? null : `${item.text}-${index}`)}
                className="w-full rounded border border-transparent px-2 py-1.5 text-left hover:border-ink-500 hover:bg-ink-700"
              >
                <div className="flex items-center gap-2 text-sm">
                  <span className="truncate text-slate-200">{item.text}</span>
                </div>
                <div className="mt-0.5 flex items-center gap-2 text-xs">
                  <span className="text-slate-500">应为</span>
                  <span className="font-mono text-emerald-400">{item.gt}</span>
                  <span className="text-slate-500">实际</span>
                  <span className="font-mono text-rose-400">{item.pred ?? "(解析失败)"}</span>
                </div>
                {showRaw === `${item.text}-${index}` && (
                  <pre className="mt-1 whitespace-pre-wrap rounded bg-ink-900 p-2 font-mono text-[11px] text-slate-400">
                    {item.raw || "(空输出)"}
                  </pre>
                )}
              </button>
            ))}
          </div>
        )}
      </Section>

      <div className="grid gap-4 lg:grid-cols-2">
        <Section title="混淆矩阵（仅错判）">
          {confusion.length === 0 ? (
            <div className="text-sm text-slate-500">没有错判</div>
          ) : (
            <table className="w-full">
              <thead>
                <tr>
                  <th className="th">应判</th>
                  <th className="th">误判为</th>
                  <th className="th text-right">次数</th>
                </tr>
              </thead>
              <tbody>
                {[...confusion]
                  .sort((a, b) => b.count - a.count)
                  .map((row, index) => (
                    <tr key={`${row.gt}-${row.pred}-${index}`} className="border-t border-ink-600">
                      <td className="td font-mono text-xs text-emerald-400">{row.gt}</td>
                      <td className="td font-mono text-xs text-rose-400">{row.pred}</td>
                      <td className="td text-right">{row.count}</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          )}
        </Section>

        <Section title={`留出集（${holdout.total} 条）`}>
          <SplitSampleList
            score={holdout}
            emptyHint={legacy ? "该 run 由旧版本评测，没有留出集" : "数据集太小，未切出 holdout"}
          />
        </Section>

        <Section title={`泛化集（${generalization.total} 条）`}>
          <SplitSampleList score={generalization} emptyHint="任务目录下没有 generalization.jsonl" />
        </Section>
      </div>

      <div className="text-right text-xs text-slate-600">
        <Link className="hover:text-slate-400" to="/tasks">
          数据不达标？去任务页补充样本 →
        </Link>
      </div>
    </div>
  );
}

export async function loadEval(runId: string): Promise<EvalReport> {
  return api.get<EvalReport>(`/runs/${runId}/eval`);
}

function SplitSampleList({ score, emptyHint }: { score: SplitScore; emptyHint: string }) {
  if (score.total === 0) return <div className="text-sm text-slate-500">{emptyHint}</div>;
  return (
    <div className="space-y-2">
      <div className="text-2xl font-semibold text-slate-100">{pct(score.accuracy)}</div>
      <div className="text-xs text-slate-500">
        {score.correct}/{score.total} 条判对
      </div>
      {score.samples.length > 0 && (
        <div className="max-h-56 overflow-auto text-xs">
          {score.samples.map((sample, index) => (
            <div key={index} className="border-t border-ink-600 py-1">
              <span className="text-slate-300">{sample.text}</span>
              <span className="ml-2 text-slate-500">
                {sample.gt} → <span className="text-rose-400">{sample.pred ?? "(解析失败)"}</span>
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
