import { useCallback, useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { api, type CompareResult, type RunListItem } from "../lib/api";
import { pct, when } from "../lib/format";
import { useApp } from "../store";
import { Empty, Loading, Section } from "../components/ui";

const METRIC_LABEL: Record<string, string> = {
  intent_accuracy: "意图准确率",
  param_exact: "参数完全匹配",
  parse_failure: "解析失败率",
};

/** 差值着色：解析失败率越低越好，其余越高越好。 */
function deltaTone(key: string, delta: number | null): string {
  if (delta === null || Math.abs(delta) < 1e-6) return "text-slate-500";
  const better = key === "parse_failure" ? delta < 0 : delta > 0;
  return better ? "text-emerald-400" : "text-rose-400";
}

function sign(value: number | null, digits = 1): string {
  if (value === null || value === undefined) return "-";
  const pctText = (value * 100).toFixed(digits);
  return value > 0 ? `+${pctText}%` : `${pctText}%`;
}

export default function ComparePage() {
  const [params, setParams] = useSearchParams();
  const notify = useApp((s) => s.notify);
  const [runs, setRuns] = useState<RunListItem[]>([]);
  const [result, setResult] = useState<CompareResult | null>(null);
  const [loading, setLoading] = useState(false);
  const a = params.get("a") || "";
  const b = params.get("b") || "";

  useEffect(() => {
    void api
      .get<{ runs: RunListItem[] }>("/runs?status=done&limit=200")
      .then((data) => setRuns(data.runs))
      .catch((error) => notify("error", (error as Error).message));
  }, [notify]);

  const load = useCallback(async () => {
    if (!a || !b) {
      setResult(null);
      return;
    }
    setLoading(true);
    try {
      setResult(await api.get<CompareResult>(`/runs/compare?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`));
    } catch (error) {
      notify("error", (error as Error).message);
      setResult(null);
    } finally {
      setLoading(false);
    }
  }, [a, b, notify]);

  useEffect(() => {
    void load();
  }, [load]);

  const pick = (key: "a" | "b", value: string) => {
    const next = new URLSearchParams(params);
    if (value) next.set(key, value);
    else next.delete(key);
    setParams(next, { replace: true });
  };

  return (
    <div className="space-y-4">
      <header className="flex flex-wrap items-end justify-between gap-2">
        <div>
          <h1 className="text-lg font-semibold text-slate-100">run 对比</h1>
          <p className="text-xs text-slate-500">
            指标之外必须看训练条件：数据集、底座、超参、契约任一不同，数字差异就不该归因于模型。
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <select className="input w-56 text-xs" value={a} onChange={(event) => pick("a", event.target.value)}>
            <option value="">选择 A（基准）</option>
            {runs.map((run) => (
              <option key={run.run_id} value={run.run_id}>
                {run.run_id} · {run.task_id} · {pct(run.intent_accuracy)}
              </option>
            ))}
          </select>
          <select className="input w-56 text-xs" value={b} onChange={(event) => pick("b", event.target.value)}>
            <option value="">选择 B（新版）</option>
            {runs.map((run) => (
              <option key={run.run_id} value={run.run_id}>
                {run.run_id} · {run.task_id} · {pct(run.intent_accuracy)}
              </option>
            ))}
          </select>
          <Link to="/runs" className="btn">
            返回列表
          </Link>
        </div>
      </header>

      {!a || !b ? (
        <Empty title="选择两条已完成的 run" hint="列表里只显示 done 的 run；也可以从训练列表勾选两条进入这里。" />
      ) : loading && !result ? (
        <Loading text="对比中…" />
      ) : !result ? (
        <Empty title="没有对比结果" hint="检查两条 run 是否存在，以及服务端是否已重启到最新版本。" />
      ) : (
        <>
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className={`badge ${result.comparable ? "bg-emerald-600/20 text-emerald-300" : "bg-amber-600/20 text-amber-300"}`}>
              {result.comparable ? "训练条件一致，指标可比" : `训练条件有 ${result.envDiff.length} 处不同`}
            </span>
            {result.a.splitVersion === 0 && <span className="badge bg-amber-600/20 text-amber-300">A 是旧版评测</span>}
            {result.b.splitVersion === 0 && <span className="badge bg-amber-600/20 text-amber-300">B 是旧版评测</span>}
          </div>

          {result.envDiff.length > 0 && (
            <Section title="训练条件差异">
              <table className="w-full">
                <thead>
                  <tr>
                    <th className="th">字段</th>
                    <th className="th">A</th>
                    <th className="th">B</th>
                  </tr>
                </thead>
                <tbody>
                  {result.envDiff.map((diff) => (
                    <tr key={diff.field} className="border-t border-ink-600">
                      <td className="td font-mono text-xs text-slate-400">{diff.field}</td>
                      <td className="td font-mono text-xs text-slate-300">{String(diff.a)}</td>
                      <td className="td font-mono text-xs text-amber-300">{String(diff.b)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Section>
          )}

          <Section title="指标（Δ = B − A）">
            <table className="w-full">
              <thead>
                <tr>
                  <th className="th">指标</th>
                  <th className="th text-right">A</th>
                  <th className="th text-right">B</th>
                  <th className="th text-right">Δ</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(result.metrics).map(([key, row]) => (
                  <tr key={key} className="border-t border-ink-600">
                    <td className="td text-slate-300">{METRIC_LABEL[key] || key}</td>
                    <td className="td text-right font-mono text-xs text-slate-300">{pct(row.a)}</td>
                    <td className="td text-right font-mono text-xs text-slate-300">{pct(row.b)}</td>
                    <td className={`td text-right font-mono text-xs ${deltaTone(key, row.delta)}`}>{sign(row.delta)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="mt-3 grid gap-2 text-xs text-slate-500 sm:grid-cols-3">
              <SplitLine label="holdout" a={result.splits.holdout.a} b={result.splits.holdout.b} />
              <SplitLine label="泛化集" a={result.splits.generalization.a} b={result.splits.generalization.b} />
              <div>
                门禁 A {result.a.gate.passed ? "通过" : "未通过"} · B {result.b.gate.passed ? "通过" : "未通过"}
                <span className="ml-1 text-slate-600">
                  （holdout A {result.a.holdoutGate.passed ? "通过" : "未通过"} / B {result.b.holdoutGate.passed ? "通过" : "未通过"}）
                </span>
              </div>
            </div>
          </Section>

          <div className="grid gap-4 lg:grid-cols-2">
            <Section title="逐意图（按 Δ 升序，负数=退步）">
              <div className="max-h-96 overflow-auto">
                <table className="w-full">
                  <thead>
                    <tr>
                      <th className="th">意图</th>
                      <th className="th text-right">A</th>
                      <th className="th text-right">B</th>
                      <th className="th text-right">Δ</th>
                    </tr>
                  </thead>
                  <tbody>
                    {[...result.perIntent]
                      .sort((x, y) => (x.delta ?? 0) - (y.delta ?? 0))
                      .map((row) => (
                        <tr key={row.intent} className="border-t border-ink-600">
                          <td className="td font-mono text-xs text-slate-300">{row.intent}</td>
                          <td className="td text-right font-mono text-xs text-slate-400">
                            {row.a ? `${pct(row.a.accuracy)} (${row.a.correct}/${row.a.total})` : "-"}
                          </td>
                          <td className="td text-right font-mono text-xs text-slate-200">
                            {row.b ? `${pct(row.b.accuracy)} (${row.b.correct}/${row.b.total})` : "-"}
                          </td>
                          <td className={`td text-right font-mono text-xs ${deltaTone("intent_accuracy", row.delta)}`}>
                            {sign(row.delta)}
                          </td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>
            </Section>

            <Section title="混淆（Δ 为次数变化）">
              {result.confusion.length === 0 ? (
                <div className="text-sm text-slate-500">两边都没有错判</div>
              ) : (
                <div className="max-h-96 overflow-auto">
                  <table className="w-full">
                    <thead>
                      <tr>
                        <th className="th">误判</th>
                        <th className="th text-right">A</th>
                        <th className="th text-right">B</th>
                        <th className="th text-right">Δ</th>
                      </tr>
                    </thead>
                    <tbody>
                      {result.confusion.map((row) => (
                        <tr key={row.pair} className="border-t border-ink-600">
                          <td className="td font-mono text-[11px] text-slate-300">{row.pair}</td>
                          <td className="td text-right text-xs text-slate-400">{row.a}</td>
                          <td className="td text-right text-xs text-slate-200">{row.b}</td>
                          <td className={`td text-right text-xs ${row.delta < 0 ? "text-emerald-400" : row.delta > 0 ? "text-rose-400" : "text-slate-500"}`}>
                            {row.delta > 0 ? `+${row.delta}` : row.delta}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </Section>
          </div>

          <div className="flex gap-4 text-xs text-slate-600">
            <Link className="hover:text-slate-400" to={`/runs/${result.a.runId}`}>
              A {result.a.runId} · {when(result.a.createdAt)}
            </Link>
            <Link className="hover:text-slate-400" to={`/runs/${result.b.runId}`}>
              B {result.b.runId} · {when(result.b.createdAt)}
            </Link>
          </div>
        </>
      )}
    </div>
  );
}

function SplitLine({ label, a, b }: { label: string; a: { total: number; accuracy: number }; b: { total: number; accuracy: number } }) {
  return (
    <div>
      {label} A {a.total ? pct(a.accuracy) : "-"}（{a.total} 条）· B {b.total ? pct(b.accuracy) : "-"}（{b.total} 条）
    </div>
  );
}
