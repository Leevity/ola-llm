import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  api,
  type EvalReport,
  type HealthReport,
  type InferResult,
  type MistakeSummary,
  type RunSpec,
  type StreamEvent,
} from "../lib/api";
import { subscribeRun } from "../lib/sse";
import { duration, pct, STATUS_LABEL, when } from "../lib/format";
import { useApp } from "../store";
import { Badge, Empty, Loading, Metric, Section, StatusBadge } from "../components/ui";
import EvalReportView from "../components/EvalReportView";
import HealthReportView from "../components/HealthReportView";

interface RunDetail {
  run: RunSpec;
  health: HealthReport | null;
  eval: EvalReport | null;
  artifacts: Array<{ path: string; label: string; bytes: number; isDir: boolean }>;
  logSize: number;
}

type Tab = "live" | "eval" | "playground" | "health" | "files";

const STAGES = ["preparing", "training", "evaluating", "done"] as const;

export default function RunDetailPage() {
  const { runId = "" } = useParams();
  const navigate = useNavigate();
  const notify = useApp((s) => s.notify);
  const refresh = useApp((s) => s.refresh);

  const [detail, setDetail] = useState<RunDetail | null>(null);
  const [tab, setTab] = useState<Tab>("live");
  const [stage, setStage] = useState<string>("");
  const [steps, setSteps] = useState<Array<{ step: number; loss: number; lr: number; vram: number }>>([]);
  const [epochs, setEpochs] = useState<Array<{ epoch: number; loss: number }>>([]);
  const [progress, setProgress] = useState<{ step: number; total: number; eta: number }>({ step: 0, total: 0, eta: 0 });
  const [logs, setLogs] = useState<string[]>([]);
  const [connection, setConnection] = useState<"connecting" | "open" | "closed" | "error">("connecting");
  const [busy, setBusy] = useState<string | null>(null);
  const logRef = useRef<HTMLDivElement | null>(null);
  const autoScroll = useRef(true);

  const load = useCallback(async () => {
    try {
      const data = await api.get<RunDetail>(`/runs/${runId}`);
      setDetail(data);
      setStage(data.run.status);
    } catch (error) {
      notify("error", (error as Error).message);
    }
  }, [runId, notify]);

  useEffect(() => {
    void load();
  }, [load]);

  // 首次加载历史日志，之后靠 SSE 追加
  useEffect(() => {
    void api
      .get<{ text: string }>(`/runs/${runId}/log?limit=400000`)
      .then((data) => setLogs(data.text.split("\n").filter(Boolean).slice(-800)))
      .catch(() => undefined);
  }, [runId]);

  useEffect(() => {
    const stop = subscribeRun(
      runId,
      {
        onState: setConnection,
        onEvent: (event: StreamEvent) => handleEvent(event),
        onRaw: (line) => pushLog(line),
      },
    );
    return stop;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [runId]);

  const handleEvent = useCallback(
    (event: StreamEvent) => {
      if (event.scope && event.scope !== "run" && event.scope !== undefined) {
        if (event.t === "done") pushLog(`[${event.scope}] 完成`);
        if (event.t === "error") pushLog(`[${event.scope}] 失败：${event.message}`);
        if (event.t === "log" && event.line) pushLog(event.line);
        return;
      }
      switch (event.t) {
        case "stage":
          if (event.stage) setStage(event.stage);
          if (event.stage && ["done", "failed", "cancelled"].includes(event.stage)) {
            void load();
            void refresh();
          }
          // 换阶段（训练 → 评测）时分母会变，必须清零重算，否则残留上一步的步数
          setProgress({ step: 0, total: Number(event.total_steps ?? 0), eta: 0 });
          break;
        case "step":
          if (event.step) {
            setSteps((prev) => {
              if (prev.length && prev[prev.length - 1].step === event.step) return prev;
              const next = [...prev, {
                step: event.step!,
                loss: Number(event.loss ?? 0),
                lr: Number(event.lr ?? 0),
                vram: Number(event.gpu_mem_mb ?? 0),
              }];
              return next.length > 3000 ? next.slice(next.length - 3000) : next;
            });
            setProgress({
              step: Number(event.step),
              total: Number(event.total_steps ?? progress.total),
              eta: Number(event.eta_s ?? 0),
            });
          }
          break;
        case "epoch":
          if (event.epoch) {
            setEpochs((prev) => [...prev, { epoch: Number(event.epoch), loss: Number(event.loss ?? 0) }]);
          }
          break;
        case "eval_step":
          setProgress({ step: Number(event.step ?? 0), total: Number(event.total_steps ?? 0), eta: 0 });
          break;
        case "log":
          if (event.line) pushLog(event.line);
          break;
        case "warn":
          pushLog(`[warn] ${event.message || event.id || ""}`);
          notify("info", String(event.message || ""));
          break;
        case "error":
          pushLog(`[error] ${event.message || ""}`);
          void load();
          break;
        case "done":
          pushLog("[done] 训练与评测完成");
          void load();
          void refresh();
          break;
        case "end":
          void load();
          break;
        default:
          break;
      }
    },
    [load, notify, progress.total, refresh],
  );

  const pushLog = (line: string) => {
    setLogs((prev) => {
      const next = [...prev, line];
      return next.length > 1200 ? next.slice(next.length - 1200) : next;
    });
  };

  useEffect(() => {
    if (autoScroll.current && logRef.current) {
      logRef.current.scrollTop = logRef.current.scrollHeight;
    }
  }, [logs]);

  const cancel = async () => {
    setBusy("cancel");
    try {
      await api.post(`/runs/${runId}/cancel`);
      notify("info", "已发送取消请求（会杀掉训练进程树）");
      await load();
    } catch (error) {
      notify("error", (error as Error).message);
    } finally {
      setBusy(null);
    }
  };

  const resume = async () => {
    setBusy("resume");
    try {
      await api.post(`/runs/${runId}/resume`, { fromResume: true });
      notify("success", "已从检查点续训");
      await load();
    } catch (error) {
      notify("error", (error as Error).message);
    } finally {
      setBusy(null);
    }
  };

  const remove = async () => {
    if (!window.confirm("删除该 run？权重、评测与日志会一起删除。")) return;
    try {
      await api.del(`/runs/${runId}`);
      notify("success", "已删除");
      navigate("/runs");
    } catch (error) {
      notify("error", (error as Error).message);
    }
  };

  const active = detail ? ["queued", "preparing", "training", "evaluating"].includes(detail.run.status) : false;
  const showCancel = detail ? ["queued", "preparing", "training", "evaluating"].includes(detail.run.status) : false;
  const chartData = useMemo(() => steps.filter((s) => s.loss > 0), [steps]);
  const vram = steps.length ? steps[steps.length - 1].vram : 0;
  const currentLoss = chartData.length ? chartData[chartData.length - 1].loss : null;
  const epochChart = useMemo(() => epochs, [epochs]);

  if (!detail) return <Loading text="加载 run…" />;

  const overall = detail.eval?.overall || {};

  return (
    <div className="space-y-4">
      <header className="flex flex-wrap items-end justify-between gap-2">
        <div>
          <div className="flex items-center gap-2">
            <h1 className="font-mono text-lg font-semibold text-slate-100">{runId}</h1>
            <StatusBadge status={detail.run.status} />
            <Badge tone={connection === "open" ? "green" : connection === "error" ? "rose" : "slate"}>
              {connection === "open" ? "SSE 已连接" : connection === "closed" ? "已结束" : connection === "error" ? "重连中" : "连接中"}
            </Badge>
          </div>
          <p className="text-xs text-slate-500">
            {detail.run.task_id} · {detail.run.engine.name} · {detail.run.base.name} ·{" "}
            {detail.run.dataset.rows} 条 · {detail.run.hyperparams.epochs} epoch · seq {detail.run.hyperparams.max_seq_len}
          </p>
        </div>
        <div className="flex gap-2">
          <Link to="/runs" className="btn">
            返回列表
          </Link>
          {showCancel ? (
            <button className="btn btn-danger" disabled={busy === "cancel"} onClick={() => void cancel()}>
              {detail.run.status === "queued" ? "取消排队" : "取消训练"}
            </button>
          ) : (
            <>
              {["failed", "cancelled"].includes(detail.run.status) && (
                <button className="btn" disabled={busy === "resume"} onClick={() => void resume()}>
                  续训
                </button>
              )}
              {detail.run.status === "done" && (
                <Link className="btn btn-primary" to={`/publish?runId=${runId}`}>
                  导出与发布
                </Link>
              )}
              <button className="btn btn-danger" onClick={() => void remove()}>
                删除
              </button>
            </>
          )}
        </div>
      </header>

      <StageBar stage={active ? stage : detail.run.status} />

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <Metric
          label="意图准确率"
          value={pct(overall.intent_accuracy as number)}
          tone={detail.eval?.gate.passed ? "text-emerald-400" : ""}
          hint={detail.eval ? (detail.eval.gate.passed ? "门禁通过" : `未达标：${detail.eval.gate.failed.join("、")}`) : "训练完成后出结果"}
        />
        <Metric
          label="参数匹配"
          value={pct(overall.param_exact as number)}
          tone={(overall.param_exact ?? 0) < 0.5 ? "text-amber-400" : "text-emerald-400"}
          hint="只统计需要抽参的样本"
        />
        <Metric
          label="当前 loss"
          value={currentLoss !== null ? currentLoss.toFixed(4) : "-"}
          hint={vram ? `显存 ${vram} MB` : "等待第一个 step"}
        />
        <Metric
          label="进度"
          value={progress.total ? `${progress.step}/${progress.total}` : "-"}
          hint={progress.eta ? `预计剩余 ${duration(progress.eta)}` : active ? "计算中" : "已结束"}
        />
      </div>

      <nav className="flex gap-1 border-b border-ink-500">
        {(
          [
            ["live", "实时曲线与日志"],
            ["eval", "评测报告"],
            ["playground", "试一试"],
            ["health", "体检报告"],
            ["files", "产物"],
          ] as Array<[Tab, string]>
        ).map(([key, label]) => (
          <button
            key={key}
            onClick={() => setTab(key)}
            className={`-mb-px border-b-2 px-3 py-2 text-sm ${
              tab === key ? "border-emerald-500 text-emerald-300" : "border-transparent text-slate-400 hover:text-slate-200"
            }`}
          >
            {label}
          </button>
        ))}
      </nav>

      {tab === "live" && (
        <div className="grid gap-4 xl:grid-cols-2">
          <Section title="loss（按 step）">
            {chartData.length === 0 ? (
              <Empty title="还没有 step 事件" hint="训练一开始每个 step 会推一条事件；页面刷新后会自动补齐历史。" />
            ) : (
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={chartData}>
                    <CartesianGrid stroke="#1f2532" />
                    <XAxis dataKey="step" stroke="#64748b" fontSize={11} />
                    <YAxis stroke="#64748b" fontSize={11} domain={["auto", "auto"]} />
                    <Tooltip
                      contentStyle={{ background: "#11151d", border: "1px solid #2a3243", fontSize: 12 }}
                      formatter={(value) => Number(value).toFixed(4)}
                    />
                    <Line type="monotone" dataKey="loss" stroke="#34d399" dot={false} strokeWidth={1.5} isAnimationActive={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            )}
            {epochChart.length > 0 && (
              <div className="mt-3 flex flex-wrap gap-1 text-xs text-slate-500">
                {epochChart.map((row) => (
                  <span key={row.epoch} className="rounded bg-ink-700 px-1.5 py-0.5 font-mono">
                    ep{row.epoch} {row.loss.toFixed(3)}
                  </span>
                ))}
              </div>
            )}
          </Section>

          <Section
            title="日志"
            right={
              <label className="flex items-center gap-1 text-xs text-slate-500">
                <input
                  type="checkbox"
                  defaultChecked
                  onChange={(event) => {
                    autoScroll.current = event.target.checked;
                  }}
                />
                自动滚动
              </label>
            }
          >
            <div ref={logRef} className="h-64 overflow-auto rounded bg-ink-900 p-2 font-mono text-[11px] leading-relaxed text-slate-400">
              {logs.length === 0 ? <div className="text-slate-600">等待日志…</div> : logs.map((line, index) => <div key={index}>{line}</div>)}
            </div>
          </Section>
        </div>
      )}

      {tab === "eval" &&
        (detail.eval ? (
          <div className="space-y-4">
            <MistakeRequeue runId={runId} onDone={() => void load()} />
            <EvalReportView report={detail.eval} />
          </div>
        ) : (
          <Empty title="还没有评测报告" hint="训练结束后会跑回测 + 留出集 + 泛化集，产出 eval.json。" />
        ))}

      {tab === "playground" &&
        (detail.run.status === "done" ? (
          <Playground runId={runId} />
        ) : (
          <Empty title="run 还没完成" hint="训练产出 LoRA 之后才能在这里试句子。" />
        ))}

      {tab === "health" &&
        (detail.health ? (
          <Section title="创建该 run 时的体检报告">
            <HealthReportView health={detail.health} />
          </Section>
        ) : (
          <Empty title="没有体检报告" />
        ))}

      {tab === "files" && (
        <Section title="产物">
          {detail.artifacts.length === 0 ? (
            <div className="text-sm text-slate-500">还没有产物</div>
          ) : (
            <table className="w-full">
              <thead>
                <tr>
                  <th className="th">文件</th>
                  <th className="th">说明</th>
                  <th className="th text-right">大小</th>
                </tr>
              </thead>
              <tbody>
                {detail.artifacts.map((item) => (
                  <tr key={item.path} className="border-t border-ink-600">
                    <td className="td font-mono text-xs text-slate-300">{item.path}</td>
                    <td className="td text-xs text-slate-500">{item.label}</td>
                    <td className="td text-right text-xs text-slate-400">
                      {(item.bytes / 1024 / 1024).toFixed(2)} MB {item.isDir ? "(目录)" : ""}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          <div className="mt-3 text-xs text-slate-600">
            配置与指纹（run.yaml）：{detail.run.fingerprint ? detail.run.fingerprint.slice(0, 16) : "-"} · 创建于 {when(detail.run.created_at)}
          </div>
        </Section>
      )}

      <Section title="训练配置">
        <div className="grid gap-2 text-xs text-slate-400 sm:grid-cols-2 lg:grid-cols-4">
          <Field label="底座" value={`${detail.run.base.name} (${detail.run.base.format})`} />
          <Field label="底座 sha256" value={detail.run.base.sha256?.slice(0, 16) || "-"} mono />
          <Field label="数据集 sha256" value={detail.run.dataset.sha256?.slice(0, 16) || "-"} mono />
          <Field label="指纹" value={detail.run.fingerprint?.slice(0, 16) || "-"} mono />
          <Field label="epochs" value={String(detail.run.hyperparams.epochs)} />
          <Field label="batch_size" value={String(detail.run.hyperparams.batch_size)} />
          <Field label="learning_rate" value={String(detail.run.hyperparams.learning_rate)} />
          <Field label="max_seq_len" value={String(detail.run.hyperparams.max_seq_len)} />
          <Field label="LoRA rank" value={String(detail.run.hyperparams.lora_rank)} />
          <Field label="dtype" value={detail.run.hyperparams.dtype} />
          <Field label="seed" value={String(detail.run.hyperparams.seed)} />
          <Field label="引擎" value={`${detail.run.engine.name} ${detail.run.engine.version}`} />
        </div>
        {detail.run.error && (
          <div className="mt-3 rounded border border-rose-900/70 bg-rose-950/20 px-3 py-2 text-xs text-rose-300">
            {detail.run.error.code}: {detail.run.error.message}
          </div>
        )}
      </Section>
    </div>
  );
}

function Field({ label, value, mono }: { label: string; value: string; mono?: boolean }) {
  return (
    <div>
      <div className="text-[11px] uppercase tracking-wide text-slate-600">{label}</div>
      <div className={mono ? "font-mono text-[11px] text-slate-300" : "text-slate-300"}>{value}</div>
    </div>
  );
}

function StageBar({ stage }: { stage: string }) {
  const index = STAGES.indexOf(stage as (typeof STAGES)[number]);
  return (
    <div className="flex items-center gap-1">
      {STAGES.map((name, position) => {
        const done = index > position || stage === "done";
        const current = index === position;
        const failed = ["failed", "cancelled"].includes(stage);
        return (
          <div key={name} className="flex flex-1 items-center gap-1">
            <div
              className={`flex-1 rounded px-2 py-1 text-center text-xs ${
                failed && current
                  ? "bg-rose-700/30 text-rose-300"
                  : done
                    ? "bg-emerald-700/25 text-emerald-300"
                    : current
                      ? "bg-sky-700/30 text-sky-300"
                      : "bg-ink-700 text-slate-600"
              }`}
            >
              {STATUS_LABEL[name] || name}
            </div>
          </div>
        );
      })}
    </div>
  );
}

function Playground({ runId }: { runId: string }) {
  const notify = useApp((s) => s.notify);
  const [prompt, setPrompt] = useState("帮我看一下 README.md");
  const [maxNew, setMaxNew] = useState(96);
  const [temperature, setTemperature] = useState(0);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<InferResult | null>(null);

  const run = async () => {
    if (!prompt.trim()) return;
    setBusy(true);
    setResult(null);
    try {
      const data = await api.post<InferResult>(`/runs/${runId}/infer`, {
        prompt,
        maxNewTokens: maxNew,
        temperature,
      });
      setResult(data);
    } catch (error: any) {
      notify("error", error?.code === "GPU_BUSY" ? `显卡被 ${error?.detail?.runId ?? "其它 run"} 占用` : error.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <Section title="输入">
        <textarea
          className="input h-24 text-sm"
          value={prompt}
          placeholder="像用户那样说一句话，例如：把 src 目录列出来"
          onChange={(event) => setPrompt(event.target.value)}
        />
        <div className="mt-3 grid grid-cols-2 gap-3 text-xs">
          <label className="block">
            <span className="label">max_new_tokens</span>
            <input
              className="input py-1"
              type="number"
              min={8}
              max={512}
              value={maxNew}
              onChange={(event) => setMaxNew(Number(event.target.value) || 96)}
            />
          </label>
          <label className="block">
            <span className="label">temperature（0 = 贪心，可复现）</span>
            <input
              className="input py-1"
              type="number"
              step={0.1}
              min={0}
              max={2}
              value={temperature}
              onChange={(event) => setTemperature(Number(event.target.value) || 0)}
            />
          </label>
        </div>
        <div className="mt-3 flex items-center gap-2">
          <button className="btn btn-primary" disabled={busy || !prompt.trim()} onClick={() => void run()}>
            {busy ? "推理中（冷启动 5–15s）…" : "运行"}
          </button>
          <span className="text-xs text-slate-600">每次请求起一个子进程，跑完即释放显存。</span>
        </div>
      </Section>

      <Section title="输出">
        {!result ? (
          <div className="text-sm text-slate-500">{busy ? "等待模型加载…" : "还没有结果"}</div>
        ) : (
          <div className="space-y-3">
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <Badge tone={result.parsed ? "green" : "rose"}>{result.parsed ? "解析成功" : "解析失败"}</Badge>
              <span className="text-slate-500">{result.elapsed_s}s</span>
              {result.peak_vram_mb > 0 && <span className="text-slate-500">峰值显存 {result.peak_vram_mb} MB</span>}
            </div>
            {result.pred && (
              <div className="rounded border border-emerald-900/60 bg-emerald-950/20 px-3 py-2">
                <div className="font-mono text-sm text-emerald-300">{result.pred.name}</div>
                <pre className="mt-1 whitespace-pre-wrap font-mono text-[11px] text-slate-400">
                  {JSON.stringify(result.pred.arguments, null, 2)}
                </pre>
              </div>
            )}
            <div>
              <div className="mb-1 text-[11px] uppercase tracking-wide text-slate-600">模型原始输出</div>
              <pre className="max-h-64 overflow-auto whitespace-pre-wrap rounded bg-ink-900 p-2 font-mono text-[11px] text-slate-400">
                {result.text || "(空)"}
              </pre>
            </div>
          </div>
        )}
      </Section>
    </div>
  );
}

function MistakeRequeue({ runId, onDone }: { runId: string; onDone: () => void }) {
  const notify = useApp((s) => s.notify);
  const [summary, setSummary] = useState<MistakeSummary | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    void api
      .get<MistakeSummary>(`/runs/${runId}/mistakes`)
      .then(setSummary)
      .catch(() => undefined);
  }, [runId]);

  if (!summary) return null;

  const requeue = async () => {
    setBusy(true);
    try {
      const result = await api.post<{ added: number; skipped_dup: number; skipped_backtest: number }>(
        `/runs/${runId}/mistakes/requeue`,
      );
      notify(
        "success",
        `已回灌 ${result.added} 条到审核队列（跳过重复 ${result.skipped_dup}，略过回测错例 ${result.skipped_backtest}）`,
      );
      setSummary(await api.get<MistakeSummary>(`/runs/${runId}/mistakes`));
      onDone();
    } catch (error) {
      notify("error", (error as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="flex flex-wrap items-center justify-between gap-2 rounded border border-ink-500 bg-ink-800 px-3 py-2 text-xs">
      <div className="text-slate-400">
        留出集/泛化集错例 <span className="font-mono text-amber-300">{summary.available}</span> 条可回灌
        {summary.skippedBacktest > 0 && (
          <span className="ml-2 text-slate-600">（另有 {summary.skippedBacktest} 条回测错例不回灌）</span>
        )}
        <span className="ml-2 text-slate-600">回灌进审核队列，确认后才并入训练集。</span>
      </div>
      <button className="btn py-0.5" disabled={busy || summary.available === 0} onClick={() => void requeue()}>
        回灌错例
      </button>
    </div>
  );
}
