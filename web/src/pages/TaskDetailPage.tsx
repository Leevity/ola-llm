import { useCallback, useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import {
  api,
  type HealthReport,
  type SchemaResponse,
  type TaskDetail,
} from "../lib/api";
import { useApp } from "../store";
import { Badge, Empty, Loading, Section } from "../components/ui";
import HealthReportView from "../components/HealthReportView";

type Tab = "overview" | "prompt" | "data" | "review" | "contract" | "health" | "train";

interface ReviewItem {
  id: string;
  source: string;
  status: string;
  text: string;
  intent: string;
  arguments: Record<string, any>;
  note: string;
  createdAt: string;
}

interface BuildResult {
  rows?: number;
  sha256?: string;
  health?: HealthReport;
  [key: string]: any;
}

export default function TaskDetailPage() {
  const { taskId = "" } = useParams();
  const navigate = useNavigate();
  const notify = useApp((s) => s.notify);
  const [task, setTask] = useState<TaskDetail | null>(null);
  const [tab, setTab] = useState<Tab>("overview");
  const [yaml, setYaml] = useState("");
  const [system, setSystem] = useState("");
  const [toolsText, setToolsText] = useState("");
  const [catalog, setCatalog] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [health, setHealth] = useState<HealthReport | null>(null);
  const [maxSeqLen, setMaxSeqLen] = useState(2900);

  const load = useCallback(async () => {
    try {
      const detail = await api.get<TaskDetail>(`/tasks/${taskId}`);
      setTask(detail);
      setYaml(detail.yaml);
      setSystem(detail.systemPrompt || "");
      setToolsText(detail.tools?.length ? JSON.stringify(detail.tools, null, 2) : "");
      setCatalog(detail.catalog || "");
      setHealth(detail.health);
    } catch (error) {
      notify("error", (error as Error).message);
    }
  }, [taskId, notify]);

  useEffect(() => {
    void load();
  }, [load]);

  const saveYaml = async () => {
    setBusy("yaml");
    try {
      await api.put(`/tasks/${taskId}`, { yaml });
      notify("success", "task.yaml 已保存");
      await load();
    } catch (error) {
      notify("error", (error as Error).message);
    } finally {
      setBusy(null);
    }
  };

  const saveFiles = async () => {
    setBusy("files");
    try {
      await api.put(`/tasks/${taskId}`, {
        yaml,
        files: { system, tools: toolsText, catalog },
      });
      notify("success", "模板文件已保存");
      await load();
    } catch (error) {
      notify("error", (error as Error).message);
    } finally {
      setBusy(null);
    }
  };

  const build = async (source: "template" | "jsonl", path?: string) => {
    setBusy(source);
    try {
      const result = await api.post<BuildResult>(`/tasks/${taskId}/build`, { source, path, maxSeqLen });
      if (result.health) setHealth(result.health);
      notify("success", `数据集已生成：${result.rows ?? "?"} 条`);
      await load();
    } catch (error) {
      notify("error", (error as Error).message);
    } finally {
      setBusy(null);
    }
  };

  const generateLlm = async () => {
    setBusy("llm");
    try {
      const result = await api.post<{ queued?: number }>(`/tasks/${taskId}/generate`, { mode: "llm" });
      notify("success", `LLM 合成完成，新增 ${result.queued ?? 0} 条待审样本`);
      await load();
      setTab("review");
    } catch (error) {
      notify("error", (error as Error).message);
    } finally {
      setBusy(null);
    }
  };

  const startTrain = async (force: boolean, hyperparams?: Record<string, any>) => {
    setBusy("train");
    try {
      const result = await api.post<{ runId: string; reused?: boolean; queued?: boolean; position?: number }>("/runs", {
        taskId,
        hyperparams: { max_seq_len: maxSeqLen, ...(hyperparams || {}) },
        force,
      });
      if (result.queued) {
        notify("info", `前面还有 ${result.position ?? "?"} 个 run，已排队：${result.runId}`);
      } else {
        notify("success", result.reused ? `复用已有 run ${result.runId}` : `训练已开始：${result.runId}`);
      }
      navigate(`/runs/${result.runId}`);
    } catch (error: any) {
      if (error?.code === "HEALTH_BLOCKED") {
        const report = error.detail?.health as HealthReport | undefined;
        if (report) {
          setHealth(report);
          setTab("health");
        }
        notify("error", "体检未通过，已定位到失败的检查项");
      } else if (error?.code === "RUN_CONFLICT") {
        notify("error", `已有运行中的 run：${error.detail?.runId}，先取消或等它跑完`);
      } else if (error?.code === "QUEUE_FULL") {
        notify("error", "排队已满，等前面几条跑完再提交");
      } else {
        notify("error", error.message);
      }
    } finally {
      setBusy(null);
    }
  };

  const applySeqLen = (value: number) => {
    setMaxSeqLen(value);
    notify("info", `训练 max_seq_len 已设为 ${value}`);
  };

  const deleteTask = async () => {
    if (!window.confirm(`删除任务 ${taskId}？任务目录与数据集会一起删掉。`)) return;
    try {
      await api.del(`/tasks/${taskId}`);
      notify("success", "任务已删除");
      navigate("/tasks");
    } catch (error) {
      notify("error", (error as Error).message);
    }
  };

  if (!task) return <Loading text="加载任务…" />;

  const intentCounts = task.dataset.per_intent || {};
  const tabs: Array<{ key: Tab; label: string; hint?: string }> = [
    { key: "overview", label: "概览" },
    { key: "prompt", label: "模板文件" },
    { key: "data", label: "数据集", hint: String(task.datasetRows) },
    { key: "review", label: "审核队列", hint: task.pendingReview ? String(task.pendingReview) : undefined },
    { key: "contract", label: "工具契约" },
    { key: "health", label: "体检" },
    { key: "train", label: "训练" },
  ];

  return (
    <div className="space-y-4">
      <header className="flex flex-wrap items-end justify-between gap-2">
        <div>
          <h1 className="text-lg font-semibold text-slate-100">{task.name || task.id}</h1>
          <p className="font-mono text-xs text-slate-500">
            {task.id} · {task.kind} · base {task.base} · {task.tools.length} 工具
          </p>
        </div>
        <div className="flex gap-2">
          <Link to={`/runs?taskId=${task.id}`} className="btn">
            历史 run
          </Link>
          <button className="btn btn-danger" onClick={() => void deleteTask()}>
            删除任务
          </button>
        </div>
      </header>

      <nav className="flex gap-1 border-b border-ink-500">
        {tabs.map((item) => (
          <button
            key={item.key}
            onClick={() => setTab(item.key)}
            className={`-mb-px border-b-2 px-3 py-2 text-sm transition ${
              tab === item.key ? "border-emerald-500 text-emerald-300" : "border-transparent text-slate-400 hover:text-slate-200"
            }`}
          >
            {item.label}
            {item.hint && <span className="ml-1 rounded bg-ink-600 px-1 text-[10px] text-slate-400">{item.hint}</span>}
          </button>
        ))}
      </nav>

      {tab === "overview" && (
        <div className="grid gap-4 lg:grid-cols-2">
          <Section title="意图分布">
            {Object.keys(intentCounts).length === 0 ? (
              <Empty title="还没有数据集" hint="去「数据集」页用模板展开，或导入历史 jsonl。" />
            ) : (
              <div className="space-y-1">
                {Object.entries(intentCounts)
                  .sort((a, b) => b[1] - a[1])
                  .map(([name, count]) => {
                    const max = Math.max(...Object.values(intentCounts));
                    return (
                      <div key={name} className="flex items-center gap-2 text-xs">
                        <span className="w-40 shrink-0 truncate font-mono text-slate-400">{name}</span>
                        <span className="h-1.5 flex-1 overflow-hidden rounded bg-ink-600">
                          <span className="block h-full bg-emerald-600" style={{ width: `${(count / max) * 100}%` }} />
                        </span>
                        <span className="w-8 text-right text-slate-500">{count}</span>
                      </div>
                    );
                  })}
              </div>
            )}
          </Section>

          <Section title="检查阈值">
            <table className="w-full text-sm">
              <tbody>
                {Object.entries(task.checks).map(([key, value]) => (
                  <tr key={key} className="border-b border-ink-600 last:border-0">
                    <td className="py-1 font-mono text-xs text-slate-500">{key}</td>
                    <td className="py-1 text-right text-slate-300">{String(value)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="mt-2 text-xs text-slate-600">阈值写在 task.yaml 里，评测门禁与体检共用。</p>
          </Section>

          <Section title="构建记录">
            {task.build ? (
              <pre className="max-h-64 overflow-auto whitespace-pre-wrap rounded bg-ink-900 p-2 font-mono text-[11px] text-slate-400">
                {JSON.stringify(task.build, null, 2)}
              </pre>
            ) : (
              <div className="text-sm text-slate-500">还没有 build.json</div>
            )}
          </Section>

          <Section title="task.yaml">
            <pre className="max-h-64 overflow-auto whitespace-pre-wrap rounded bg-ink-900 p-2 font-mono text-[11px] text-slate-400">
              {task.yaml}
            </pre>
          </Section>
        </div>
      )}

      {tab === "prompt" && (
        <div className="space-y-4">
          <Section
            title="system.txt / tools.json / catalog.md"
            right={
              <button className="btn btn-primary py-0.5 text-xs" disabled={busy === "files"} onClick={() => void saveFiles()}>
                保存三个文件
              </button>
            }
          >
            <div className="grid gap-3 lg:grid-cols-2">
              <div>
                <label className="label">system.txt</label>
                <textarea
                  className="input h-56 font-mono text-xs"
                  value={system}
                  spellCheck={false}
                  onChange={(event) => setSystem(event.target.value)}
                />
              </div>
              <div>
                <label className="label">tools.json（顺序即契约，改动必须重训）</label>
                <textarea
                  className="input h-56 font-mono text-xs"
                  value={toolsText}
                  spellCheck={false}
                  onChange={(event) => setToolsText(event.target.value)}
                />
              </div>
            </div>
            <div className="mt-3">
              <label className="label">catalog.md（意图清单，模板展开与覆盖率检查都读它）</label>
              <textarea
                className="input h-48 font-mono text-xs"
                value={catalog}
                spellCheck={false}
                onChange={(event) => setCatalog(event.target.value)}
              />
            </div>
          </Section>

          <Section
            title="task.yaml"
            right={
              <button className="btn py-0.5 text-xs" disabled={busy === "yaml"} onClick={() => void saveYaml()}>
                保存 yaml
              </button>
            }
          >
            <textarea
              className="input h-64 font-mono text-xs"
              value={yaml}
              spellCheck={false}
              onChange={(event) => setYaml(event.target.value)}
            />
          </Section>
        </div>
      )}

      {tab === "data" && (
        <DataTab
          task={task}
          maxSeqLen={maxSeqLen}
          onMaxSeqLen={setMaxSeqLen}
          busy={busy}
          onBuild={build}
          onGenerate={generateLlm}
          onReload={load}
        />
      )}

      {tab === "review" && <ReviewTab taskId={taskId} tools={task.tools} onChanged={load} />}

      {tab === "contract" && <ContractTab taskId={taskId} tools={task.tools} />}

      {tab === "health" && (
        <Section
          title="体检报告"
          right={
            <div className="flex items-center gap-2 text-xs">
              <span className="text-slate-500">max_seq_len</span>
              <input
                className="input w-24 py-0.5 text-xs"
                type="number"
                value={maxSeqLen}
                onChange={(event) => setMaxSeqLen(Number(event.target.value) || 0)}
              />
              <button className="btn py-0.5" disabled={busy === "template"} onClick={() => void build("template")}>
                重新体检
              </button>
            </div>
          }
        >
          {health ? (
            <HealthReportView health={health} onApplySeqLen={applySeqLen} onApplyMinSamples={() => setTab("prompt")} />
          ) : (
            <Empty title="还没有体检报告" hint="生成数据集后会自动跑一遍体检。" />
          )}
        </Section>
      )}

      {tab === "train" && (
        <TrainTab
          task={task}
          health={health}
          maxSeqLen={maxSeqLen}
          onMaxSeqLen={setMaxSeqLen}
          busy={busy}
          onStart={startTrain}
        />
      )}
    </div>
  );
}

function DataTab({
  task,
  maxSeqLen,
  onMaxSeqLen,
  busy,
  onBuild,
  onGenerate,
  onReload,
}: {
  task: TaskDetail;
  maxSeqLen: number;
  onMaxSeqLen: (value: number) => void;
  busy: string | null;
  onBuild: (source: "template" | "jsonl", path?: string) => Promise<void>;
  onGenerate: () => Promise<void>;
  onReload: () => Promise<void>;
}) {
  const [path, setPath] = useState("");
  const [rows, setRows] = useState<any[]>([]);
  const [offset, setOffset] = useState(0);
  const [total, setTotal] = useState(0);
  const notify = useApp((s) => s.notify);

  const loadRows = async (next = 0) => {
    try {
      const data = await api.get<{ rows: any[]; total: number }>(`/tasks/${task.id}/dataset?offset=${next}&limit=25`);
      setRows(data.rows);
      setTotal(data.total);
      setOffset(next);
    } catch (error) {
      notify("error", (error as Error).message);
    }
  };

  useEffect(() => {
    void loadRows(0);
  }, [task.datasetRows]);

  const rebuildCatalog = async () => {
    try {
      await api.post(`/tasks/${task.id}/catalog/rebuild`);
      notify("success", "catalog.md 已按数据集反推");
      await onReload();
    } catch (error) {
      notify("error", (error as Error).message);
    }
  };

  return (
    <div className="space-y-4">
      <Section title="生成 / 导入">
        <div className="grid gap-4 lg:grid-cols-3">
          <div className="space-y-2">
            <div className="text-sm text-slate-300">模板展开</div>
            <p className="text-xs text-slate-600">按 catalog 的意图与参数生成变体，最稳、最快、可复现。</p>
            <button className="btn btn-primary" disabled={busy === "template"} onClick={() => void onBuild("template")}>
              生成数据集
            </button>
          </div>
          <div className="space-y-2">
            <div className="text-sm text-slate-300">LLM 合成</div>
            <p className="text-xs text-slate-600">走任务里的 OpenAI 兼容端点，产物先进审核队列。</p>
            <button className="btn" disabled={busy === "llm"} onClick={() => void onGenerate()}>
              合成待审样本
            </button>
          </div>
          <div className="space-y-2">
            <div className="text-sm text-slate-300">导入历史 jsonl</div>
            <input
              className="input font-mono text-xs"
              placeholder="D:\\path\\to\\dataset.jsonl"
              value={path}
              onChange={(event) => setPath(event.target.value)}
            />
            <div className="flex gap-2">
              <button className="btn" disabled={busy === "jsonl" || !path.trim()} onClick={() => void onBuild("jsonl", path)}>
                导入
              </button>
              <button className="btn" onClick={() => void rebuildCatalog()}>
                反推 catalog
              </button>
            </div>
          </div>
        </div>
        <div className="mt-4 flex items-center gap-2 text-xs text-slate-500">
          <span>体检用 max_seq_len</span>
          <input
            className="input w-24 py-0.5 text-xs"
            type="number"
            value={maxSeqLen}
            onChange={(event) => onMaxSeqLen(Number(event.target.value) || 0)}
          />
        </div>
      </Section>

      <Section
        title={`数据集（${total} 条）`}
        right={
          <div className="flex gap-1">
            <button className="btn py-0.5 text-xs" disabled={offset === 0} onClick={() => void loadRows(Math.max(0, offset - 25))}>
              上一页
            </button>
            <button className="btn py-0.5 text-xs" disabled={offset + 25 >= total} onClick={() => void loadRows(offset + 25)}>
              下一页
            </button>
          </div>
        }
      >
        {rows.length === 0 ? (
          <div className="text-sm text-slate-500">还没有样本</div>
        ) : (
          <table className="w-full">
            <thead>
              <tr>
                <th className="th">用户说法</th>
                <th className="th">意图</th>
                <th className="th">参数</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row, index) => {
                const conv = row.conversations || [];
                const user = conv.find((m: any) => m.role === "user")?.content || "";
                const assistant = conv.find((m: any) => m.role === "assistant");
                let call: any = {};
                try {
                  call = typeof assistant?.tool_calls === "string" ? JSON.parse(assistant.tool_calls)[0] : assistant?.tool_calls?.[0];
                } catch {
                  call = {};
                }
                const fn = call?.function || call || {};
                const args = fn.arguments;
                const argsText = typeof args === "string" ? args : args ? JSON.stringify(args) : "";
                return (
                  <tr key={index} className="border-t border-ink-600">
                    <td className="td max-w-lg truncate text-slate-300" title={user}>
                      {user}
                    </td>
                    <td className="td font-mono text-xs text-emerald-400">{fn.name || "-"}</td>
                    <td className="td max-w-xs truncate font-mono text-[11px] text-slate-500" title={argsText}>
                      {argsText || "-"}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </Section>
    </div>
  );
}

function ReviewTab({
  taskId,
  tools,
  onChanged,
}: {
  taskId: string;
  tools: Array<Record<string, any>>;
  onChanged: () => Promise<void>;
}) {
  const notify = useApp((s) => s.notify);
  const [items, setItems] = useState<ReviewItem[]>([]);
  const [stats, setStats] = useState<Record<string, any>>({});
  const [status, setStatus] = useState("pending");
  const [intent, setIntent] = useState("");
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [cursor, setCursor] = useState(0);
  const [editing, setEditing] = useState<string | null>(null);
  const [draft, setDraft] = useState<{ text: string; intent: string; arguments: string }>({ text: "", intent: "", arguments: "{}" });
  const [busy, setBusy] = useState(false);

  const intents = useMemo(
    () => tools.map((tool) => tool?.function?.name || tool?.name).filter(Boolean) as string[],
    [tools],
  );

  const load = useCallback(async () => {
    try {
      const query = new URLSearchParams({ status, limit: "1000" });
      if (intent) query.set("intent", intent);
      const data = await api.get<{ items: ReviewItem[]; stats: Record<string, any> }>(
        `/tasks/${taskId}/review?${query.toString()}`,
      );
      setItems(data.items);
      setStats(data.stats);
      setSelected(new Set());
      setCursor(0);
      setEditing(null);
    } catch (error) {
      notify("error", (error as Error).message);
    }
  }, [taskId, status, intent, notify]);

  useEffect(() => {
    void load();
  }, [load]);

  const decide = async (accept: string[], reject: string[], edits: Array<Record<string, any>> = []) => {
    if (!accept.length && !reject.length && !edits.length) return;
    setBusy(true);
    try {
      const result = await api.post<{
        dataset_rows: number;
        holdout_removed: number;
        generalization_removed: number;
      }>(`/tasks/${taskId}/review`, { accept, reject, edits });
      const purged = result.holdout_removed + result.generalization_removed;
      notify(
        "success",
        `已并入数据集：${result.dataset_rows} 条${purged ? `，并从评测集移除同句 ${purged} 条` : ""}`,
      );
      await load();
      await onChanged();
    } catch (error) {
      notify("error", (error as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const beginEdit = (item: ReviewItem) => {
    setEditing(item.id);
    setDraft({ text: item.text, intent: item.intent, arguments: JSON.stringify(item.arguments || {}, null, 0) });
  };

  const saveEdit = async () => {
    if (!editing) return;
    let args: any;
    try {
      args = JSON.parse(draft.arguments || "{}");
    } catch {
      notify("error", "参数不是合法 JSON");
      return;
    }
    await decide([], [], [{ id: editing, text: draft.text, intent: draft.intent, arguments: args }]);
    setEditing(null);
  };

  const toggle = (id: string) => {
    const next = new Set(selected);
    if (next.has(id)) next.delete(id);
    else next.add(id);
    setSelected(next);
  };

  const toggleAll = () => {
    setSelected(selected.size === items.length ? new Set() : new Set(items.map((item) => item.id)));
  };

  // 键盘：j/k 移动、a 接受、r 拒绝、e 编辑、s 保存、Esc 取消、Shift+A 接受当前筛选全部
  const onKeyDown = (event: React.KeyboardEvent) => {
    if (editing) {
      if (event.key === "Escape") {
        event.preventDefault();
        setEditing(null);
      }
      return;
    }
    const current = items[cursor];
    switch (event.key) {
      case "j":
        setCursor(Math.min(items.length - 1, cursor + 1));
        break;
      case "k":
        setCursor(Math.max(0, cursor - 1));
        break;
      case "a":
        if (current) void decide([current.id], []);
        break;
      case "r":
        if (current) void decide([], [current.id]);
        break;
      case "e":
        if (current) beginEdit(current);
        break;
      case "A":
        if (event.shiftKey && items.length) void decide(items.map((item) => item.id), []);
        break;
      default:
        break;
    }
  };

  const pending = useMemo(() => (stats.pending as number) || 0, [stats]);

  return (
    <Section
      title="审核队列"
      right={
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <select className="input w-28 py-0.5 text-xs" value={status} onChange={(event) => setStatus(event.target.value)}>
            <option value="pending">待审 {pending}</option>
            <option value="accepted">已接受</option>
            <option value="rejected">已拒绝</option>
            <option value="all">全部</option>
          </select>
          <select className="input w-36 py-0.5 text-xs" value={intent} onChange={(event) => setIntent(event.target.value)}>
            <option value="">全部意图</option>
            {intents.map((name) => (
              <option key={name} value={name}>
                {name}
              </option>
            ))}
          </select>
          <button className="btn py-0.5" disabled={selected.size === 0 || busy} onClick={() => void decide([...selected], [])}>
            接受选中（{selected.size}）
          </button>
          <button className="btn btn-danger py-0.5" disabled={selected.size === 0 || busy} onClick={() => void decide([], [...selected])}>
            拒绝
          </button>
        </div>
      }
    >
      <div
        tabIndex={0}
        onKeyDown={onKeyDown}
        className="rounded outline-none focus:ring-1 focus:ring-emerald-700"
      >
        {items.length === 0 ? (
          <Empty title="没有待审样本" hint="在「数据集」页点「合成待审样本」，LLM 产出会先落到这里；训练后的错例也可以从 run 详情页回灌。" />
        ) : (
          <>
            <div className="mb-2 flex flex-wrap items-center gap-2 text-[11px] text-slate-600">
              <span>点击表格获得焦点后：j/k 移动 · a 接受 · r 拒绝 · e 编辑 · Esc 取消 · Shift+A 接受全部筛选</span>
              {status === "pending" && items.length > 0 && (
                <button
                  className="btn py-0.5 text-xs"
                  disabled={busy}
                  onClick={() => void decide(items.map((item) => item.id), [])}
                >
                  接受全部筛选结果（{items.length}）
                </button>
              )}
            </div>
            <table className="w-full">
              <thead>
                <tr>
                  <th className="th w-8">
                    <input type="checkbox" checked={selected.size === items.length} onChange={toggleAll} />
                  </th>
                  <th className="th">说法</th>
                  <th className="th">意图</th>
                  <th className="th">参数</th>
                  <th className="th">来源 / 备注</th>
                  <th className="th"></th>
                </tr>
              </thead>
              <tbody>
                {items.map((item, index) => (
                  <tr
                    key={item.id}
                    className={`border-t border-ink-600 ${index === cursor ? "bg-ink-700/50" : ""}`}
                    onClick={() => setCursor(index)}
                  >
                    <td className="td">
                      <input type="checkbox" checked={selected.has(item.id)} onChange={() => toggle(item.id)} />
                    </td>
                    {editing === item.id ? (
                      <>
                        <td className="td">
                          <input
                            className="input py-0.5 text-xs"
                            value={draft.text}
                            autoFocus
                            onChange={(event) => setDraft({ ...draft, text: event.target.value })}
                          />
                        </td>
                        <td className="td">
                          <input
                            className="input py-0.5 font-mono text-xs"
                            value={draft.intent}
                            list={`intents-${item.id}`}
                            onChange={(event) => setDraft({ ...draft, intent: event.target.value })}
                          />
                          <datalist id={`intents-${item.id}`}>
                            {intents.map((name) => (
                              <option key={name} value={name} />
                            ))}
                          </datalist>
                        </td>
                        <td className="td">
                          <input
                            className="input py-0.5 font-mono text-xs"
                            value={draft.arguments}
                            onChange={(event) => setDraft({ ...draft, arguments: event.target.value })}
                          />
                        </td>
                        <td className="td text-xs text-slate-500">{item.note || item.source}</td>
                        <td className="td text-right">
                          <div className="flex justify-end gap-1">
                            <button className="btn btn-primary py-0.5 text-xs" disabled={busy} onClick={() => void saveEdit()}>
                              保存
                            </button>
                            <button className="btn py-0.5 text-xs" onClick={() => setEditing(null)}>
                              取消
                            </button>
                          </div>
                        </td>
                      </>
                    ) : (
                      <>
                        <td className="td max-w-md truncate text-slate-300" title={item.text}>
                          {item.text}
                        </td>
                        <td className="td font-mono text-xs text-emerald-400">{item.intent}</td>
                        <td className="td max-w-xs truncate font-mono text-[11px] text-slate-500" title={JSON.stringify(item.arguments)}>
                          {JSON.stringify(item.arguments)}
                        </td>
                        <td className="td text-xs text-slate-500">
                          {item.source}
                          {item.note && <div className="text-[11px] text-amber-500/80">{item.note}</div>}
                          {item.status !== "pending" && <Badge tone="slate">{item.status}</Badge>}
                        </td>
                        <td className="td text-right">
                          {item.status === "pending" ? (
                            <div className="flex justify-end gap-1">
                              <button className="btn py-0.5 text-xs" disabled={busy} onClick={() => beginEdit(item)}>
                                编辑
                              </button>
                              <button className="btn py-0.5 text-xs" disabled={busy} onClick={() => void decide([item.id], [])}>
                                接受
                              </button>
                              <button className="btn btn-danger py-0.5 text-xs" disabled={busy} onClick={() => void decide([], [item.id])}>
                                拒绝
                              </button>
                            </div>
                          ) : (
                            <span className="text-xs text-slate-600">{item.status}</span>
                          )}
                        </td>
                      </>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </>
        )}
      </div>
    </Section>
  );
}

interface HyperForm {
  epochs: number;
  batch_size: number;
  learning_rate: number;
  lora_rank: number;
  dtype: "float16" | "bfloat16";
  seed: number;
  accumulation_steps: number;
  max_seq_len: number;
  pad_strategy: "fixed" | "bucket";
}

const PRESETS: Record<string, Partial<HyperForm>> = {
  smoke: { epochs: 3, batch_size: 4, accumulation_steps: 1 },
  standard: { epochs: 30, batch_size: 8, accumulation_steps: 1 },
};

const HP_KEY = "mms.hyperparams";

function readStoredHyper(): Partial<HyperForm> {
  try {
    const raw = localStorage.getItem(HP_KEY);
    return raw ? (JSON.parse(raw) as Partial<HyperForm>) : {};
  } catch {
    return {};
  }
}

function TrainTab({
  task,
  health,
  maxSeqLen,
  onMaxSeqLen,
  busy,
  onStart,
}: {
  task: TaskDetail;
  health: HealthReport | null;
  maxSeqLen: number;
  onMaxSeqLen: (value: number) => void;
  busy: string | null;
  onStart: (force: boolean, hyperparams?: Record<string, any>) => Promise<void>;
}) {
  const [preset, setPreset] = useState<"smoke" | "standard" | "custom">("smoke");
  const [form, setForm] = useState<HyperForm>(() => ({
    epochs: 3,
    batch_size: 8,
    learning_rate: 0.0001,
    lora_rank: 16,
    dtype: "float16",
    seed: 42,
    accumulation_steps: 1,
    max_seq_len: maxSeqLen,
    pad_strategy: "fixed",
    ...readStoredHyper(),
  }));

  useEffect(() => {
    setForm((prev) => ({ ...prev, max_seq_len: maxSeqLen }));
  }, [maxSeqLen]);

  const update = (patch: Partial<HyperForm>) => {
    const next = { ...form, ...patch };
    setForm(next);
    setPreset("custom");
    if (patch.max_seq_len) onMaxSeqLen(next.max_seq_len);
  };

  const applyPreset = (key: "smoke" | "standard") => {
    const suggested = health?.suggested_max_seq_len || maxSeqLen;
    const patch: Partial<HyperForm> = { ...PRESETS[key] };
    if (key === "smoke" && suggested) patch.max_seq_len = suggested;
    setPreset(key);
    setForm({ ...form, ...patch, max_seq_len: patch.max_seq_len ?? form.max_seq_len });
    if (patch.max_seq_len) onMaxSeqLen(patch.max_seq_len);
  };

  const start = async (force: boolean) => {
    localStorage.setItem(HP_KEY, JSON.stringify(form));
    await onStart(force, form);
  };

  return (
    <Section
      title="发起训练"
      right={
        <div className="flex gap-1 text-xs">
          <button className={`btn py-0.5 ${preset === "smoke" ? "border-emerald-700 text-emerald-300" : ""}`} onClick={() => applyPreset("smoke")}>
            冒烟
          </button>
          <button
            className={`btn py-0.5 ${preset === "standard" ? "border-emerald-700 text-emerald-300" : ""}`}
            onClick={() => applyPreset("standard")}
          >
            标准
          </button>
          <span className={`badge ${preset === "custom" ? "bg-sky-600/20 text-sky-300" : "bg-slate-700/40 text-slate-400"}`}>自定义</span>
        </div>
      }
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <div className="space-y-3">
          <div className="grid grid-cols-2 gap-3 text-xs">
            <NumberField label="epochs" value={form.epochs} onChange={(value) => update({ epochs: value })} />
            <NumberField label="batch_size" value={form.batch_size} onChange={(value) => update({ batch_size: value })} />
            <NumberField
              label="learning_rate"
              value={form.learning_rate}
              step={0.00001}
              onChange={(value) => update({ learning_rate: value })}
            />
            <NumberField label="lora_rank" value={form.lora_rank} onChange={(value) => update({ lora_rank: value })} />
            <NumberField label="seed" value={form.seed} onChange={(value) => update({ seed: value })} />
            <NumberField
              label="accumulation_steps"
              value={form.accumulation_steps}
              onChange={(value) => update({ accumulation_steps: Math.max(1, value) })}
            />
            <NumberField label="max_seq_len" value={form.max_seq_len} onChange={(value) => update({ max_seq_len: value })} />
            <label className="block">
              <span className="label">dtype</span>
              <select
                className="input py-1 text-xs"
                value={form.dtype}
                onChange={(event) => update({ dtype: event.target.value as HyperForm["dtype"] })}
              >
                <option value="float16">float16</option>
                <option value="bfloat16">bfloat16</option>
              </select>
            </label>
            <label className="block">
              <span className="label">pad_strategy</span>
              <select
                className="input py-1 text-xs"
                value={form.pad_strategy}
                onChange={(event) => update({ pad_strategy: event.target.value as HyperForm["pad_strategy"] })}
              >
                <option value="fixed">fixed（pad 到 max_seq_len）</option>
                <option value="bucket">bucket（batch 内最长）</option>
              </select>
            </label>
          </div>
          <p className="text-xs text-slate-600">超参进指纹：改任何一项都会新建 run，不会复用旧结果。</p>
          <div className="flex gap-2">
            <button className="btn btn-primary" disabled={busy === "train"} onClick={() => void start(false)}>
              开始训练
            </button>
            <button className="btn" disabled={busy === "train"} onClick={() => void start(true)}>
              跳过体检（force）
            </button>
          </div>
          <p className="text-xs text-slate-600">
            有 run 在跑时新提交会进入队列排队；指纹相同的已完成 run 会自动复用，不重复烧卡。
          </p>
        </div>
        <div className="space-y-1 text-xs text-slate-500">
          <div className="mb-1 text-slate-400">当前数据集</div>
          <div>
            {task.datasetRows} 条 · sha256 {task.dataset.sha256?.slice(0, 12) || "-"}
          </div>
          <div>
            留出集 {task.evaluation?.holdoutRows ?? 0} 条 · 泛化集 {task.evaluation?.generalization?.rows ?? 0} 条
            {task.evaluation?.generalization?.per_intent !== undefined && (
              <span className="ml-1 text-slate-600">（每意图目标 {task.evaluation.generalization.per_intent}）</span>
            )}
          </div>
          <div className="mt-1">体检结论：{health ? health.verdict : "未跑"}</div>
          <div className="mt-1">最长样本：{health?.tokens_max ?? "-"} tokens</div>
          {health && health.suggested_max_seq_len > 0 && (
            <div className="mt-1">
              体检建议 max_seq_len <span className="font-mono text-emerald-400">{health.suggested_max_seq_len}</span>
            </div>
          )}
        </div>
      </div>
    </Section>
  );
}

function NumberField({
  label,
  value,
  step,
  onChange,
}: {
  label: string;
  value: number;
  step?: number;
  onChange: (value: number) => void;
}) {
  return (
    <label className="block">
      <span className="label">{label}</span>
      <input
        className="input py-1 text-xs"
        type="number"
        step={step}
        value={value}
        onChange={(event) => onChange(Number(event.target.value) || 0)}
      />
    </label>
  );
}

function ContractTab({ taskId, tools }: { taskId: string; tools: Array<Record<string, any>> }) {
  const notify = useApp((s) => s.notify);
  const [data, setData] = useState<SchemaResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    void api
      .get<SchemaResponse>(`/tasks/${taskId}/schema`)
      .then(setData)
      .catch((err) => setError((err as Error).message));
  }, [taskId]);

  if (error) return <Empty title="无法推导 schema" hint={error} />;
  if (!data) return <Loading text="从数据推导参数 schema…" />;

  const copy = async (text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      notify("success", "已复制到剪贴板");
    } catch {
      notify("error", "复制失败，请手动选择文本");
    }
  };

  const missing = data.summary.missingParameters ?? 0;

  return (
    <div className="space-y-4">
      <div className="rounded border border-ink-500 bg-ink-800 px-3 py-2 text-xs text-slate-400">
        仅从 {data.rows} 条数据推导，<span className="text-amber-300">不会回写 tools.json</span>
        （写回会改变 tools_sha256，让历史 run 的指纹失效）。共 {data.summary.tools ?? tools.length} 个工具，
        其中 <span className="font-mono text-amber-300">{missing}</span> 个有参数样本却没有声明 parameters。
      </div>

      <Section
        title="可复制的 schema 片段（仅缺 parameters 的工具）"
        right={
          <button className="btn py-0.5 text-xs" onClick={() => void copy(data.fragment)}>
            复制 JSON
          </button>
        }
      >
        <pre className="max-h-80 overflow-auto whitespace-pre-wrap rounded bg-ink-900 p-2 font-mono text-[11px] text-slate-400">
          {data.fragment || "(所有工具的 parameters 都已声明)"}
        </pre>
      </Section>

      <Section title="逐工具契约">
        <div className="max-h-[32rem] overflow-auto">
          <table className="w-full">
            <thead>
              <tr>
                <th className="th">工具</th>
                <th className="th">样本</th>
                <th className="th">已声明 parameters</th>
                <th className="th">观测到的参数</th>
                <th className="th">catalog 声明</th>
                <th className="th">冲突</th>
                <th className="th"></th>
              </tr>
            </thead>
            <tbody>
              {data.tools.map((tool) => (
                <tr key={tool.name} className="border-t border-ink-600">
                  <td className="td font-mono text-xs text-slate-200">{tool.name}</td>
                  <td className="td text-xs text-slate-500">{tool.samples}</td>
                  <td className="td text-xs">
                    {tool.hasParameters ? (
                      <span className="text-emerald-400">是</span>
                    ) : (
                      <span className="text-amber-400">否</span>
                    )}
                  </td>
                  <td className="td font-mono text-[11px] text-slate-400">
                    {tool.keys.length === 0 ? "-" : tool.keys.join(", ")}
                    {tool.required.length > 0 && (
                      <div className="text-[10px] text-slate-600">required: {tool.required.join(", ")}</div>
                    )}
                  </td>
                  <td className="td font-mono text-[11px] text-slate-500">
                    {tool.catalogParams.length ? tool.catalogParams.join(", ") : "-"}
                  </td>
                  <td className="td text-[11px]">
                    {Object.keys(tool.conflicts).length === 0 ? (
                      <span className="text-slate-600">-</span>
                    ) : (
                      Object.entries(tool.conflicts).map(([key, types]) => (
                        <div key={key} className="text-rose-400">
                          {key}: {types.join(" / ")}
                        </div>
                      ))
                    )}
                  </td>
                  <td className="td text-right">
                    <button
                      className="btn py-0.5 text-xs"
                      disabled={!tool.schema}
                      onClick={() => void copy(JSON.stringify(tool.schema, null, 2))}
                    >
                      复制
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Section>
    </div>
  );
}
