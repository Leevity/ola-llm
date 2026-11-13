import { useCallback, useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { api, type RunListItem, type TaskSummary } from "../lib/api";
import { pct, when } from "../lib/format";
import { useApp } from "../store";
import { Empty, LevelBadge, StatusBadge } from "../components/ui";

const STATUSES = ["", "training", "evaluating", "done", "failed", "cancelled"];

export default function RunsPage() {
  const [params, setParams] = useSearchParams();
  const notify = useApp((s) => s.notify);
  const refresh = useApp((s) => s.refresh);
  const [runs, setRuns] = useState<RunListItem[]>([]);
  const [tasks, setTasks] = useState<TaskSummary[]>([]);
  const [compare, setCompare] = useState<string[]>([]);
  const [queue, setQueue] = useState<Array<{ runId: string; position: number; taskId: string }>>([]);
  const [loading, setLoading] = useState(true);
  const status = params.get("status") || "";
  const taskId = params.get("taskId") || "";

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const query = new URLSearchParams();
      if (status) query.set("status", status);
      if (taskId) query.set("taskId", taskId);
      const data = await api.get<{ runs: RunListItem[]; queue?: Array<{ runId: string; position: number; taskId: string }> }>(
        `/runs?${query.toString()}`,
      );
      setRuns(data.runs);
      setQueue(data.queue || []);
    } catch (error) {
      notify("error", (error as Error).message);
    } finally {
      setLoading(false);
    }
  }, [status, taskId, notify]);

  useEffect(() => {
    void load();
  }, [load]);

  useEffect(() => {
    void api.get<{ tasks: TaskSummary[] }>("/tasks").then((data) => setTasks(data.tasks)).catch(() => undefined);
  }, []);

  const setFilter = (key: string, value: string) => {
    const next = new URLSearchParams(params);
    if (value) next.set(key, value);
    else next.delete(key);
    setParams(next, { replace: true });
  };

  const toggleCompare = (runId: string) => {
    setCompare((prev) => {
      if (prev.includes(runId)) return prev.filter((id) => id !== runId);
      const next = [...prev, runId];
      return next.length > 2 ? next.slice(next.length - 2) : next;
    });
  };

  const remove = async (runId: string) => {    if (!window.confirm(`删除 run ${runId}？目录会整体删除，权重与报告一起删掉。`)) return;
    try {
      const result = await api.del<{ removedBytes: number }>(`/runs/${runId}`);
      notify("success", `已删除，释放 ${(result.removedBytes / 1e6).toFixed(1)} MB`);
      await load();
      await refresh();
    } catch (error) {
      notify("error", (error as Error).message);
    }
  };

  return (
    <div className="space-y-4">
      <header className="flex flex-wrap items-end justify-between gap-2">
        <div>
          <h1 className="text-lg font-semibold text-slate-100">训练运行</h1>
          <p className="text-xs text-slate-500">点击一行查看实时 loss、日志与评测报告；勾选两条已完成的 run 可以直接对比。有 run 在跑时新提交会排队。</p>
        </div>
        <div className="flex gap-2">
          {compare.length === 2 && (
            <Link className="btn btn-primary" to={`/runs/compare?a=${compare[0]}&b=${compare[1]}`}>
              对比选中的两条
            </Link>
          )}
          <select className="input w-40 text-xs" value={taskId} onChange={(event) => setFilter("taskId", event.target.value)}>
            <option value="">全部任务</option>
            {tasks.map((task) => (
              <option key={task.id} value={task.id}>
                {task.name || task.id}
              </option>
            ))}
          </select>
          <select className="input w-32 text-xs" value={status} onChange={(event) => setFilter("status", event.target.value)}>
            {STATUSES.map((value) => (
              <option key={value} value={value}>
                {value || "全部状态"}
              </option>
            ))}
          </select>
          <button className="btn" onClick={() => void load()}>
            刷新
          </button>
        </div>
      </header>

      {queue.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 rounded border border-ink-500 bg-ink-800 px-3 py-2 text-xs text-slate-400">
          <span className="rounded-full bg-slate-700/60 px-2 py-0.5 text-slate-300">排队中（{queue.length}）</span>
          {queue.map((item) => (
            <Link key={item.runId} to={`/runs/${item.runId}`} className="font-mono text-[11px] text-slate-400 hover:text-emerald-400">
              #{item.position} {item.runId}
            </Link>
          ))}
          <span className="text-slate-600">一次只跑一个，前面的结束后自动开下一个。</span>
        </div>
      )}

      {loading && runs.length === 0 ? (
        <div className="text-sm text-slate-500">加载中…</div>
      ) : runs.length === 0 ? (
        <Empty title="没有匹配的 run" hint="去任务详情页点「开始训练」。" action={<Link to="/tasks" className="btn btn-primary">选择任务</Link>} />
      ) : (
        <div className="card overflow-hidden">
          <table className="w-full">
            <thead>
              <tr>
                <th className="th w-8"></th>
                <th className="th">run</th>
                <th className="th">状态</th>
                <th className="th text-right">意图准确率</th>
                <th className="th text-right">参数匹配</th>
                <th className="th text-right">训练配置</th>
                <th className="th">体检</th>
                <th className="th text-right">开始</th>
                <th className="th"></th>
              </tr>
            </thead>
            <tbody>
              {runs.map((run) => (
                <tr key={run.run_id} className="border-t border-ink-600 hover:bg-ink-700/40">
                  <td className="td">
                    <input
                      type="checkbox"
                      checked={compare.includes(run.run_id)}
                      disabled={run.status !== "done"}
                      title={run.status === "done" ? "勾选两条可对比" : "只有已完成的 run 能对比"}
                      onChange={() => toggleCompare(run.run_id)}
                    />
                  </td>
                  <td className="td">
                    <Link to={`/runs/${run.run_id}`} className="font-mono text-xs text-slate-200 hover:text-emerald-400">
                      {run.run_id}
                    </Link>
                    <div className="text-[11px] text-slate-600">
                      {run.task_id} · {run.base_name} · {run.engine}
                    </div>
                  </td>
                  <td className="td">
                    <StatusBadge status={run.status} />
                    {run.error_code && (
                      <div className="mt-0.5 text-[11px] text-rose-400" title={run.error_message || ""}>
                        {run.error_code}
                      </div>
                    )}
                  </td>
                  <td className="td text-right text-sm text-slate-200">{pct(run.intent_accuracy)}</td>
                  <td className={`td text-right text-sm ${(run.param_exact ?? 0) < 0.5 ? "text-amber-400" : "text-slate-200"}`}>
                    {pct(run.param_exact)}
                  </td>
                  <td className="td text-right text-[11px] text-slate-500">
                    {run.rows} 条 · {run.epochs}ep · bs{run.batch_size} · seq{run.max_seq_len}
                  </td>
                  <td className="td">{run.health ? <LevelBadge level={run.health} /> : <span className="text-xs text-slate-600">-</span>}</td>
                  <td className="td text-right text-xs text-slate-600" title={run.created_at}>
                    {when(run.created_at)}
                  </td>
                  <td className="td text-right">
                    <div className="flex justify-end gap-1">
                      {run.status === "done" && (
                        <Link className="btn py-0.5 text-xs" to={`/publish?runId=${run.run_id}`}>
                          导出
                        </Link>
                      )}
                      <button className="btn btn-danger py-0.5 text-xs" onClick={() => void remove(run.run_id)}>
                        删除
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <p className="text-xs text-slate-600">训练中列表每 30 秒自动刷新；实时曲线与日志在详情页通过 SSE 推送。</p>
    </div>
  );
}
