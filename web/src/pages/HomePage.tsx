import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, type RunListItem, type EnvGroup, type TaskSummary } from "../lib/api";
import { pct, when } from "../lib/format";
import { useApp } from "../store";
import { Badge, Empty, Metric, StatusBadge } from "../components/ui";

export default function HomePage() {
  const system = useApp((s) => s.system);
  const tasks = useApp((s) => s.tasks);
  const [runs, setRuns] = useState<RunListItem[]>([]);
  const [envGroups, setEnvGroups] = useState<EnvGroup[]>([]);
  const [canTrain, setCanTrain] = useState<boolean | null>(null);

  useEffect(() => {
    void api.get<{ runs: RunListItem[] }>("/runs?limit=5").then((data) => setRuns(data.runs)).catch(() => undefined);
    void api
      .get<{ groups: EnvGroup[]; can_train: boolean }>("/env")
      .then((data) => {
        setEnvGroups(data.groups);
        setCanTrain(data.can_train);
      })
      .catch(() => undefined);
  }, []);

  const latest = runs[0];
  const totalRows = tasks.reduce((sum, t) => sum + (t.datasetRows || 0), 0);
  const blocking = envGroups.flatMap((g) => g.items).filter((i) => !i.ok && i.level === "block");

  return (
    <div className="space-y-4">
      <header className="flex items-end justify-between">
        <div>
          <h1 className="text-lg font-semibold text-slate-100">总览</h1>
          <p className="text-xs text-slate-500">下载底座 → 准备数据 → 训练 → 评测 → 导出上架</p>
        </div>
        <div className="flex gap-2">
          <Link to="/tasks" className="btn">
            准备数据
          </Link>
          <Link to="/runs" className="btn btn-primary">
            发起训练
          </Link>
        </div>
      </header>

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <Metric label="任务" value={tasks.length} hint={`共 ${totalRows} 条训练样本`} />
        <Metric
          label="最近一次 run"
          value={latest ? pct(latest.intent_accuracy) : "-"}
          hint={latest ? `${latest.run_id} · ${latest.status}` : "还没有训练记录"}
        />
        <Metric
          label="显存"
          value={system?.env?.vram_total_mb ? `${Math.round(system.env.vram_total_mb / 1024)} GB` : "-"}
          hint={system?.env?.gpu || "未检测到 GPU"}
        />
        <Metric
          label="环境"
          value={canTrain === null ? "…" : canTrain ? "可训练" : `${blocking.length} 项阻断`}
          tone={canTrain ? "text-emerald-400" : "text-rose-400"}
          hint={system?.engine.minimindRepoExists ? "minimind 仓库就绪" : "缺少 minimind 仓库"}
        />
      </div>

      {blocking.length > 0 && (
        <div className="card border-rose-900/70 bg-rose-950/20 p-4">
          <div className="mb-2 text-sm font-medium text-rose-300">环境检查未通过，训练会失败</div>
          <ul className="space-y-1 text-xs text-slate-400">
            {blocking.map((item) => (
              <li key={item.id}>
                <span className="text-rose-400">{item.message}</span>
                {item.command && <code className="ml-2 rounded bg-ink-900 px-1.5 py-0.5 font-mono text-[11px]">{item.command}</code>}
              </li>
            ))}
          </ul>
          <Link to="/settings" className="mt-2 inline-block text-xs text-emerald-400 hover:underline">
            查看完整检测结果 →
          </Link>
        </div>
      )}

      <div className="grid gap-4 lg:grid-cols-2">
        <section className="card">
          <header className="flex items-center justify-between border-b border-ink-500 px-4 py-2.5">
            <h2 className="text-sm font-medium text-slate-300">最近训练</h2>
            <Link to="/runs" className="text-xs text-slate-500 hover:text-slate-300">
              全部 →
            </Link>
          </header>
          {runs.length === 0 ? (
            <Empty title="还没有 run" hint="选一个任务，点「训练」就会在这里出现实时曲线。" />
          ) : (
            <table className="w-full">
              <tbody>
                {runs.map((run) => (
                  <tr key={run.run_id} className="border-b border-ink-600 last:border-0 hover:bg-ink-700/50">
                    <td className="td">
                      <Link to={`/runs/${run.run_id}`} className="font-mono text-xs text-slate-300 hover:text-emerald-400">
                        {run.run_id}
                      </Link>
                      <div className="text-xs text-slate-600">{run.task_id}</div>
                    </td>
                    <td className="td">
                      <StatusBadge status={run.status} />
                    </td>
                    <td className="td text-right text-xs text-slate-400">{pct(run.intent_accuracy)}</td>
                    <td className="td text-right text-xs text-slate-600">{when(run.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </section>

        <section className="card">
          <header className="border-b border-ink-500 px-4 py-2.5">
            <h2 className="text-sm font-medium text-slate-300">任务</h2>
          </header>
          {tasks.length === 0 ? (
            <Empty title="还没有任务" hint="创建一个任务，填写 system prompt、工具表与意图清单。" />
          ) : (
            <table className="w-full">
              <tbody>
                {tasks.map((task) => (
                  <tr key={task.id} className="border-b border-ink-600 last:border-0 hover:bg-ink-700/50">
                    <td className="td">
                      <Link to={`/tasks/${task.id}`} className="text-sm text-slate-200 hover:text-emerald-400">
                        {task.name || task.id}
                      </Link>
                      <div className="text-xs text-slate-600">{task.kind}</div>
                    </td>
                    <td className="td text-right">
                      <Badge tone={task.datasetRows ? "green" : "amber"}>{task.datasetRows} 条</Badge>
                    </td>
                    <td className="td text-right text-xs text-slate-500">
                      {task.pendingReview > 0 ? `待审 ${task.pendingReview}` : `${task.tools} 工具`}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </section>
      </div>

      <TaskHint tasks={tasks} />
    </div>
  );
}

function TaskHint({ tasks }: { tasks: TaskSummary[] }) {
  const pending = tasks.reduce((sum, t) => sum + (t.pendingReview || 0), 0);
  if (pending === 0) return null;
  return (
    <div className="card border-amber-900/60 bg-amber-950/10 px-4 py-3 text-xs text-amber-300">
      有 {pending} 条 LLM 合成样本等待审核，审核通过后才会进入训练集。
      <Link to="/tasks" className="ml-2 underline">
        去审核
      </Link>
    </div>
  );
}
