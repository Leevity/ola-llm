import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, type TaskSummary } from "../lib/api";
import { when } from "../lib/format";
import { useApp } from "../store";
import { Badge, Empty, Section } from "../components/ui";

const TEMPLATE = `id: my-router
name: 我的意图路由
kind: tool_call_router
base: minimind-3
system_prompt_file: system.txt
tools_file: tools.json
catalog_file: catalog.md
generation:
  mode: template
  variants_per_intent: 12
  param_samples_per_intent: 8
  unknown_min: 10
checks:
  min_intent_accuracy: 0.90
  min_param_exact: 0.70
  max_parse_failure: 0.02
  min_per_intent_samples: 8
  max_length_ratio: 0.90
`;

export default function TasksPage() {
  const tasks = useApp((s) => s.tasks);
  const refresh = useApp((s) => s.refresh);
  const notify = useApp((s) => s.notify);
  const [yaml, setYaml] = useState(TEMPLATE);
  const [creating, setCreating] = useState(false);
  const [list, setList] = useState<TaskSummary[]>(tasks);

  useEffect(() => {
    void api
      .get<{ tasks: TaskSummary[] }>("/tasks")
      .then((data) => setList(data.tasks))
      .catch((error: Error) => notify("error", error.message));
  }, [notify]);

  const create = async () => {
    setCreating(true);
    try {
      await api.post("/tasks", { yaml });
      notify("success", "任务已创建");
      await refresh();
      const data = await api.get<{ tasks: TaskSummary[] }>("/tasks");
      setList(data.tasks);
    } catch (error) {
      notify("error", (error as Error).message);
    } finally {
      setCreating(false);
    }
  };

  return (
    <div className="space-y-4">
      <header>
        <h1 className="text-lg font-semibold text-slate-100">任务与数据</h1>
        <p className="text-xs text-slate-500">任务 = system prompt + 工具表（契约）+ 意图清单 + 检查阈值。</p>
      </header>

      <Section title={`任务（${list.length}）`}>
        {list.length === 0 ? (
          <Empty title="还没有任务" hint="在下方粘贴一份 task.yaml 即可创建；system.txt / tools.json 可以稍后在详情页编辑。" />
        ) : (
          <table className="w-full">
            <thead>
              <tr>
                <th className="th">任务</th>
                <th className="th text-right">样本</th>
                <th className="th text-right">待审</th>
                <th className="th">生成方式</th>
                <th className="th text-right">更新</th>
              </tr>
            </thead>
            <tbody>
              {list.map((task) => (
                <tr key={task.id} className="border-t border-ink-600 hover:bg-ink-700/40">
                  <td className="td">
                    <Link to={`/tasks/${task.id}`} className="text-slate-200 hover:text-emerald-400">
                      {task.name || task.id}
                    </Link>
                    <div className="font-mono text-[11px] text-slate-600">
                      {task.id} · {task.kind} · {task.tools} 工具
                    </div>
                  </td>
                  <td className="td text-right">
                    <Badge tone={task.datasetRows >= 100 ? "green" : task.datasetRows > 0 ? "amber" : "rose"}>
                      {task.datasetRows}
                    </Badge>
                  </td>
                  <td className="td text-right text-xs text-slate-400">{task.pendingReview || "-"}</td>
                  <td className="td text-xs text-slate-500">{task.generationMode}</td>
                  <td className="td text-right text-xs text-slate-600">{when(task.updatedAt)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Section>

      <Section title="新建任务（粘贴 task.yaml）">
        <textarea
          className="input h-64 font-mono text-xs leading-relaxed"
          value={yaml}
          spellCheck={false}
          onChange={(event) => setYaml(event.target.value)}
        />
        <div className="mt-2 flex items-center gap-2">
          <button className="btn btn-primary" disabled={creating} onClick={() => void create()}>
            创建任务
          </button>
          <span className="text-xs text-slate-600">
            创建后会复制内置模板的 system.txt / tools.json；也可用 <code>files:</code> 内联。
          </span>
        </div>
      </Section>
    </div>
  );
}
