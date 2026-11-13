import { NavLink } from "react-router-dom";
import type { SystemInfo } from "../lib/api";
import { useApp } from "../store";

const LINKS = [
  { to: "/", label: "总览", icon: "◎" },
  { to: "/models", label: "模型库", icon: "▤" },
  { to: "/tasks", label: "任务与数据", icon: "✎" },
  { to: "/runs", label: "训练运行", icon: "▶" },
  { to: "/publish", label: "导出与发布", icon: "⇪" },
  { to: "/settings", label: "设置", icon: "⚙" },
];

const NO_QUEUE: NonNullable<SystemInfo["queue"]> = [];

export default function Sidebar() {
  const active = useApp((s) => s.system?.activeRun ?? null);
  // zustand v5 用 Object.is 比较选择器结果：这里必须复用同一个空数组引用，
  // 写成 `?? []` 会每次渲染都新建数组，触发无限重渲染。
  const queue = useApp((s) => s.system?.queue ?? NO_QUEUE);

  return (
    <aside className="flex w-56 shrink-0 flex-col border-r border-ink-500 bg-ink-800">
      <div className="border-b border-ink-500 px-4 py-4">
        <div className="text-sm font-semibold tracking-wide text-emerald-400">MiniMind Studio</div>
        <div className="mt-0.5 text-xs text-slate-500">小模型微调流水线</div>
      </div>
      <nav className="flex-1 space-y-1 p-2">
        {LINKS.map((link) => (
          <NavLink
            key={link.to}
            to={link.to}
            end={link.to === "/"}
            className={({ isActive }) =>
              `flex items-center gap-2 rounded-md px-3 py-2 text-sm transition ${
                isActive ? "bg-ink-600 text-emerald-300" : "text-slate-400 hover:bg-ink-700 hover:text-slate-200"
              }`
            }
          >
            <span className="w-4 text-center opacity-70">{link.icon}</span>
            {link.label}
          </NavLink>
        ))}
      </nav>
      {active && (
        <NavLink
          to={`/runs/${active.runId}`}
          className="m-2 rounded-md border border-emerald-800 bg-emerald-950/40 px-3 py-2 text-xs text-emerald-300"
        >
          <div className="flex items-center gap-2">
            <span className="h-2 w-2 animate-pulse rounded-full bg-emerald-400" />
            {active.status}
          </div>
          <div className="mt-1 truncate font-mono text-[11px] text-emerald-500/80">{active.runId}</div>
        </NavLink>
      )}
      {queue.length > 0 && (
        <NavLink
          to="/runs?status=queued"
          className="mx-2 mb-2 rounded-md border border-ink-500 bg-ink-700/50 px-3 py-2 text-xs text-slate-400"
        >
          <div className="flex items-center gap-2">
            <span className="h-2 w-2 rounded-full bg-slate-400" />
            排队 {queue.length} 个
          </div>
          <div className="mt-1 truncate font-mono text-[11px] text-slate-500">
            下一个 {queue[0]?.runId}
          </div>
        </NavLink>
      )}
    </aside>
  );
}
