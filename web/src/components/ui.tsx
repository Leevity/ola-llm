import type { ReactNode } from "react";
import { LEVEL_LABEL, LEVEL_STYLE, STATUS_LABEL, STATUS_STYLE } from "../lib/format";
import type { Level, RunSpec } from "../lib/api";

export function Badge({ children, tone = "slate" }: { children: ReactNode; tone?: string }) {
  const map: Record<string, string> = {
    slate: "bg-slate-700/40 text-slate-300",
    green: "bg-emerald-600/20 text-emerald-300",
    amber: "bg-amber-600/20 text-amber-300",
    rose: "bg-rose-600/20 text-rose-300",
    sky: "bg-sky-600/20 text-sky-300",
  };
  return <span className={`badge ${map[tone] || map.slate}`}>{children}</span>;
}

export function StatusBadge({ status }: { status: RunSpec["status"] }) {
  return <span className={`badge ${STATUS_STYLE[status] || "bg-slate-700/40"}`}>{STATUS_LABEL[status] || status}</span>;
}

export function LevelBadge({ level }: { level: Level }) {
  return <span className={`badge ${LEVEL_STYLE[level]}`}>{LEVEL_LABEL[level]}</span>;
}

export function Metric({
  label,
  value,
  hint,
  tone = "",
}: {
  label: string;
  value: ReactNode;
  hint?: ReactNode;
  tone?: string;
}) {
  return (
    <div className="card px-4 py-3">
      <div className="text-xs uppercase tracking-wide text-slate-500">{label}</div>
      <div className={`mt-1 text-2xl font-semibold ${tone}`}>{value}</div>
      {hint && <div className="mt-0.5 text-xs text-slate-500">{hint}</div>}
    </div>
  );
}

export function Empty({ title, hint, action }: { title: string; hint?: string; action?: ReactNode }) {
  return (
    <div className="card flex flex-col items-center justify-center gap-2 px-6 py-14 text-center">
      <div className="text-sm text-slate-400">{title}</div>
      {hint && <div className="max-w-md text-xs text-slate-600">{hint}</div>}
      {action}
    </div>
  );
}

export function Section({ title, right, children }: { title: string; right?: ReactNode; children: ReactNode }) {
  return (
    <section className="card overflow-hidden">
      <header className="flex items-center justify-between border-b border-ink-500 px-4 py-2.5">
        <h2 className="text-sm font-medium text-slate-300">{title}</h2>
        {right}
      </header>
      <div className="p-4">{children}</div>
    </section>
  );
}

export function Loading({ text = "加载中…" }: { text?: string }) {
  return <div className="px-2 py-6 text-sm text-slate-500">{text}</div>;
}
