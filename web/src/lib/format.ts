import type { Level, RunSpec } from "./api";

export function bytes(value?: number | null): string {
  if (value === null || value === undefined) return "-";
  if (value < 1024) return `${value} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let size = value / 1024;
  let index = 0;
  while (size >= 1024 && index < units.length - 1) {
    size /= 1024;
    index += 1;
  }
  return `${size.toFixed(size >= 10 ? 0 : 1)} ${units[index]}`;
}

export function pct(value?: number | null, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "-";
  return `${(value * 100).toFixed(digits)}%`;
}

export function duration(seconds?: number | null): string {
  if (!seconds || seconds < 0) return "-";
  const total = Math.round(seconds);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  if (h) return `${h}h${String(m).padStart(2, "0")}m`;
  if (m) return `${m}m${String(s).padStart(2, "0")}s`;
  return `${s}s`;
}

export function when(iso?: string | null): string {
  if (!iso) return "-";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  const diff = (Date.now() - date.getTime()) / 1000;
  if (diff < 60) return "刚刚";
  if (diff < 3600) return `${Math.floor(diff / 60)} 分钟前`;
  if (diff < 86400) return `${Math.floor(diff / 3600)} 小时前`;
  return date.toLocaleString("zh-CN", { hour12: false });
}

export const STATUS_STYLE: Record<RunSpec["status"], string> = {
  queued: "bg-slate-700/40 text-slate-300",
  preparing: "bg-sky-700/30 text-sky-300",
  training: "bg-emerald-700/30 text-emerald-300",
  evaluating: "bg-indigo-700/30 text-indigo-300",
  done: "bg-emerald-600/25 text-emerald-300",
  failed: "bg-rose-700/30 text-rose-300",
  cancelled: "bg-amber-700/30 text-amber-300",
};

export const STATUS_LABEL: Record<string, string> = {
  queued: "排队",
  preparing: "准备",
  training: "训练",
  evaluating: "评测",
  done: "完成",
  failed: "失败",
  cancelled: "已取消",
};

export const LEVEL_STYLE: Record<Level, string> = {
  pass: "bg-emerald-600/20 text-emerald-300",
  warn: "bg-amber-600/20 text-amber-300",
  block: "bg-rose-600/20 text-rose-300",
};

export const LEVEL_LABEL: Record<Level, string> = {
  pass: "通过",
  warn: "警告",
  block: "阻断",
};

export function stageIndex(stage?: string): number {
  const order = ["preparing", "training", "evaluating", "done"];
  return order.indexOf(stage || "");
}
