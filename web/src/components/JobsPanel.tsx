import { useCallback, useEffect, useState } from "react";
import { api, type PublishJob } from "../lib/api";
import { when } from "../lib/format";
import { useApp } from "../store";
import { Section } from "../components/ui";

const STATE_LABEL: Record<string, string> = {
  queued: "排队",
  running: "进行中",
  done: "完成",
  failed: "失败",
  cancelled: "已取消",
};

const STATE_TONE: Record<string, string> = {
  queued: "text-slate-400",
  running: "text-sky-300",
  done: "text-emerald-400",
  failed: "text-rose-400",
  cancelled: "text-amber-300",
};

function stamp(seconds?: number | null): string {
  if (!seconds) return "-";
  return when(new Date(seconds * 1000).toISOString());
}

/** 导出/发布作业列表：数据来自 `exports/jobs.json`，重启进程也还在。 */
export function JobsPanel({ runId, limit = 20 }: { runId?: string; limit?: number }) {
  const notify = useApp((s) => s.notify);
  const [jobs, setJobs] = useState<PublishJob[]>([]);
  const [busy, setBusy] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const query = new URLSearchParams();
      if (runId) query.set("runId", runId);
      query.set("limit", String(limit));
      const data = await api.get<{ jobs: PublishJob[] }>(`/publish?${query.toString()}`);
      setJobs(data.jobs);
    } catch (error) {
      notify("error", (error as Error).message);
    }
  }, [runId, limit, notify]);

  useEffect(() => {
    void load();
    const timer = window.setInterval(() => void load(), 5000);
    return () => window.clearInterval(timer);
  }, [load]);

  const cancel = async (jobId: string) => {
    setBusy(jobId);
    try {
      await api.post(`/publish/${jobId}/cancel`);
      notify("success", "已取消");
      await load();
    } catch (error) {
      notify("error", (error as Error).message);
    } finally {
      setBusy(null);
    }
  };

  return (
    <Section
      title={`作业（${jobs.length}）`}
      right={
        <button className="btn py-0.5 text-xs" onClick={() => void load()}>
          刷新
        </button>
      }
    >
      {jobs.length === 0 ? (
        <div className="text-sm text-slate-500">还没有导出或发布作业</div>
      ) : (
        <div className="max-h-72 overflow-auto">
          <table className="w-full">
            <thead>
              <tr>
                <th className="th">作业</th>
                <th className="th">状态</th>
                <th className="th">目标</th>
                <th className="th">开始</th>
                <th className="th"></th>
              </tr>
            </thead>
            <tbody>
              {jobs.map((job) => (
                <tr key={job.jobId} className="border-t border-ink-600">
                  <td className="td">
                    <div className="font-mono text-[11px] text-slate-300">{job.jobId}</div>
                    <div className="text-[11px] text-slate-600">
                      {job.kind === "export" ? `导出 ${job.formats?.join(",") || ""}` : "发布"} · {job.runId}
                    </div>
                  </td>
                  <td className={`td text-xs ${STATE_TONE[job.state] || "text-slate-400"}`}>
                    {STATE_LABEL[job.state] || job.state}
                    {job.error && (
                      <div className="text-[11px] text-rose-400/80" title={job.error}>
                        {job.error.slice(0, 60)}
                      </div>
                    )}
                  </td>
                  <td className="td text-[11px] text-slate-500">
                    {job.url ? (
                      <a className="text-sky-300 hover:underline" href={job.url} target="_blank" rel="noreferrer">
                        {job.repo || job.url}
                      </a>
                    ) : job.kind === "export" ? (
                      `${job.files?.length ?? 0} 个文件`
                    ) : (
                      job.repo || "-"
                    )}
                  </td>
                  <td className="td text-[11px] text-slate-600">{stamp(job.startedAt)}</td>
                  <td className="td text-right">
                    {job.state === "running" && (
                      <button className="btn btn-danger py-0.5 text-xs" disabled={busy === job.jobId} onClick={() => void cancel(job.jobId)}>
                        取消
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Section>
  );
}

export default JobsPanel;
