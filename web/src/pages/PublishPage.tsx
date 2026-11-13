import { useCallback, useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { api, type FormatState, type RunListItem } from "../lib/api";
import { bytes, when } from "../lib/format";
import { useApp } from "../store";
import { Badge, Empty, Section } from "../components/ui";
import JobsPanel from "../components/JobsPanel";

interface ManifestPreview {
  manifest: Record<string, any>;
  problems: string[];
}

export default function PublishPage() {
  const [params, setParams] = useSearchParams();
  const notify = useApp((s) => s.notify);
  const runId = params.get("runId") || "";

  const [runs, setRuns] = useState<RunListItem[]>([]);
  const [formats, setFormats] = useState<FormatState[]>([]);
  const [manifest, setManifest] = useState<ManifestPreview | null>(null);
  const [archive, setArchive] = useState<{ path: string; bytes: number; sha256: string; files: number } | null>(null);
  const [target, setTarget] = useState<"huggingface" | "modelscope">("huggingface");
  const [repo, setRepo] = useState("");
  const [tokenEnv, setTokenEnv] = useState("HF_TOKEN");
  const [privateRepo, setPrivateRepo] = useState(true);
  const [busy, setBusy] = useState<string | null>(null);
  const [chosen, setChosen] = useState<string[]>(["lora", "merged"]);

  const loadRuns = useCallback(async () => {
    try {
      const data = await api.get<{ runs: RunListItem[] }>("/runs?status=done&limit=100");
      setRuns(data.runs);
      if (!runId && data.runs.length > 0) {
        setParams({ runId: data.runs[0].run_id }, { replace: true });
      }
    } catch (error) {
      notify("error", (error as Error).message);
    }
  }, [runId, setParams, notify]);

  const loadRun = useCallback(async () => {
    if (!runId) return;
    try {
      const data = await api.get<{ formats: FormatState[] }>(`/runs/${runId}/exports`);
      setFormats(data.formats);
      const ready = data.formats.filter((f) => f.available).map((f) => f.format);
      setChosen((prev) => (prev.length ? prev.filter((f) => ready.includes(f)) : ready.slice(0, 2)));
    } catch (error) {
      notify("error", (error as Error).message);
    }
  }, [runId, notify]);

  const loadManifest = useCallback(async () => {
    if (!runId) return;
    try {
      const data = await api.get<ManifestPreview>(`/runs/${runId}/manifest`);
      setManifest(data);
    } catch {
      setManifest(null);
    }
  }, [runId]);

  useEffect(() => {
    void loadRuns();
  }, [loadRuns]);

  useEffect(() => {
    void loadRun();
    void loadManifest();
    setArchive(null);
  }, [loadRun, loadManifest]);

  const startExport = async () => {
    if (!runId || chosen.length === 0) return;
    setBusy("export");
    try {
      await api.post(`/runs/${runId}/exports`, { formats: chosen });
      notify("success", "导出已开始，进度在 run 详情页的事件流里");
      window.setTimeout(() => {
        void loadRun();
        void loadManifest();
      }, 1500);
    } catch (error: any) {
      notify("error", error.message);
    } finally {
      setBusy(null);
    }
  };

  const makeArchive = async () => {
    setBusy("archive");
    try {
      const result = await api.post<{ path: string; bytes: number; sha256: string; files: number }>(
        `/runs/${runId}/archive`,
      );
      setArchive(result);
      await loadManifest();
      notify("success", `已打包 ${result.files} 个文件`);
    } catch (error: any) {
      notify("error", error.message);
    } finally {
      setBusy(null);
    }
  };

  const publish = async () => {
    if (!runId || !repo.trim()) return;
    setBusy("publish");
    try {
      const result = await api.post<{ jobId: string }>(`/runs/${runId}/publish`, {
        target,
        repo: repo.trim(),
        tokenEnv,
        private: privateRepo,
      });
      notify("success", `发布任务已启动：${result.jobId}`);
      const poll = window.setInterval(async () => {
        try {
          const job = await api.get<{ state: string; url?: string; error?: string }>(`/publish/${result.jobId}`);
          if (job.state !== "running") {
            window.clearInterval(poll);
            notify(job.state === "done" ? "success" : "error", job.state === "done" ? `已发布：${job.url}` : job.error || "发布失败");
          }
        } catch {
          window.clearInterval(poll);
        }
      }, 2000);
    } catch (error: any) {
      notify("error", error.message);
    } finally {
      setBusy(null);
    }
  };

  const problems = manifest?.problems || [];

  return (
    <div className="space-y-4">
      <header className="flex flex-wrap items-end justify-between gap-2">
        <div>
          <h1 className="text-lg font-semibold text-slate-100">导出与发布</h1>
          <p className="text-xs text-slate-500">四件套导出 → manifest 校验 → zip → 直传 HF / ModelScope。</p>
        </div>
        <select className="input w-72 text-xs" value={runId} onChange={(event) => setParams({ runId: event.target.value })}>
          <option value="">选择已完成的 run</option>
          {runs.map((run) => (
            <option key={run.run_id} value={run.run_id}>
              {run.run_id} · {run.task_id} · {((run.intent_accuracy ?? 0) * 100).toFixed(1)}%
            </option>
          ))}
        </select>
      </header>

      {!runId ? (
        <Empty title="先选一个已完成的 run" hint="只有 status=done 的 run 才有权重与评测报告。" action={<Link to="/runs" className="btn">去训练</Link>} />
      ) : (
        <>
          <Section title="导出格式">
            <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
              {formats.map((item) => (
                <label
                  key={item.format}
                  className={`cursor-pointer rounded border px-3 py-2 text-sm ${
                    item.available ? "border-ink-500 hover:border-slate-500" : "border-ink-600 opacity-60"
                  }`}
                >
                  <div className="flex items-center gap-2">
                    <input
                      type="checkbox"
                      disabled={!item.available}
                      checked={chosen.includes(item.format)}
                      onChange={(event) =>
                        setChosen((prev) =>
                          event.target.checked ? [...prev, item.format] : prev.filter((f) => f !== item.format),
                        )
                      }
                    />
                    <span className="text-slate-200">{item.label}</span>
                    <span className="ml-auto font-mono text-[10px] text-slate-600">{item.format}</span>
                  </div>
                  <div className="mt-1 text-[11px] text-slate-500">
                    {item.reason || (item.state === "done" ? `完成 · ${bytes(item.bytes)}` : item.state)}
                  </div>
                </label>
              ))}
            </div>
            <div className="mt-3 flex gap-2">
              <button className="btn btn-primary" disabled={busy === "export" || chosen.length === 0} onClick={() => void startExport()}>
                开始导出
              </button>
              <button className="btn" disabled={busy === "archive"} onClick={() => void makeArchive()}>
                打包 zip（含 manifest）
              </button>
              <Link to={`/runs/${runId}`} className="btn">
                看导出进度
              </Link>
            </div>
            {archive && (
              <div className="mt-3 rounded bg-ink-900 px-3 py-2 font-mono text-[11px] text-slate-400">
                {archive.path} · {bytes(archive.bytes)} · {archive.files} 个文件 · sha256 {archive.sha256.slice(0, 16)}
              </div>
            )}
          </Section>

          <div className="grid gap-4 lg:grid-cols-2">
            <Section title="manifest 预览">
              {!manifest ? (
                <div className="text-sm text-slate-500">还没有 manifest</div>
              ) : (
                <>
                  {problems.length > 0 ? (
                    <ul className="mb-2 space-y-1 text-xs text-rose-400">
                      {problems.map((problem) => (
                        <li key={problem}>· {problem}</li>
                      ))}
                    </ul>
                  ) : (
                    <div className="mb-2 text-xs text-emerald-400">校验通过：文件齐全、sha256 匹配、无敏感文件</div>
                  )}
                  <pre className="max-h-80 overflow-auto whitespace-pre-wrap rounded bg-ink-900 p-2 font-mono text-[11px] text-slate-400">
                    {JSON.stringify(
                      {
                        name: manifest.manifest.name,
                        version: manifest.manifest.version,
                        base: manifest.manifest.base,
                        training: manifest.manifest.training,
                        eval: manifest.manifest.eval,
                        gate: manifest.manifest.gate,
                        files: (manifest.manifest.files as any[]).map((f) => `${f.path} (${f.bytes})`),
                        tools_sha256: manifest.manifest.tools_sha256?.slice(0, 16),
                      },
                      null,
                      2,
                    )}
                  </pre>
                </>
              )}
            </Section>

            <Section title="直传平台">
              <div className="space-y-2">
                <div className="flex gap-2">
                  <select
                    className="input w-40"
                    value={target}
                    onChange={(event) => {
                      const value = event.target.value as "huggingface" | "modelscope";
                      setTarget(value);
                      setTokenEnv(value === "huggingface" ? "HF_TOKEN" : "MODELSCOPE_API_TOKEN");
                    }}
                  >
                    <option value="huggingface">Hugging Face</option>
                    <option value="modelscope">ModelScope</option>
                  </select>
                  <input
                    className="input flex-1 font-mono text-xs"
                    placeholder="用户名/仓库名"
                    value={repo}
                    onChange={(event) => setRepo(event.target.value)}
                  />
                </div>
                <div className="flex gap-2">
                  <input
                    className="input flex-1 font-mono text-xs"
                    value={tokenEnv}
                    onChange={(event) => setTokenEnv(event.target.value)}
                  />
                  <label className="flex items-center gap-1 text-xs text-slate-400">
                    <input type="checkbox" checked={privateRepo} onChange={(event) => setPrivateRepo(event.target.checked)} />
                    私有仓库
                  </label>
                </div>
                <button className="btn btn-primary" disabled={busy === "publish" || !repo.trim() || problems.length > 0} onClick={() => void publish()}>
                  上传
                </button>
                <p className="text-xs text-slate-600">
                  token 只从<b>环境变量</b>读取（这里是变量名，不是 token 本身），不会写进配置或日志。
                  上传前会再次校验 manifest，缺文件或含 console.log 直接拒绝。
                </p>
                <div className="text-[11px] text-slate-600">
                  <div>
                    Hugging Face：<code className="font-mono">set HF_TOKEN=hf_xxx</code>
                  </div>
                  <div>
                    ModelScope：<code className="font-mono">set MODELSCOPE_API_TOKEN=ms_xxx</code>
                  </div>
                </div>
              </div>
            </Section>
          </div>

          <div className="text-xs text-slate-600">
            manifest 生成于 {when(manifest?.manifest?.created_at)} · run {runId}
          </div>
          <div className="flex gap-1">
            {formats.map((item) => (
              <Badge key={item.format} tone={item.state === "done" ? "green" : item.state === "failed" ? "rose" : "slate"}>
                {item.format}:{item.state}
              </Badge>
            ))}
          </div>

          <JobsPanel runId={runId} />
        </>
      )}
    </div>
  );
}
