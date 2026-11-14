import { useEffect, useState } from "react";
import { api, type EnvGroup, type Level } from "../lib/api";
import { useApp } from "../store";
import { Badge, Section } from "../components/ui";

export default function SettingsPage() {
  const system = useApp((s) => s.system);
  const refresh = useApp((s) => s.refresh);
  const notify = useApp((s) => s.notify);
  const [groups, setGroups] = useState<EnvGroup[]>([]);
  const [canTrain, setCanTrain] = useState(false);
  const [busy, setBusy] = useState(false);
  const [token, setToken] = useState(localStorage.getItem("mms.token") || "");

  const load = async (force = false) => {
    setBusy(true);
    try {
      const data = force
        ? await api.post<{ groups: EnvGroup[]; can_train: boolean }>("/env/recheck")
        : await api.get<{ groups: EnvGroup[]; can_train: boolean }>("/env");
      setGroups(data.groups);
      setCanTrain(data.can_train);
    } catch (error) {
      notify("error", (error as Error).message);
    } finally {
      setBusy(false);
    }
  };

  useEffect(() => {
    void load();
  }, []);

  const saveToken = () => {
    if (token) localStorage.setItem("mms.token", token);
    else localStorage.removeItem("mms.token");
    notify("success", "已保存（远程模式下的 Bearer token）");
    void refresh();
  };

  return (
    <div className="space-y-4">
      <header className="flex items-end justify-between">
        <div>
          <h1 className="text-lg font-semibold text-slate-100">设置与自检</h1>
          <p className="text-xs text-slate-500">缺什么、装什么命令、路径在哪，全在这一页。</p>
        </div>
        <button className="btn" disabled={busy} onClick={() => void load(true)}>
          重新检测
        </button>
      </header>

      <Section title="运行环境">
        <div className="grid gap-2 text-xs sm:grid-cols-2 lg:grid-cols-4">
          <Info label="数据目录" value={system?.home || "-"} />
          <Info label="监听" value={system ? `${system.host}:${system.port}${system.remote ? "（远程）" : ""}` : "-"} />
          <Info label="Python" value={String(system?.env.python || "-")} />
          <Info label="torch" value={String(system?.env.torch || "未安装")} />
          <Info label="CUDA" value={String(system?.env.cuda || "-")} />
          <Info label="GPU" value={String(system?.env.gpu || "-")} />
          <Info label="显存" value={system?.env.vram_total_mb ? `${system.env.vram_total_mb} MB` : "-"} />
          <Info label="磁盘可用" value={system?.env.disk_free_gb ? `${system.env.disk_free_gb} GB` : "-"} />
          <Info label="minimind 仓库" value={system?.engine.minimindRepo || "-"} />
          <Info label="llama.cpp" value={system?.engine.llamaCpp || "未配置"} />
        </div>
      </Section>

      <Section title={canTrain ? "依赖检测：可以训练" : "依赖检测：有阻断项"}>
        <div className="space-y-3">
          {groups.map((group) => (
            <div key={group.id}>
              <div className="mb-1 flex items-center gap-2 text-xs">
                <span className="text-slate-400">{group.label}</span>
                <Badge tone={group.ok ? (group.warn ? "amber" : "green") : "rose"}>
                  {group.ok ? (group.warn ? "可用，有提示" : "就绪") : "缺依赖"}
                </Badge>
              </div>
              <table className="w-full">
                <tbody>
                  {group.items.map((item) => (
                    <tr key={item.id} className="border-t border-ink-600">
                      <td className="td w-6">
                        <LevelDot level={item.ok ? "pass" : item.level} />
                      </td>
                      <td className="td text-slate-300">{item.message}</td>
                      <td className="td w-1/2 font-mono text-[11px] text-slate-500">{item.ok ? "" : item.command || ""}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ))}
        </div>
      </Section>

      <Section title="远程访问 token">
        <div className="flex max-w-xl gap-2">
          <input
            className="input font-mono text-xs"
            placeholder="只在 host 不是 127.0.0.1 时需要"
            value={token}
            onChange={(event) => setToken(event.target.value)}
            type="password"
          />
          <button className="btn" onClick={saveToken}>
            保存
          </button>
        </div>
        <p className="mt-2 text-xs text-slate-600">
          服务端 token 来自 <code className="font-mono">config.yaml</code> 的 <code className="font-mono">token</code> 或环境变量{" "}
          <code className="font-mono">MINIMIND_STUDIO_TOKEN</code>；本页保存的是浏览器端要带的 Bearer。
        </p>
      </Section>

      <Section title="配置文件">
        <p className="text-xs text-slate-500">
          编辑 <code className="font-mono">{system?.home}/config.yaml</code> 后重启服务生效：
        </p>
        <pre className="mt-2 rounded bg-ink-900 p-3 font-mono text-[11px] text-slate-400">
{`host: 127.0.0.1
port: 8730
token: null            # 远程模式下必填
minimind_repo: ""       # 留空自动探测，或用 MINIMIND_STUDIO_REPO
llama_cpp_dir: null    # 配了才有 GGUF 导出
llm_endpoint: null     # LLM 合成端点，例 http://127.0.0.1:1234/v1
llm_model: null        # auto = 自动挑 /v1/models 里的第一个
max_workers: 1         # 同时训练数，单卡建议 1
max_queue: 8           # 排队上限，超了返回 429 QUEUE_FULL
infer_timeout_s: 300   # Playground 单次推理超时
probe_timeout_s: 600
train_timeout_s: 14400
eval_timeout_s: 3600
python: null           # 默认用启动服务的解释器`}
        </pre>
      </Section>

      <MaintenanceSection />
    </div>
  );
}

function MaintenanceSection() {
  const notify = useApp((s) => s.notify);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<{ removed: number; bytes: number; skipped: number } | null>(null);

  const run = async (dryRun: boolean) => {
    setBusy(true);
    try {
      const data = await api.post<{ removed: number; bytes: number; skipped: number }>(
        `/maintenance/gc?maxAgeDays=7&dryRun=${dryRun}`,
      );
      setResult(data);
      notify(dryRun ? "info" : "success", `${dryRun ? "可清理" : "已清理"} ${data.removed} 个临时任务目录`);
    } catch (error) {
      notify("error", (error as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <Section title="清理临时数据">
      <p className="text-xs text-slate-500">
        「数据集体检」会给没有任务的数据集造一个 <code className="font-mono">tasks/adhoc-*</code> 目录。
        这里只删 7 天前、没有 task.yaml、也没有 run 引用的目录，正在用的不会被误删。
      </p>
      <div className="mt-3 flex items-center gap-2">
        <button className="btn py-0.5 text-xs" disabled={busy} onClick={() => void run(true)}>
          预演
        </button>
        <button className="btn btn-danger py-0.5 text-xs" disabled={busy} onClick={() => void run(false)}>
          清理临时数据
        </button>
        {result && (
          <span className="text-xs text-slate-500">
            {result.removed} 个目录 · {((result.bytes ?? 0) / 1e6).toFixed(1)} MB · 跳过 {result.skipped} 个
          </span>
        )}
      </div>
    </Section>
  );
}

function Info({ label, value }: { label: string; value: string }) {
  return (
    <div className="min-w-0">
      <div className="text-[11px] uppercase tracking-wide text-slate-600">{label}</div>
      <div className="truncate font-mono text-[11px] text-slate-300" title={value}>
        {value}
      </div>
    </div>
  );
}

function LevelDot({ level }: { level: Level }) {
  const color = level === "pass" ? "bg-emerald-500" : level === "warn" ? "bg-amber-500" : "bg-rose-500";
  return <span className={`inline-block h-2 w-2 rounded-full ${color}`} />;
}
