import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, type ModelEntry, type SystemInfo } from "../lib/api";
import { bytes } from "../lib/format";
import { useApp } from "../store";
import { Badge, Empty, Section } from "../components/ui";

export default function ModelsPage() {
  const system = useApp((s) => s.system);
  const notify = useApp((s) => s.notify);
  const [models, setModels] = useState<ModelEntry[]>([]);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState<string | null>(null);
  const [path, setPath] = useState("");
  const [repo, setRepo] = useState("jingyaogong/minimind-3");
  const [source, setSource] = useState<"hf" | "modelscope">("modelscope");

  const load = async () => {
    setLoading(true);
    try {
      const data = await api.get<{ models: ModelEntry[]; home: string }>("/models");
      setModels(data.models);
    } catch (error) {
      notify("error", (error as Error).message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void load();
  }, []);

  const importLocal = async () => {
    if (!path.trim()) return;
    setBusy("import");
    try {
      await api.post("/models/import", { path: path.trim(), linked: true });
      setPath("");
      notify("success", "已登记本地底座");
      await load();
    } catch (error) {
      notify("error", (error as Error).message);
    } finally {
      setBusy(null);
    }
  };

  const download = async () => {
    setBusy("download");
    try {
      await api.post("/models/download", { source, repo });
      notify("success", "下载完成");
      await load();
    } catch (error) {
      notify("error", (error as Error).message);
    } finally {
      setBusy(null);
    }
  };

  const remove = async (id: string) => {
    if (!window.confirm(`删除底座 ${id}？`)) return;
    setBusy(id);
    try {
      await api.del(`/models/${id}`);
      notify("success", "已删除");
      await load();
    } catch (error) {
      notify("error", (error as Error).message);
    } finally {
      setBusy(null);
    }
  };

  const convert = async (id: string) => {
    setBusy(id);
    try {
      const result = await api.post<{ convert: { paramsM?: number } }>(`/models/${id}/convert`);
      notify("success", `已转换为原生 .pth（${result.convert?.paramsM ?? "?"} M 参数）`);
      await load();
    } catch (error) {
      notify("error", (error as Error).message);
    } finally {
      setBusy(null);
    }
  };

  return (
    <div className="space-y-4">
      <header>
        <h1 className="text-lg font-semibold text-slate-100">模型库</h1>
        <p className="text-xs text-slate-500">底座可以指向任意目录（linked，不复制权重）；训练只认 .pth 或 transformers 目录。</p>
      </header>

      <Section title={`已登记（${models.length}）`}>
        {loading ? (
          <div className="text-sm text-slate-500">加载中…</div>
        ) : models.length === 0 ? (
          <Empty
            title="还没有登记底座"
            hint="可以直接登记 D:\llm\models\minimind-3，或从 ModelScope / Hugging Face 下载。"
          />
        ) : (
          <table className="w-full">
            <thead>
              <tr>
                <th className="th">名称</th>
                <th className="th">格式</th>
                <th className="th text-right">体积</th>
                <th className="th">来源</th>
                <th className="th text-right">被引用</th>
                <th className="th"></th>
              </tr>
            </thead>
            <tbody>
              {models.map((model) => (
                <tr key={model.id} className="border-t border-ink-600">
                  <td className="td">
                    <div className="text-slate-200">{model.name}</div>
                    <div className="max-w-md truncate font-mono text-[11px] text-slate-600" title={model.path}>
                      {model.path}
                    </div>
                  </td>
                  <td className="td">
                    <Badge tone={model.format === "minimind_pth" ? "green" : "sky"}>{model.format}</Badge>
                  </td>
                  <td className="td text-right text-xs text-slate-400">{bytes(model.bytes)}</td>
                  <td className="td text-xs text-slate-500">
                    {model.source}
                    {model.linked ? " · linked" : ""}
                    {model.exists ? "" : " · 路径丢失"}
                  </td>
                  <td className="td text-right text-xs text-slate-500">{model.referencedBy.length || "-"}</td>
                  <td className="td text-right">
                    <div className="flex justify-end gap-1">
                      {model.format === "transformers" && (
                        <button className="btn py-0.5 text-xs" disabled={busy === model.id} onClick={() => void convert(model.id)}>
                          转原生 .pth
                        </button>
                      )}
                      <button
                        className="btn btn-danger py-0.5 text-xs"
                        disabled={busy === model.id || model.referencedBy.length > 0}
                        title={model.referencedBy.length ? "被 run 引用，不能删除" : ""}
                        onClick={() => void remove(model.id)}
                      >
                        删除
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Section>

      <div className="grid gap-4 lg:grid-cols-2">
        <Section title="登记本地目录">
          <div className="space-y-2">
            <label className="label">绝对路径（transformers 目录，或 .pth 文件）</label>
            <input
              className="input font-mono text-xs"
              placeholder={system?.engine.minimindRepo ? "D:\\llm\\models\\minimind-3" : "D:\\path\\to\\model"}
              value={path}
              onChange={(event) => setPath(event.target.value)}
            />
            <button className="btn btn-primary" disabled={busy === "import" || !path.trim()} onClick={() => void importLocal()}>
              登记（linked，不复制）
            </button>
            <p className="text-xs text-slate-600">
              训练底座推荐先「转原生 .pth」：minimind 引擎读 .pth 最快，也不需要 peft。
            </p>
          </div>
        </Section>

        <Section title="从平台下载">
          <div className="space-y-2">
            <div className="flex gap-2">
              <select className="input w-40" value={source} onChange={(event) => setSource(event.target.value as "hf" | "modelscope")}>
                <option value="modelscope">ModelScope</option>
                <option value="hf">Hugging Face</option>
              </select>
              <input className="input flex-1 font-mono text-xs" value={repo} onChange={(event) => setRepo(event.target.value)} />
            </div>
            <button className="btn" disabled={busy === "download" || !repo.trim()} onClick={() => void download()}>
              下载
            </button>
            <p className="text-xs text-slate-600">
              已配置的 minimind 仓库：<span className="font-mono">{system?.engine.minimindRepo || "-"}</span>
            </p>
          </div>
        </Section>
      </div>

      {system && !system.engine.minimindRepoExists && (
        <div className="card border-amber-900/60 bg-amber-950/10 px-4 py-3 text-xs text-amber-300">
          未检测到 minimind 仓库（需要 <code className="font-mono">model/model_minimind.py</code>）。
          <Link to="/settings" className="ml-1 underline">
            去设置里配置路径
          </Link>
        </div>
      )}
    </div>
  );
}

export function useSystem(): SystemInfo | null {
  return useApp((s) => s.system);
}
