import { useApp } from "../store";

export default function StatusBar() {
  const system = useApp((s) => s.system);
  const env = system?.env || {};
  const gpu = env.gpu as { name?: string; vramTotalMb?: number; vramFreeMb?: number } | undefined;

  return (
    <footer className="flex shrink-0 items-center gap-4 border-t border-ink-500 bg-ink-800 px-4 py-1.5 text-xs text-slate-500">
      <span className="font-mono">{system ? `v${system.version}` : "连接中…"}</span>
      {gpu?.name && (
        <span>
          {gpu.name}
          {gpu.vramTotalMb ? ` · ${Math.round(gpu.vramTotalMb / 1024)} GB` : ""}
          {gpu.vramFreeMb ? ` · 空闲 ${(gpu.vramFreeMb / 1024).toFixed(1)} GB` : ""}
        </span>
      )}
      <span className="truncate">{system?.home}</span>
      <span className="ml-auto">
        {system?.remote ? "远程模式（需 token）" : "本机"} · {system?.engine.minimindRepoExists ? "minimind ✓" : "minimind ✗"}
      </span>
    </footer>
  );
}
