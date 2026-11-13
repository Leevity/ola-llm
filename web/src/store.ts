import { create } from "zustand";
import { api, type SystemInfo, type TaskSummary } from "./lib/api";

interface AppState {
  system: SystemInfo | null;
  tasks: TaskSummary[];
  toast: { kind: "info" | "error" | "success"; text: string } | null;
  loading: boolean;
  /** silent = 后台轮询：不闪 loading，也不因一次网络抖动弹错误 toast 干扰用户 */
  refresh: (silent?: boolean) => Promise<void>;
  notify: (kind: "info" | "error" | "success", text: string) => void;
  clearToast: () => void;
}

export const useApp = create<AppState>((set, get) => ({
  system: null,
  tasks: [],
  toast: null,
  loading: false,
  refresh: async (silent = false) => {
    if (!silent) set({ loading: true });
    try {
      const [system, tasks] = await Promise.all([api.get<SystemInfo>("/system"), api.get<{ tasks: TaskSummary[] }>("/tasks")]);
      set({ system, tasks: tasks.tasks, loading: false });
    } catch (error) {
      if (silent) return; // 保留上一次的状态，SSE 会自行处理断线重连
      set({ loading: false });
      get().notify("error", (error as Error).message);
    }
  },
  notify: (kind, text) => {
    set({ toast: { kind, text } });
    window.setTimeout(() => {
      if (get().toast?.text === text) set({ toast: null });
    }, 5000);
  },
  clearToast: () => set({ toast: null }),
}));
