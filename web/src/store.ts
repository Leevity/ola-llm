import { create } from "zustand";
import { api, type SystemInfo, type TaskSummary } from "./lib/api";

interface AppState {
  system: SystemInfo | null;
  tasks: TaskSummary[];
  toast: { kind: "info" | "error" | "success"; text: string } | null;
  loading: boolean;
  refresh: () => Promise<void>;
  notify: (kind: "info" | "error" | "success", text: string) => void;
  clearToast: () => void;
}

export const useApp = create<AppState>((set, get) => ({
  system: null,
  tasks: [],
  toast: null,
  loading: false,
  refresh: async () => {
    set({ loading: true });
    try {
      const [system, tasks] = await Promise.all([api.get<SystemInfo>("/system"), api.get<{ tasks: TaskSummary[] }>("/tasks")]);
      set({ system, tasks: tasks.tasks, loading: false });
    } catch (error) {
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
