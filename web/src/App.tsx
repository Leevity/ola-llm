import { useEffect } from "react";
import { Navigate, Route, Routes } from "react-router-dom";
import Sidebar from "./components/Sidebar";
import StatusBar from "./components/StatusBar";
import { useApp } from "./store";
import HomePage from "./pages/HomePage";
import ModelsPage from "./pages/ModelsPage";
import TasksPage from "./pages/TasksPage";
import TaskDetailPage from "./pages/TaskDetailPage";
import RunsPage from "./pages/RunsPage";
import RunDetailPage from "./pages/RunDetailPage";
import ComparePage from "./pages/ComparePage";
import SettingsPage from "./pages/SettingsPage";
import PublishPage from "./pages/PublishPage";

export default function App() {
  const refresh = useApp((s) => s.refresh);
  const toast = useApp((s) => s.toast);
  const clearToast = useApp((s) => s.clearToast);

  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => void refresh(true), 30_000);
    return () => window.clearInterval(timer);
  }, [refresh]);

  return (
    <div className="flex h-full min-h-0">
      <Sidebar />
      <div className="flex min-w-0 flex-1 flex-col">
        <main className="min-h-0 flex-1 overflow-auto p-6">
          <Routes>
            <Route path="/" element={<HomePage />} />
            <Route path="/models" element={<ModelsPage />} />
            <Route path="/tasks" element={<TasksPage />} />
            <Route path="/tasks/:taskId" element={<TaskDetailPage />} />
            <Route path="/runs" element={<RunsPage />} />
            <Route path="/runs/compare" element={<ComparePage />} />
            <Route path="/runs/:runId" element={<RunDetailPage />} />
            <Route path="/publish" element={<PublishPage />} />
            <Route path="/settings" element={<SettingsPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </main>
        <StatusBar />
      </div>
      {toast && (
        <button
          onClick={clearToast}
          className={`fixed bottom-16 left-1/2 z-50 -translate-x-1/2 rounded-md px-4 py-2 text-sm shadow-lg ${
            toast.kind === "error"
              ? "bg-rose-700 text-white"
              : toast.kind === "success"
                ? "bg-emerald-700 text-white"
                : "bg-ink-600 text-slate-100"
          }`}
        >
          {toast.text}
        </button>
      )}
    </div>
  );
}
