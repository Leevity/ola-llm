#!/usr/bin/env bash
# macOS / Linux 启动入口（Windows 用 start.bat）。
# 用法：./start.sh  [--host ... --port ... 等 server.app 参数]
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
  echo "[1/4] 创建虚拟环境 .venv ..."
  "${PYTHON:-python3}" -m venv .venv
fi
PY=".venv/bin/python"

echo "[2/4] 安装依赖（首次需要几分钟）..."
"$PY" -m pip install --upgrade pip >/dev/null 2>&1 || true
"$PY" -m pip install -e . >/dev/null

echo "[3/4] 环境自检 ..."
if ! "$PY" -m server.app --check; then
  echo "提示：缺少训练依赖时服务仍可启动，但无法训练。按上面的命令装好后再跑一次。"
fi

if [ ! -f "web/dist/index.html" ]; then
  echo "[3.5/4] 前端未构建，尝试构建（需要 Node.js）..."
  if command -v npm >/dev/null 2>&1; then
    if [ ! -d web/node_modules ]; then
      (cd web && npm install)
    fi
    (cd web && npm run build)
  else
    echo "警告：未找到 npm，跳过前端构建；API 仍可用，页面会提示 FRONTEND_MISSING。"
  fi
fi

echo "[4/4] 启动服务 http://127.0.0.1:8730"
exec "$PY" -m server.app "$@"
