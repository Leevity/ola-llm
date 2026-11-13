@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [1/4] 创建虚拟环境 .venv ...
  python -m venv .venv
  if errorlevel 1 goto :err
)

set "PY=.venv\Scripts\python.exe"

echo [2/4] 安装依赖（首次需要几分钟）...
"%PY%" -m pip install --upgrade pip >nul 2>&1
"%PY%" -m pip install -e . >nul
if errorlevel 1 goto :err

echo [3/4] 环境自检 ...
"%PY%" -m server.app --check
if errorlevel 1 (
  echo.
  echo 提示：缺少训练依赖时服务仍可启动，但无法训练。按上面的命令装好后再跑一次本脚本。
)

if not exist "web\dist\index.html" (
  echo [3.5/4] 前端未构建，尝试构建 ^(需要 Node.js^) ...
  pushd web
  if exist node_modules (
    call npm run build
  ) else (
    call npm install
    call npm run build
  )
  popd
)

echo [4/4] 启动服务 http://127.0.0.1:8730
"%PY%" -m server.app --open-browser
goto :eof

:err
echo.
echo 启动失败，请查看上方提示。
pause
