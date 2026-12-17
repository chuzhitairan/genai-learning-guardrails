# ==============================================================================
# run_pipeline.ps1
# 依次运行 R 统计分析建模脚本并启动 Python 交互原型服务端
# ==============================================================================
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$rscript = "C:\Program Files\R\R-4.6.1\bin\Rscript.exe"
if (-not (Test-Path $rscript)) {
    $cmd = Get-Command Rscript -ErrorAction SilentlyContinue
    if ($cmd) { $rscript = $cmd.Source } else { throw "未找到 Rscript，请先安装 R 并在 PATH 中配置。" }
}

Write-Host ">>> [1/2] 运行 R 统计分析与建模脚本 (01~04)..." -ForegroundColor Cyan
& $rscript "code/r_modeling/run_all.R"

Write-Host "`n>>> [2/2] 启动 Python (Starlette + Plotly) 交互原型服务端..." -ForegroundColor Green
if (Test-Path ".venv\Scripts\python.exe") {
    & ".venv\Scripts\python.exe" "code/app/server.py"
} else {
    python "code/app/server.py"
}
