# ==============================================================================
# run_pipeline.ps1
# 一键复现全套 R 统计分析建模并启动 Python Streamlit 交互原型系统
# ==============================================================================
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$rscript = "C:\Program Files\R\R-4.6.1\bin\Rscript.exe"
if (-not (Test-Path $rscript)) {
    $cmd = Get-Command Rscript -ErrorAction SilentlyContinue
    if ($cmd) { $rscript = $cmd.Source } else { throw "未找到 Rscript，请先安装 R 并在 PATH 中配置。" }
}

Write-Host ">>> [1/2] 运行全套 R 统计建模管道 (01~04)..." -ForegroundColor Cyan
& $rscript "code/r_modeling/run_all.R"

Write-Host "`n>>> [2/2] 启动 Python Streamlit 交互式原型系统..." -ForegroundColor Green
if (Test-Path ".venv\Scripts\streamlit.exe") {
    & ".venv\Scripts\streamlit.exe" run "code/app/app.py"
} else {
    streamlit run "code/app/app.py"
}
