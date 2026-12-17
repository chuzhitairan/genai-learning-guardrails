"""
server.py
Python (Starlette + Uvicorn) 交互式统计分析与教学护栏评估原型服务端
- 本地离线提供静态资源与 plotly.min.js（无外部 CDN 依赖）
- 提供 R 统计分析产物查询、动态 EDA 筛选聚合与 95% 置信区间预测接口

启动方式：
    python code/app/server.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import threading
import webbrowser

import plotly
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
import uvicorn

from model_engine import StatisticalEngine

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
PLOTLY_JS = Path(plotly.__file__).resolve().parent / "package_data" / "plotly.min.js"

engine = StatisticalEngine()


async def index_page(request: Request) -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


async def serve_plotly_js(request: Request) -> FileResponse:
    return FileResponse(PLOTLY_JS, media_type="application/javascript")


async def api_bootstrap(request: Request) -> JSONResponse:
    return JSONResponse(engine.get_bootstrap_payload())


async def api_eda(request: Request) -> JSONResponse:
    qp = request.query_params
    scope = qp.get("scope", "main")
    metric = qp.get("metric", "Part3Tot")
    years = [int(x) for x in qp.get("years", "9,10,11").split(",") if x.strip()]
    sessions = [int(x) for x in qp.get("sessions", "1,2,3,4").split(",") if x.strip()]
    return JSONResponse(engine.query_eda(scope=scope, years=years, sessions=sessions, metric=metric))


async def api_simulate(request: Request) -> JSONResponse:
    body = await request.json()
    return JSONResponse(engine.simulate(body))


routes = [
    Route("/", index_page),
    Route("/vendor/plotly.min.js", serve_plotly_js),
    Route("/api/bootstrap", api_bootstrap),
    Route("/api/eda", api_eda),
    Route("/api/simulate", api_simulate, methods=["POST"]),
    Mount("/static", app=StaticFiles(directory=str(STATIC_DIR)), name="static"),
]

app = Starlette(debug=False, routes=routes)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="AI 辅助学习统计建模与教学护栏评估原型服务端")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址")
    parser.add_argument("--port", type=int, default=8501, help="监听端口")
    parser.add_argument("--no-browser", action="store_true", help="启动时不自动打开浏览器")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    print("=" * 64)
    print("  AI 辅助学习的拐杖效应：统计建模与教学护栏评估系统")
    print(f"  访问地址: {url}")
    print("=" * 64)

    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
