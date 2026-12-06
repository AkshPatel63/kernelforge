"""Live dashboard served from the results Volume.   modal deploy dashboard.py   -> prints a public-to-you URL.

Anyone on the team can open it while runs are in flight; it re-reads the Volume on every request and
auto-refreshes. (Treat the URL as public: it shows kernels and spend, never keys.)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import modal  # noqa: E402

app = modal.App("autoresearch-dashboard")
results_vol = modal.Volume.from_name("autoresearch-results", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("fastapi[standard]")
    .add_local_python_source("autoresearch")
)


@app.function(image=image, volumes={"/results": results_vol}, scaledown_window=300)
@modal.asgi_app()
def web():
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse, JSONResponse

    from autoresearch import report

    api = FastAPI()

    def runs():
        results_vol.reload()
        return report.load_runs(["/results/runs"])

    @api.get("/", response_class=HTMLResponse)
    def index():
        return report.build_html(runs(), refresh_s=20)

    @api.get("/data.json")
    def data():
        return JSONResponse(runs())

    @api.get("/report.md")
    def md():
        from fastapi.responses import PlainTextResponse

        return PlainTextResponse(report.build_markdown(runs()))

    return api
