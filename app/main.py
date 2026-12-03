"""PitWall API + web UI.

    uvicorn app.main:app --reload --port 7860
"""
from __future__ import annotations

import time
from collections import deque
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from f1pred import __version__
from f1pred.service import Predictor

STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(title="PitWall - F1 race winner prediction", version=__version__)
predictor = Predictor()

# --------------------------------------------------------------- observability
_latencies: deque[float] = deque(maxlen=2000)
_counts = {"requests": 0, "errors": 0, "predictions": 0}


@app.middleware("http")
async def track(request: Request, call_next):
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        _counts["errors"] += 1
        raise
    if request.url.path.startswith("/api/"):
        _counts["requests"] += 1
        if response.status_code >= 500:
            _counts["errors"] += 1
        _latencies.append((time.perf_counter() - start) * 1000)
    return response


def _pct(values, q):
    if not values:
        return None
    s = sorted(values)
    return round(s[min(len(s) - 1, int(q * len(s)))], 1)


# ------------------------------------------------------------------- routes
class WhatIf(BaseModel):
    grid_order: list[int] = Field(..., description="driverIds from pole position backwards")


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__,
            "data_through": predictor.report["data_through"]}


@app.get("/metrics")
def metrics():
    lat = list(_latencies)
    return {**_counts, "latency_ms_p50": _pct(lat, 0.5), "latency_ms_p95": _pct(lat, 0.95)}


@app.get("/api/races")
def races():
    return predictor.races


@app.get("/api/predict/{race_id}")
def predict(race_id: int, mode: str = Query("auto", pattern="^(auto|pre|post)$")):
    try:
        out = predictor.predict(race_id, mode)
    except KeyError:
        raise HTTPException(404, f"Unknown race {race_id}")
    except ValueError as e:
        raise HTTPException(409, str(e))
    _counts["predictions"] += 1
    return out


@app.post("/api/predict/{race_id}/what-if")
def what_if(race_id: int, body: WhatIf):
    try:
        out = predictor.what_if(race_id, body.grid_order)
    except KeyError:
        raise HTTPException(404, f"Unknown race {race_id}")
    except ValueError as e:
        raise HTTPException(422, str(e))
    _counts["predictions"] += 1
    return out


@app.get("/api/model-card")
def model_card():
    return predictor.model_card()


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")
