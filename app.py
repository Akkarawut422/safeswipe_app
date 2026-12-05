import os
import json
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI, Request, Query
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from service import SafeSwipeEngine

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
engine = SafeSwipeEngine()


@asynccontextmanager
async def lifespan(app: FastAPI):
    real_path = os.path.join(BASE_DIR, "creditcard.csv")
    syn_path = os.path.join(BASE_DIR, "creditcard_synthetic.csv")
    path = real_path if os.path.exists(real_path) else syn_path
    print(f"[SafeSwipe] กำลังเตรียมข้อมูลและเทรนโมเดลเริ่มต้นจาก {path} ...")
    engine.fit(path, train_all=False)
    print("[SafeSwipe] พร้อมให้บริการ")
    yield


app = FastAPI(title="SafeSwipe Fraud Detection", lifespan=lifespan)

static_dir = os.path.join(BASE_DIR, "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=400,
        content={"error": {"message": str(exc)}},
    )


@app.get("/")
async def index():
    for fname in ("index.html", "index_2.html"):
        fpath = os.path.join(BASE_DIR, "static", fname)
        if os.path.exists(fpath):
            return FileResponse(fpath)
    return JSONResponse(status_code=404, content={"error": {"message": "ไม่พบไฟล์หน้าเว็บในโฟลเดอร์ static"}})


@app.get("/api/meta")
async def get_meta(fp_cost: float = Query(175.0)):
    return engine.get_meta(fp_cost=fp_cost)


@app.post("/api/train")
async def train_models(
    model: Optional[str] = Query(None),
    all_models: bool = Query(False),
    fp_cost: float = Query(175.0),
):
    engine.train(model_name=model, train_all=all_models, fp_cost=fp_cost)
    return {"meta": engine.get_meta(fp_cost=fp_cost)}


@app.get("/api/best-threshold")
async def best_threshold(
    fp_cost: float = Query(175.0),
    model: Optional[str] = Query(None),
):
    if model:
        th = engine.get_best_threshold(model_name=model, fp_cost=fp_cost)
        return {"model": model, "threshold": th}
    thresholds = engine.get_all_best_thresholds(fp_cost=fp_cost)
    return {"thresholds": thresholds}


@app.post("/api/analyze")
async def analyze_data(
    request: Request,
    fp_cost: float = Query(175.0),
    model: str = Query("Logistic Regression"),
    thresholds_json: Optional[str] = Query(None),
    sample: Optional[str] = Query(None),
    name: Optional[str] = Query(None),
):
    parsed_thresholds = {}
    if thresholds_json:
        try:
            parsed_thresholds = json.loads(thresholds_json)
        except json.JSONDecodeError:
            parsed_thresholds = {}

    use_sample = sample == "test_sample"
    raw_bytes = None if use_sample else await request.body()

    return engine.analyze(
        file_bytes=raw_bytes,
        filename=name,
        use_sample=use_sample,
        active_model=model,
        thresholds=parsed_thresholds,
        fp_cost=fp_cost,
    )


@app.get("/api/result")
async def get_result(
    session_id: str = Query(...),
    threshold: float = Query(...),
    fp_cost: float = Query(175.0),
    model: str = Query(...),
):
    return engine.get_single_result(
        session_id=session_id,
        model_name=model,
        threshold=threshold,
        fp_cost=fp_cost,
    )


@app.get("/api/flagged")
async def get_flagged(
    session_id: str = Query(...),
    threshold: float = Query(...),
    limit: int = Query(50),
    model: str = Query(...),
):
    return engine.get_flagged(
        session_id=session_id,
        model_name=model,
        threshold=threshold,
        limit=limit,
    )


@app.get("/api/export")
async def export_csv(
    session_id: str = Query(...),
    threshold: float = Query(...),
    model: str = Query(...),
):
    csv_text, out_name = engine.export_flagged_csv(
        session_id=session_id,
        model_name=model,
        threshold=threshold,
    )
    return Response(
        content="\ufeff" + csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{out_name}"'},
    )