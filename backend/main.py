import io
from pathlib import Path
from typing import Any, Optional
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from backend.predictor import DATASET_CONFIGS, ModelRegistry

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
PLOTS_DIR = BASE_DIR / "docs" / "eda_plots"

app = FastAPI(
    title="AgroClimate Yield Predictor",
    version="2.0.0",
)

registry = ModelRegistry()


class PredictRequest(BaseModel):
    dataset: int
    features: dict[str, Any]


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "loaded_datasets": sorted(list(registry.models.keys())),
    }


@app.get("/api/schemas")
def get_schemas():
    return registry.get_schemas()


@app.post("/api/predict")
def predict(req: PredictRequest):
    try:
        return registry.predict_single(req.dataset, req.features)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Kesalahan inferensi: {exc}") from exc


@app.post("/api/predict-batch")
async def predict_batch(file: UploadFile = File(...), dataset: Optional[int] = Form(None)):
    try:
        content = await file.read()
        raw_df = pd.read_csv(io.BytesIO(content))
        if raw_df.empty:
            raise ValueError("File CSV kosong.")
        resolved_id, result_df = registry.predict_batch_df(dataset, raw_df)
        cfg = DATASET_CONFIGS[resolved_id]
        buffer = io.StringIO()
        result_df.to_csv(buffer, index=False)
        buffer.seek(0)
        filename = f"predictions_dataset_{resolved_id}.csv"
        return StreamingResponse(
            iter([buffer.getvalue()]),
            media_type="text/csv",
            headers={
                "Content-Disposition": f"attachment; filename={filename}",
                "X-Detected-Dataset": str(resolved_id),
                "X-Detected-Model": cfg["model_name"],
                "X-Detected-Route": cfg["title"],
            },
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal memproses batch CSV: {exc}") from exc


@app.get("/api/sample-csv/{dataset_id}")
def download_sample_csv(dataset_id: int):
    if dataset_id not in registry.models:
        raise HTTPException(status_code=404, detail="Dataset tidak ditemukan.")
    sample_df = registry.get_sample_csv_df(dataset_id)
    buffer = io.StringIO()
    sample_df.to_csv(buffer, index=False)
    buffer.seek(0)
    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=sample_dataset_{dataset_id}.csv"},
    )


@app.get("/api/evaluation")
def get_evaluation():
    return registry.get_evaluation_tables()


if PLOTS_DIR.exists():
    app.mount("/assets/plots", StaticFiles(directory=str(PLOTS_DIR)), name="plots")

app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
