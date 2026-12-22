from contextlib import asynccontextmanager
import time

from fastapi import FastAPI, HTTPException, Request

from app.config import settings
from app.inference import DiagnosisEngine
from app.schemas import DiagnoseRequest, DiagnoseResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = DiagnosisEngine(settings.artifacts_dir)
    yield


app = FastAPI(title="SIMRS Diagnosa ICD-10 API", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/v1/diagnose", response_model=DiagnoseResponse)
async def diagnose(payload: DiagnoseRequest, request: Request) -> DiagnoseResponse:
    engine: DiagnosisEngine | None = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(status_code=503, detail="Model belum siap.")

    start = time.perf_counter()
    elapsed_ms = lambda: int((time.perf_counter() - start) * 1000)

    return await engine.predict(
        session_id=payload.session_id,
        keluhan_utama=payload.keluhan_utama,
        riwayat_penyakit_dahulu=payload.riwayat_penyakit_dahulu,
        riwayat_penyakit_sekarang=payload.riwayat_penyakit_sekarang,
        latency_timer=elapsed_ms,
    )