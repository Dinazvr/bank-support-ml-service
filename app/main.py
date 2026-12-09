import json
from time import perf_counter
from datetime import datetime, timezone
from contextlib import asynccontextmanager
from uuid import uuid4
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from app.model import load_model
from app.schemas import PredictRequest, PredictResponse
from app.validation import is_valid_text


@asynccontextmanager
async def lifespan(app: FastAPI):
    model, version = load_model()

    app.state.model = model
    app.state.model_version = version

    print(f"Модель версии {version} загружена")

    yield

app = FastAPI(
    title="Bank Support Classification Service",
    version="1.1.0",
    lifespan=lifespan
)

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={"detail": "Некорректный формат обращения"}
    )

@app.middleware("http")
async def log_request(request: Request, call_next):
    request.state.request_id = str(uuid4())
    request.state.category = None

    start_time = perf_counter()
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Request-ID"] = request.state.request_id

        return response

    finally:
        log = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "request_id": request.state.request_id,
            "method": request.method,
            "path": request.url.path,
            "model_version": str(request.app.state.model_version),
            "status_code": status_code,
            "latency_ms": round(
                (perf_counter() - start_time) * 1000, 3
            ),
            "category": request.state.category
        }

        print(json.dumps(log, ensure_ascii=False), flush=True)

@app.post("/predict", response_model=PredictResponse)
def predict(data: PredictRequest, request: Request):
    if not is_valid_text(data.text):
        raise HTTPException(
            status_code=422,
            detail="Некорректный текст обращения"
        )

    category = request.app.state.model.predict(
        [data.text]
    )[0]

    request.state.category = str(category)

    return PredictResponse(
        category=str(category),
        model_version=str(request.app.state.model_version),
        request_id=request.state.request_id
    )

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/version")
def version(request: Request):
    return {
        "model_version": str(request.app.state.model_version)
    }