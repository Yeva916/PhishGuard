"""FastAPI application serving the PhishGuard API and interactive web UI."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator

from phishguard import __version__
from phishguard.predictor import PhishGuardPredictor

STATIC_DIR = Path(__file__).resolve().parent / "static"


class PredictRequest(BaseModel):
    """Request payload for single-URL phishing risk scoring."""

    url: str = Field(
        ...,
        min_length=1,
        max_length=2048,
        description="The URL string to analyze for lexical phishing indicators.",
        examples=["http://192.168.1.10/secure-paypal-login-verify.xyz/update"],
    )

    @field_validator("url")
    @classmethod
    def reject_blank_url(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("URL must not be empty or whitespace-only.")
        return stripped


class TriggerFeatureResponse(BaseModel):
    """Explanation entry for a top contributing lexical feature."""

    name: str
    value: float
    importance: float
    impact_score: float
    description: str


class PredictResponse(BaseModel):
    """Structured phishing detection response with risk score, latency, and triggers."""

    url: str
    is_phishing: bool
    label: str
    risk_score: float = Field(..., ge=0.0, le=1.0)
    risk_level: str
    latency_ms: float = Field(..., ge=0.0)
    top_triggers: list[TriggerFeatureResponse]
    features: dict[str, float]


class HealthResponse(BaseModel):
    """Liveness and model readiness status payload."""

    status: str
    version: str
    model_loaded: bool
    model_type: str | None = None
    f1_score: float | None = None
    roc_auc: float | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the serialized ML model on startup (training automatically if absent in dev)."""
    app.state.predictor = PhishGuardPredictor(auto_train=True)
    yield


app = FastAPI(
    title="PhishGuard API",
    description=(
        "Real-Time URL Phishing & Lexical Anomaly Detector powered by scikit-learn and FastAPI."
    ),
    version=__version__,
    lifespan=lifespan,
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    """Attach defensive HTTP security headers to every API and UI response."""
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
    if request.url.path == "/predict":
        response.headers["Cache-Control"] = "no-store"
    return response


def _get_predictor(request: Request) -> PhishGuardPredictor:
    predictor: PhishGuardPredictor | None = getattr(request.app.state, "predictor", None)
    if predictor is None:
        predictor = PhishGuardPredictor(auto_train=True)
        request.app.state.predictor = predictor
    return predictor


@app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse, include_in_schema=False)
async def serve_ui() -> HTMLResponse:
    """Serve the interactive single-page PhishGuard web UI."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend UI asset not found.")
    return HTMLResponse(content=index_path.read_text(encoding="utf-8"))


@app.get("/health", response_model=HealthResponse, tags=["Operations"])
async def health(request: Request) -> HealthResponse:
    """Return service health and loaded model metrics."""
    predictor = _get_predictor(request)
    metrics: dict[str, Any] = predictor.metrics
    return HealthResponse(
        status="healthy",
        version=__version__,
        model_loaded=True,
        model_type=metrics.get("model_type"),
        f1_score=metrics.get("f1"),
        roc_auc=metrics.get("roc_auc"),
    )


@app.get("/metrics", tags=["Operations"])
async def model_metrics(request: Request) -> dict[str, Any]:
    """Return evaluation metrics produced during model training."""
    predictor = _get_predictor(request)
    return predictor.metrics


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
async def predict_url(payload: PredictRequest, request: Request) -> PredictResponse:
    """Analyze a URL in real time and return its phishing risk score and triggering features."""
    predictor = _get_predictor(request)
    result = predictor.predict(payload.url)
    return PredictResponse(
        url=result.url,
        is_phishing=result.is_phishing,
        label=result.label,
        risk_score=result.risk_score,
        risk_level=result.risk_level,
        latency_ms=result.latency_ms,
        top_triggers=[
            TriggerFeatureResponse(
                name=t.name,
                value=t.value,
                importance=t.importance,
                impact_score=t.impact_score,
                description=t.description,
            )
            for t in result.top_triggers
        ],
        features=result.features,
    )
