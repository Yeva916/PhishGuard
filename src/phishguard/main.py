"""FastAPI application serving the PhishGuard API and interactive web UI."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator

from phishguard import __version__
from phishguard.predictor import PhishGuardPredictor, PredictionResult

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


class UrlAnatomyResponse(BaseModel):
    """Parsed structural breakdown of an analyzed URL."""

    scheme: str
    hostname: str
    tld: str
    path: str
    matched_keywords: list[str]


class PredictResponse(BaseModel):
    """Structured phishing detection response with risk score, latency, and triggers."""

    url: str
    is_phishing: bool
    label: str
    risk_score: float = Field(..., ge=0.0, le=1.0)
    risk_level: str
    latency_ms: float = Field(..., ge=0.0)
    url_anatomy: UrlAnatomyResponse
    security_findings: list[str]
    top_triggers: list[TriggerFeatureResponse]
    features: dict[str, float]


class BatchPredictRequest(BaseModel):
    """Request payload for scanning multiple URLs in one API call."""

    urls: list[str] = Field(
        ...,
        min_length=1,
        max_length=25,
        description="List of 1 to 25 URLs to inspect.",
    )

    @field_validator("urls")
    @classmethod
    def validate_urls(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in values:
            stripped = item.strip()
            if not stripped:
                raise ValueError("Batch URLs must not contain empty or whitespace-only entries.")
            if len(stripped) > 2048:
                raise ValueError("Each URL must be at most 2048 characters.")
            cleaned.append(stripped)
        return cleaned


class BatchPredictResponse(BaseModel):
    """Aggregated summary and per-URL predictions for a batch scan."""

    total_urls: int
    phishing_count: int
    benign_count: int
    total_latency_ms: float = Field(..., ge=0.0)
    results: list[PredictResponse]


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
    if request.url.path.startswith("/predict"):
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


def _to_predict_response(result: PredictionResult) -> PredictResponse:
    return PredictResponse(
        url=result.url,
        is_phishing=result.is_phishing,
        label=result.label,
        risk_score=result.risk_score,
        risk_level=result.risk_level,
        latency_ms=result.latency_ms,
        url_anatomy=UrlAnatomyResponse(**result.url_anatomy),
        security_findings=result.security_findings,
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


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
async def predict_url(payload: PredictRequest, request: Request) -> PredictResponse:
    """Analyze a URL in real time and return its phishing risk score and triggering features."""
    predictor = _get_predictor(request)
    return _to_predict_response(predictor.predict(payload.url))


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["Inference"])
async def predict_batch(payload: BatchPredictRequest, request: Request) -> BatchPredictResponse:
    """Analyze up to 25 URLs in a single request and return aggregate risk counts."""
    predictor = _get_predictor(request)
    results = [_to_predict_response(predictor.predict(url)) for url in payload.urls]
    phishing_count = sum(1 for item in results if item.is_phishing)
    total_latency = round(sum(item.latency_ms for item in results), 3)
    return BatchPredictResponse(
        total_urls=len(results),
        phishing_count=phishing_count,
        benign_count=len(results) - phishing_count,
        total_latency_ms=total_latency,
        results=results,
    )
