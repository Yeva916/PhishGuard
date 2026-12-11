"""Model loading and real-time URL phishing prediction wrapper."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from phishguard.features import (
    FEATURE_DESCRIPTIONS,
    FEATURE_NAMES,
    extract_features_dict,
    extract_url_anatomy,
)
from phishguard.train import get_artifacts_dir, train_and_save


@dataclass(frozen=True)
class FeatureTrigger:
    """Individual feature contribution/anomaly summary for an evaluated URL."""

    name: str
    value: float
    importance: float
    impact_score: float
    description: str


@dataclass(frozen=True)
class PredictionResult:
    """Structured inference result returned by PhishGuardPredictor."""

    url: str
    is_phishing: bool
    label: str
    risk_score: float
    risk_level: str
    latency_ms: float
    features: dict[str, float]
    top_triggers: list[FeatureTrigger]
    url_anatomy: dict[str, Any]
    security_findings: list[str]


class PhishGuardPredictor:
    """Thread-safe inference wrapper around the trained PhishGuard model bundle."""

    def __init__(self, artifacts_dir: Path | None = None, auto_train: bool = False) -> None:
        self.artifacts_dir = artifacts_dir or get_artifacts_dir()
        model_path = self.artifacts_dir / "model.joblib"

        if not model_path.exists():
            if auto_train:
                train_and_save(self.artifacts_dir)
            else:
                raise FileNotFoundError(
                    f"Model artifact not found at '{model_path}'. "
                    "Run `python -m phishguard.train` first."
                )

        bundle: dict[str, Any] = joblib.load(model_path)
        self.model = bundle["model"]
        self.feature_names: list[str] = bundle.get("feature_names", list(FEATURE_NAMES))
        self.feature_importances: dict[str, float] = bundle.get("feature_importances", {})
        self.benign_means: dict[str, float] = bundle.get("benign_means", {})
        self.train_stds: dict[str, float] = bundle.get("train_stds", {})
        self.metrics: dict[str, Any] = bundle.get("metrics", {})

    @staticmethod
    def _risk_level(risk_score: float) -> str:
        if risk_score >= 0.70:
            return "high"
        if risk_score >= 0.35:
            return "medium"
        return "low"

    def _compute_top_triggers(
        self,
        features: dict[str, float],
        top_k: int = 5,
    ) -> list[FeatureTrigger]:
        triggers: list[FeatureTrigger] = []
        for name in self.feature_names:
            val = features[name]
            importance = float(self.feature_importances.get(name, 0.0))
            baseline = float(self.benign_means.get(name, 0.0))
            std = float(self.train_stds.get(name, 1.0))

            # For is_https, non-HTTPS (0.0) deviates negatively from benign baseline (~0.92).
            if name == "is_https":
                deviation = max(0.0, baseline - val) / max(std, 1e-6)
            else:
                deviation = max(0.0, val - baseline) / max(std, 1e-6)

            impact = round(importance * (1.0 + deviation), 4)
            triggers.append(
                FeatureTrigger(
                    name=name,
                    value=round(val, 4),
                    importance=round(importance, 4),
                    impact_score=impact,
                    description=FEATURE_DESCRIPTIONS.get(name, name),
                )
            )

        triggers.sort(key=lambda item: item.impact_score, reverse=True)
        return triggers[:top_k]

    @staticmethod
    def _build_security_findings(
        features: dict[str, float],
        anatomy: dict[str, Any],
    ) -> list[str]:
        """Generate human-readable lexical security observations for the inspected URL."""
        findings: list[str] = []
        if features["has_ip_address"] >= 1.0:
            findings.append("Raw IP literal used as host instead of a registered domain name.")
        if features["has_at_symbol"] >= 1.0:
            findings.append("Contains '@' userinfo delimiter often used to mask destination host.")
        if features["brand_impersonation"] >= 1.0:
            findings.append("Protected brand name appears outside its official domain.")
        if features["suspicious_tld"] >= 1.0:
            findings.append(f"Uses high-abuse top-level domain (.{anatomy['tld']}).")
        keywords: list[str] = anatomy.get("matched_keywords", [])
        if keywords:
            preview = ", ".join(keywords[:5])
            findings.append(f"Detected {len(keywords)} security/auth keyword(s): {preview}.")
        if features["is_https"] < 1.0:
            findings.append("Unencrypted transport (non-HTTPS scheme).")
        if features["shannon_entropy"] >= 4.2:
            findings.append(f"Elevated URL entropy ({features['shannon_entropy']:.2f} bits).")
        if not findings:
            findings.append("Uses HTTPS with clean domain structure and no lexical anomaly flags.")
        return findings

    def predict(self, url: str) -> PredictionResult:
        """Predict phishing risk and extract top lexical triggers with latency measurement."""
        start = time.perf_counter()
        features = extract_features_dict(url)
        anatomy = extract_url_anatomy(url)
        vector = np.array([[features[name] for name in self.feature_names]], dtype=np.float64)
        proba = float(self.model.predict_proba(vector)[0][1])
        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

        risk_score = round(proba, 4)
        is_phishing = risk_score >= 0.50
        label = "phishing" if is_phishing else "benign"

        return PredictionResult(
            url=url.strip(),
            is_phishing=is_phishing,
            label=label,
            risk_score=risk_score,
            risk_level=self._risk_level(risk_score),
            latency_ms=latency_ms,
            features=features,
            top_triggers=self._compute_top_triggers(features),
            url_anatomy=anatomy,
            security_findings=self._build_security_findings(features, anatomy),
        )
