"""Automated ML model validation gates: metrics, behavioral sanity, and latency."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from phishguard.features import FEATURE_NAMES, extract_features_dict
from phishguard.predictor import PhishGuardPredictor
from phishguard.train import train_and_save


@pytest.fixture(scope="module")
def trained_artifacts(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    artifacts_dir = tmp_path_factory.mktemp("artifacts")
    metrics = train_and_save(artifacts_dir=artifacts_dir)
    return artifacts_dir, metrics


def test_feature_extractor_completeness_and_safety() -> None:
    assert len(FEATURE_NAMES) >= 10
    for edge_input in ["", "   ", "http://[bad-ipv6", "https://github.com/Yeva916/PhishGuard"]:
        feats = extract_features_dict(edge_input)
        assert set(feats.keys()) == set(FEATURE_NAMES)
        assert all(isinstance(v, float) for v in feats.values())


def test_model_performance_gates(trained_artifacts: tuple[Path, dict]) -> None:
    artifacts_dir, metrics = trained_artifacts
    assert (artifacts_dir / "model.joblib").exists()
    metrics_file = artifacts_dir / "metrics.json"
    assert metrics_file.exists()

    saved_metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert metrics["dataset_size"] >= 2000
    assert saved_metrics["f1"] >= 0.85
    assert saved_metrics["roc_auc"] >= 0.90
    assert len(saved_metrics["model_comparison"]) == 3
    assert sum(1 for row in saved_metrics["model_comparison"] if row["selected"]) == 1


def test_behavioral_sanity_checks(trained_artifacts: tuple[Path, dict]) -> None:
    artifacts_dir, _ = trained_artifacts
    predictor = PhishGuardPredictor(artifacts_dir=artifacts_dir)

    safe_urls = [
        "https://www.github.com",
        "https://docs.python.org/3/",
    ]
    for url in safe_urls:
        result = predictor.predict(url)
        assert result.risk_score < 0.30, f"Expected low risk for {url}, got {result.risk_score}"
        assert result.is_phishing is False

    phish_urls = [
        "http://192.168.1.10/secure-paypal-login-verify.xyz/update",
        "http://192.168.0.1/paypal-verify-login.xyz",
        "https://paypal.com.verify-account-update.xyz/login",
    ]
    for url in phish_urls:
        result = predictor.predict(url)
        assert result.risk_score > 0.70, f"Expected high risk for {url}, got {result.risk_score}"
        assert result.is_phishing is True


def test_inference_latency_gate(trained_artifacts: tuple[Path, dict]) -> None:
    artifacts_dir, _ = trained_artifacts
    predictor = PhishGuardPredictor(artifacts_dir=artifacts_dir)

    # Warmup call
    predictor.predict("https://www.github.com")

    start = time.perf_counter()
    result = predictor.predict("http://192.168.1.10/secure-paypal-login-verify.xyz/update")
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    assert result.latency_ms < 50.0
    assert elapsed_ms < 50.0
