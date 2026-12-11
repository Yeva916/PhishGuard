"""Deterministic dataset generation, model training, and evaluation for PhishGuard."""

from __future__ import annotations

import json
import os
import random
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from phishguard.features import FEATURE_NAMES, extract_feature_vector

SEED = 42

BENIGN_DOMAINS: tuple[str, ...] = (
    "github.com",
    "docs.python.org",
    "stackoverflow.com",
    "developer.mozilla.org",
    "en.wikipedia.org",
    "pypi.org",
    "fastapi.tiangolo.com",
    "scikit-learn.org",
    "news.ycombinator.com",
    "cloud.google.com",
    "learn.microsoft.com",
    "aws.amazon.com",
    "www.cloudflare.com",
    "www.nytimes.com",
    "www.bbc.com",
    "stripe.com",
    "linear.app",
    "vercel.com",
    "render.com",
    "www.apple.com",
    "www.paypal.com",
    "mail.google.com",
    "arxiv.org",
    "kaggle.com",
    "huggingface.co",
    "docker.com",
    "kubernetes.io",
    "postgresql.org",
    "redis.io",
    "openai.com",
    "developer-portal.io",
    "cloud-status.net",
    "support-docs.org",
    "auth-guides.dev",
)

BENIGN_PATHS: tuple[str, ...] = (
    "",
    "/",
    "/3/",
    "/3/library/urllib.parse.html",
    "/docs/getting-started",
    "/blog/2025/security-overview",
    "/pricing",
    "/about-us",
    "/api/v2/status",
    "/releases/tag/v1.4.2",
    "/search?q=machine+learning&page=2",
    "/wiki/Transport_Layer_Security",
    "/questions/123456/fastapi-dependency-injection",
    "/packages/scikit-learn",
    "/en-US/docs/Web/HTTP/Headers",
    "/2026/03/engineering-postmortem",
    "/users/octocat/repos",
    "/dashboard/overview",
)

PHISHING_BRANDS: tuple[str, ...] = (
    "paypal",
    "apple",
    "microsoft",
    "google",
    "amazon",
    "netflix",
    "chase",
    "wellsfargo",
    "bankofamerica",
    "github",
    "dropbox",
    "coinbase",
    "binance",
    "dhl",
    "linkedin",
)

PHISHING_TOKENS: tuple[str, ...] = (
    "login",
    "verify",
    "secure",
    "account",
    "update",
    "confirm",
    "signin",
    "billing",
    "unlock",
    "security",
    "auth",
    "support",
    "wallet",
    "recover",
    "credential",
)

PHISHING_TLDS: tuple[str, ...] = (
    "xyz",
    "top",
    "tk",
    "ml",
    "ga",
    "cf",
    "click",
    "work",
    "pw",
    "buzz",
    "cfd",
    "icu",
    "online",
    "site",
    "ru",
)


def get_artifacts_dir() -> Path:
    """Resolve the artifacts directory across local dev, tests, and Docker runtime."""
    env_dir = os.environ.get("PHISHGUARD_ARTIFACTS_DIR")
    if env_dir:
        return Path(env_dir)
    cwd_artifacts = Path.cwd() / "artifacts"
    if cwd_artifacts.exists():
        return cwd_artifacts
    repo_root_candidate = Path(__file__).resolve().parents[2] / "artifacts"
    if (Path(__file__).resolve().parents[2] / "pyproject.toml").exists():
        return repo_root_candidate
    return cwd_artifacts


def _random_slug(rng: random.Random, min_len: int = 6, max_len: int = 16) -> str:
    alphabet = "abcdefghijklmnopqrstuvwxyz0123456789"
    length = rng.randint(min_len, max_len)
    return "".join(rng.choice(alphabet) for _ in range(length))


def generate_dataset(n_samples: int = 2600, seed: int = SEED) -> tuple[list[str], list[int]]:
    """Generate a deterministic, balanced dataset of realistic benign and phishing URLs."""
    rng = random.Random(seed)
    half = n_samples // 2

    curated_benign = [
        "https://www.github.com",
        "https://github.com/Yeva916/PhishGuard",
        "https://github.com/login",
        "https://docs.python.org/3/",
        "https://docs.python.org/3/library/stdtypes.html",
        "https://fastapi.tiangolo.com/tutorial/",
        "https://scikit-learn.org/stable/modules/ensemble.html",
        "https://www.paypal.com/us/home",
        "https://www.apple.com/shop/buy-mac",
        "https://accounts.google.com/",
        "https://login.microsoftonline.com/",
        "https://console.aws.amazon.com/ec2/v2/home",
        "https://en.wikipedia.org/wiki/Phishing",
        "https://stackoverflow.com/questions/tagged/python",
        "https://pypi.org/project/fastapi/",
        "https://stripe.com/docs/api/authentication",
        "http://example.com/about",
    ]

    curated_phishing = [
        "http://192.168.1.10/secure-paypal-login-verify.xyz/update",
        "http://192.168.0.1/paypal-verify-login.xyz",
        "http://10.0.2.15/apple-id-confirm/signin.php?token=99182736",
        "https://paypal.com.verify-account-update.xyz/login",
        "http://secure-login-microsoft365.top/auth/verify?session=8847261",
        "http://amazon-billing-alert.tk/account/confirm-card",
        "https://github-security-verify.click/oauth/authorize?id=837192",
        "http://chase-banking-unlock.cf/verify-credentials.html",
        "http://support-coinbase-wallet.icu/recover?key=a8f92k10s8",
        "http://dhl-parcel-dispatch.xyz/track/login.php?ref=481928371",
        "http://www.apple.com@evil-verify-site.ru/login",
        "http://45.133.1.99:8080/webscr/cmd=_login-run&dispatch=99201",
    ]

    benign_urls: list[str] = list(curated_benign)
    benign_words = ("portal", "docs", "cloud", "app", "api", "status", "dev", "blog", "learn")
    while len(benign_urls) < half:
        domain = rng.choice(BENIGN_DOMAINS)
        path = rng.choice(BENIGN_PATHS)
        scheme = "https" if rng.random() < 0.88 else "http"
        if rng.random() < 0.25:
            # Realistic varied project/company domains so test split isn't memorized by exact host
            w1, w2 = rng.sample(benign_words, 2)
            tld = rng.choice(("com", "org", "io", "dev", "net"))
            domain = f"{w1}-{w2}-{_random_slug(rng, 3, 5)}.{tld}"
        elif rng.random() < 0.22 and not domain.startswith("www.") and domain.count(".") == 1:
            domain = f"www.{domain}"
        # Realistic benign auth/security docs & query URLs that overlap lexically with phishing
        roll = rng.random()
        if roll < 0.14:
            t1, t2 = rng.sample(["login", "security", "account", "auth", "support", "update"], 2)
            path = f"/docs/{t1}-{t2}/guide-{rng.randint(1, 50)}?ref={rng.randint(10, 999)}"
        elif roll < 0.22:
            path = f"/{rng.choice(['account', 'security', 'auth'])}-{_random_slug(rng, 5, 9)}"
        elif roll < 0.36:
            path = f"{path}?utm_source=docs&id={rng.randint(10, 9999)}"
        benign_urls.append(f"{scheme}://{domain}{path}")

    phishing_urls: list[str] = list(curated_phishing)
    patterns = (
        "brand_subdomain",
        "ip_host",
        "token_combo",
        "at_redirect",
        "long_obfuscated",
        "stealth_com",
    )
    while len(phishing_urls) < half:
        pattern = rng.choice(patterns)
        brand = rng.choice(PHISHING_BRANDS)
        t1, t2 = rng.sample(PHISHING_TOKENS, 2)
        tld = rng.choice(PHISHING_TLDS)
        scheme = "http" if rng.random() < 0.72 else "https"

        if pattern == "brand_subdomain":
            sub = f"{brand}.{t1}-{_random_slug(rng, 4, 8)}"
            host = f"{sub}.{t2}-{_random_slug(rng, 4, 7)}.{tld}"
            path = f"/{t1}/{t2}.php?session={_random_slug(rng, 8, 16)}"
            url = f"{scheme}://{host}{path}"
        elif pattern == "ip_host":
            octets = (
                rng.randint(11, 223),
                rng.randint(0, 255),
                rng.randint(0, 255),
                rng.randint(1, 254),
            )
            ip = ".".join(str(o) for o in octets)
            port = f":{rng.choice([8080, 8443, 8000])}" if rng.random() < 0.25 else ""
            url = f"http://{ip}{port}/{brand}-{t1}-{t2}.{tld}/{_random_slug(rng, 5, 10)}"
        elif pattern == "token_combo":
            host = f"{t1}-{brand}-{t2}-{rng.randint(10, 999)}.{tld}"
            user_slug = _random_slug(rng, 6, 12)
            ref_id = rng.randint(1000, 99999)
            url = f"{scheme}://{host}/{t2}/account-check?user={user_slug}&ref={ref_id}"
        elif pattern == "at_redirect":
            host = f"{t1}-{_random_slug(rng, 5, 10)}.{tld}"
            url = f"http://www.{brand}.com@{host}/{t2}/{_random_slug(rng, 6, 10)}"
        elif pattern == "stealth_com":
            # Harder phishing URLs using HTTPS and .com/.net without raw IPs
            if rng.random() < 0.45:
                host = f"{_random_slug(rng, 5, 8)}{t1}.{rng.choice(['com', 'net'])}"
                url = f"https://{host}/account?id={rng.randint(10, 999)}"
            elif rng.random() < 0.7:
                host = f"{t1}.{_random_slug(rng, 4, 7)}.{rng.choice(['com', 'net'])}"
                url = f"https://{host}/portal/index.html"
            else:
                host = f"{t1}-portal-{rng.randint(10, 99)}.{rng.choice(['com', 'net'])}"
                url = f"https://{host}/{t2}?session={_random_slug(rng, 6, 10)}"
        else:
            sub = ".".join(_random_slug(rng, 4, 8) for _ in range(rng.randint(2, 4)))
            host = f"{sub}.{brand}-{t1}.{tld}"
            slug_path = _random_slug(rng, 10, 20)
            token = _random_slug(rng, 14, 24)
            url = f"{scheme}://{host}/{t2}/{slug_path}?token={token}&ok=1"

        phishing_urls.append(url)

    urls = benign_urls + phishing_urls
    labels = [0] * len(benign_urls) + [1] * len(phishing_urls)

    combined = list(zip(urls, labels, strict=True))
    rng.shuffle(combined)
    shuffled_urls, shuffled_labels = zip(*combined, strict=True)
    return list(shuffled_urls), list(shuffled_labels)


def _build_candidates() -> list[tuple[str, Any]]:
    """Return candidate scikit-learn estimators to benchmark on the same split."""
    return [
        (
            "RandomForestClassifier",
            RandomForestClassifier(
                n_estimators=120,
                max_depth=16,
                min_samples_leaf=2,
                random_state=SEED,
                n_jobs=1,
            ),
        ),
        (
            "HistGradientBoostingClassifier",
            HistGradientBoostingClassifier(
                max_iter=150,
                max_depth=8,
                learning_rate=0.08,
                random_state=SEED,
            ),
        ),
        (
            "LogisticRegression",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=1000, random_state=SEED)),
                ]
            ),
        ),
    ]


def _extract_importances(
    model: Any,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, float]:
    """Extract normalized feature importances from tree models or via permutation importance."""
    if hasattr(model, "feature_importances_"):
        raw = np.asarray(model.feature_importances_, dtype=np.float64)
    else:
        perm = permutation_importance(
            model,
            x_test,
            y_test,
            n_repeats=5,
            random_state=SEED,
            n_jobs=1,
        )
        raw = np.maximum(perm.importances_mean, 0.0)

    total = float(raw.sum())
    if total > 0:
        raw = raw / total

    return {
        name: round(float(imp), 6)
        for name, imp in sorted(
            zip(FEATURE_NAMES, raw, strict=True),
            key=lambda item: item[1],
            reverse=True,
        )
    }


def train_and_save(artifacts_dir: Path | None = None, n_samples: int = 2600) -> dict[str, Any]:
    """Train and benchmark classifiers, evaluate on a 20% test split, and save artifacts."""
    target_dir = artifacts_dir or get_artifacts_dir()
    target_dir.mkdir(parents=True, exist_ok=True)

    urls, labels = generate_dataset(n_samples=n_samples, seed=SEED)
    features = np.array([extract_feature_vector(url) for url in urls], dtype=np.float64)
    y = np.array(labels, dtype=np.int64)

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        y,
        test_size=0.20,
        random_state=SEED,
        stratify=y,
    )

    model_comparison: list[dict[str, Any]] = []
    best_entry: dict[str, Any] | None = None

    for name, estimator in _build_candidates():
        t0 = time.perf_counter()
        estimator.fit(x_train, y_train)
        train_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        y_pred = estimator.predict(x_test)
        y_prob = estimator.predict_proba(x_test)[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

        entry = {
            "model_name": name,
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred)), 4),
            "recall": round(float(recall_score(y_test, y_pred)), 4),
            "f1": round(float(f1_score(y_test, y_pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "train_time_ms": train_time_ms,
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "_estimator": estimator,
        }
        model_comparison.append(entry)

        if best_entry is None or (entry["f1"], entry["roc_auc"]) > (
            best_entry["f1"],
            best_entry["roc_auc"],
        ):
            best_entry = entry

    assert best_entry is not None
    best_model = best_entry["_estimator"]
    best_name = best_entry["model_name"]

    feature_importances = _extract_importances(best_model, x_test, y_test)

    benign_mask = y_train == 0
    benign_means = {
        name: round(float(val), 6)
        for name, val in zip(FEATURE_NAMES, x_train[benign_mask].mean(axis=0), strict=True)
    }
    train_stds = {
        name: round(float(max(val, 1e-6)), 6)
        for name, val in zip(FEATURE_NAMES, x_train.std(axis=0), strict=True)
    }

    comparison_summary = [
        {
            "model_name": item["model_name"],
            "accuracy": item["accuracy"],
            "precision": item["precision"],
            "recall": item["recall"],
            "f1": item["f1"],
            "roc_auc": item["roc_auc"],
            "train_time_ms": item["train_time_ms"],
            "selected": item["model_name"] == best_name,
        }
        for item in model_comparison
    ]

    metrics: dict[str, Any] = {
        "model_type": best_name,
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "dataset_size": int(len(urls)),
        "train_size": int(len(x_train)),
        "test_size": int(len(x_test)),
        "feature_count": len(FEATURE_NAMES),
        "accuracy": best_entry["accuracy"],
        "precision": best_entry["precision"],
        "recall": best_entry["recall"],
        "f1": best_entry["f1"],
        "roc_auc": best_entry["roc_auc"],
        "confusion_matrix": best_entry["confusion_matrix"],
        "top_features": dict(list(feature_importances.items())[:8]),
        "model_comparison": comparison_summary,
    }

    bundle = {
        "model": best_model,
        "feature_names": list(FEATURE_NAMES),
        "feature_importances": feature_importances,
        "benign_means": benign_means,
        "train_stds": train_stds,
        "metrics": metrics,
    }

    model_path = target_dir / "model.joblib"
    metrics_path = target_dir / "metrics.json"
    joblib.dump(bundle, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    """CLI entrypoint for training and saving model artifacts."""
    metrics = train_and_save()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
