"""Lexical and statistical URL feature extraction for phishing detection."""

from __future__ import annotations

import math
import re
from collections import Counter
from urllib.parse import urlparse

IPV4_RE = re.compile(
    r"^(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)$"
)
HEX_OR_INT_IP_RE = re.compile(r"^(?:0x[0-9a-f]+|\d{7,12})$", re.IGNORECASE)

SUSPICIOUS_KEYWORDS: tuple[str, ...] = (
    "login",
    "signin",
    "sign-in",
    "verify",
    "verification",
    "secure",
    "security",
    "account",
    "update",
    "confirm",
    "banking",
    "password",
    "credential",
    "wallet",
    "support",
    "webscr",
    "ebayisapi",
    "billing",
    "suspend",
    "unlock",
    "alert",
    "cmd",
    "dispatch",
    "recover",
    "auth",
)

SUSPICIOUS_TLDS: frozenset[str] = frozenset(
    {
        "xyz",
        "top",
        "tk",
        "ml",
        "ga",
        "cf",
        "gq",
        "click",
        "work",
        "zip",
        "pw",
        "buzz",
        "cam",
        "cfd",
        "sbs",
        "icu",
        "rest",
        "vip",
        "loan",
        "club",
        "online",
        "site",
        "info",
        "ru",
    }
)

PROTECTED_BRANDS: tuple[str, ...] = (
    "paypal",
    "apple",
    "google",
    "microsoft",
    "amazon",
    "netflix",
    "chase",
    "wellsfargo",
    "bankofamerica",
    "citibank",
    "github",
    "facebook",
    "instagram",
    "linkedin",
    "dropbox",
    "dhl",
    "fedex",
    "coinbase",
    "binance",
    "steam",
    "adobe",
)

TRUSTED_BRAND_TLDS: frozenset[str] = frozenset({"com", "org", "net", "io", "co", "dev"})

FEATURE_NAMES: tuple[str, ...] = (
    "url_length",
    "hostname_length",
    "path_length",
    "dot_count",
    "hyphen_count",
    "underscore_count",
    "slash_count",
    "question_count",
    "equal_count",
    "has_at_symbol",
    "digit_count",
    "digit_ratio",
    "special_char_ratio",
    "shannon_entropy",
    "hostname_entropy",
    "subdomain_depth",
    "path_depth",
    "has_ip_address",
    "is_https",
    "suspicious_keyword_count",
    "suspicious_tld",
    "brand_impersonation",
)

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "url_length": "Total character length of the URL",
    "hostname_length": "Character length of the parsed hostname",
    "path_length": "Character length of the URL path",
    "dot_count": "Number of dots (.) in the URL",
    "hyphen_count": "Number of hyphens (-) in the URL",
    "underscore_count": "Number of underscores (_) in the URL",
    "slash_count": "Number of forward slashes (/) in the URL",
    "question_count": "Number of query delimiters (?) in the URL",
    "equal_count": "Number of key-value assignments (=) in the URL",
    "has_at_symbol": "Presence of @ symbol used for credential/host obfuscation",
    "digit_count": "Total numeric digits in the URL",
    "digit_ratio": "Proportion of numeric characters in the URL",
    "special_char_ratio": "Proportion of non-alphanumeric characters in the URL",
    "shannon_entropy": "Information entropy of the full URL string",
    "hostname_entropy": "Information entropy of the hostname",
    "subdomain_depth": "Number of subdomain levels above the registrable domain",
    "path_depth": "Number of segments in the URL path",
    "has_ip_address": "Hostname is a raw IPv4, integer, or hex IP address",
    "is_https": "Uses HTTPS transport scheme (1 = HTTPS, 0 = non-HTTPS)",
    "suspicious_keyword_count": "Count of phishing-associated security/auth tokens",
    "suspicious_tld": "Top-level domain belongs to a high-abuse TLD list",
    "brand_impersonation": "Known brand name appears outside its official domain",
}


def shannon_entropy(text: str) -> float:
    """Compute base-2 Shannon entropy for a string."""
    if not text:
        return 0.0
    length = len(text)
    counts = Counter(text)
    return float(-sum((count / length) * math.log2(count / length) for count in counts.values()))


def _safe_parse(url: str) -> tuple[str, str, str]:
    """Safely extract (scheme, hostname, path) from arbitrary or malformed URL strings."""
    cleaned = (url or "").strip()
    if not cleaned:
        return "", "", ""

    has_scheme = "://" in cleaned
    candidate = cleaned if has_scheme else f"http://{cleaned}"

    try:
        parsed = urlparse(candidate)
        scheme = parsed.scheme.lower() if has_scheme else ""
        netloc = parsed.netloc
        path = parsed.path or ""
    except ValueError:
        # Malformed bracketed IPv6 or port values: fall back to basic splitting.
        scheme = cleaned.split("://", 1)[0].lower() if has_scheme else ""
        remainder = cleaned.split("://", 1)[1] if has_scheme else cleaned
        netloc, _, rest = remainder.partition("/")
        path = f"/{rest}" if rest else ""

    # Strip userinfo and port cleanly even on malformed inputs
    host_part = netloc.rsplit("@", 1)[-1]
    if host_part.startswith("["):
        hostname = host_part.split("]", 1)[0].lstrip("[")
    else:
        hostname = host_part.split(":", 1)[0]
    return scheme, hostname.lower(), path


def _is_ip_host(hostname: str) -> bool:
    """Return True if hostname is an IPv4, integer, hex, or IPv6 literal."""
    if not hostname:
        return False
    if IPV4_RE.match(hostname) or HEX_OR_INT_IP_RE.match(hostname):
        return True
    return ":" in hostname


def _detect_brand_impersonation(lower_url: str, hostname: str, is_ip: bool) -> float:
    """Return 1.0 if a protected brand appears outside its legitimate registrable domain."""
    host_parts = [p for p in hostname.split(".") if p]
    sld = host_parts[-2] if len(host_parts) >= 2 and not is_ip else ""
    tld = host_parts[-1] if len(host_parts) >= 2 and not is_ip else ""

    for brand in PROTECTED_BRANDS:
        if brand in lower_url:
            if sld == brand and tld in TRUSTED_BRAND_TLDS:
                continue
            return 1.0
    return 0.0


def extract_features_dict(url: str) -> dict[str, float]:
    """Extract a deterministic dictionary of lexical features from a URL string."""
    cleaned = (url or "").strip()
    lower_url = cleaned.lower()
    scheme, hostname, path = _safe_parse(cleaned)

    url_len = len(cleaned)
    host_len = len(hostname)
    path_len = len(path)

    dot_count = cleaned.count(".")
    hyphen_count = cleaned.count("-")
    underscore_count = cleaned.count("_")
    slash_count = cleaned.count("/")
    question_count = cleaned.count("?")
    equal_count = cleaned.count("=")
    has_at_symbol = 1.0 if "@" in cleaned else 0.0

    digit_count = sum(ch.isdigit() for ch in cleaned)
    special_count = sum(not ch.isalnum() for ch in cleaned)
    denom = float(max(url_len, 1))
    digit_ratio = digit_count / denom
    special_char_ratio = special_count / denom

    url_entropy = shannon_entropy(cleaned)
    host_entropy = shannon_entropy(hostname)

    is_ip = _is_ip_host(hostname)
    host_parts = [p for p in hostname.split(".") if p]
    subdomain_depth = float(max(0, len(host_parts) - 2)) if not is_ip and host_parts else 0.0

    path_segments = [seg for seg in path.split("/") if seg]
    path_depth = float(len(path_segments))

    is_https = 1.0 if scheme == "https" else 0.0
    suspicious_keyword_count = float(sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in lower_url))

    tld = host_parts[-1] if len(host_parts) >= 2 and not is_ip else ""
    suspicious_tld = 1.0 if tld in SUSPICIOUS_TLDS else 0.0

    brand_impersonation = _detect_brand_impersonation(lower_url, hostname, is_ip)

    return {
        "url_length": float(url_len),
        "hostname_length": float(host_len),
        "path_length": float(path_len),
        "dot_count": float(dot_count),
        "hyphen_count": float(hyphen_count),
        "underscore_count": float(underscore_count),
        "slash_count": float(slash_count),
        "question_count": float(question_count),
        "equal_count": float(equal_count),
        "has_at_symbol": has_at_symbol,
        "digit_count": float(digit_count),
        "digit_ratio": round(digit_ratio, 6),
        "special_char_ratio": round(special_char_ratio, 6),
        "shannon_entropy": round(url_entropy, 6),
        "hostname_entropy": round(host_entropy, 6),
        "subdomain_depth": subdomain_depth,
        "path_depth": path_depth,
        "has_ip_address": 1.0 if is_ip else 0.0,
        "is_https": is_https,
        "suspicious_keyword_count": suspicious_keyword_count,
        "suspicious_tld": suspicious_tld,
        "brand_impersonation": brand_impersonation,
    }


def extract_feature_vector(url: str) -> list[float]:
    """Extract ordered numeric feature vector matching FEATURE_NAMES."""
    features = extract_features_dict(url)
    return [features[name] for name in FEATURE_NAMES]


def extract_url_anatomy(url: str) -> dict[str, str | list[str]]:
    """Decompose a URL into structural parts and matched suspicious tokens for UI inspection."""
    cleaned = (url or "").strip()
    lower_url = cleaned.lower()
    scheme, hostname, path = _safe_parse(cleaned)
    is_ip = _is_ip_host(hostname)
    host_parts = [p for p in hostname.split(".") if p]

    if is_ip:
        tld = "ip-literal"
    elif len(host_parts) >= 2:
        tld = host_parts[-1]
    else:
        tld = "(none)"

    matched_keywords = [kw for kw in SUSPICIOUS_KEYWORDS if kw in lower_url]

    return {
        "scheme": scheme or "(none)",
        "hostname": hostname or "(none)",
        "tld": tld,
        "path": path or "/",
        "matched_keywords": matched_keywords,
    }
