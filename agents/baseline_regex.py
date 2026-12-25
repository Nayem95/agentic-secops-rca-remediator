"""Baseline 1: Static Regex SIEM/Wazuh detection rules."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

from data.schema import TelemetryEvent

_RULES: list[tuple[str, str, re.Pattern[str]]] = [
    (
        "rule_ssh_bruteforce",
        "ssh_bruteforce",
        re.compile(r"(failed password|authentication failure|invalid user).{0,80}ssh", re.IGNORECASE),
    ),
    (
        "rule_priv_esc",
        "priv_escalation",
        re.compile(r"(not in sudoers|chmod u\+s|\bsudo:\s+.*USER=root)", re.IGNORECASE),
    ),
    (
        "rule_sqli",
        "sqli_probe",
        re.compile(r"(union\s+select|'?\s+or\s+'?1'?='?1|drop\s+table|\bselect\b.{0,40}\bfrom\b|SELECT\+)", re.IGNORECASE),
    ),
    (
        "rule_api_dos",
        "api_dos_latency",
        re.compile(r"(rate_limit_exceeded|HTTP/1\.1 503|rt=(?:[1-9]\d{3}|[6-9]\d{2})(?:\.\d+)?ms)", re.IGNORECASE),
    ),
    (
        "rule_storage_tamper",
        "storage_tampering",
        re.compile(r"(integrity checksum changed|unauthorized_write=true|checksum rotation)", re.IGNORECASE),
    ),
]


@dataclass(frozen=True)
class RegexPrediction:
    is_anomaly: bool
    attack_category: str
    matched_rule: str | None
    latency_ms: float


def predict_event(event: TelemetryEvent) -> RegexPrediction:
    """Evaluate a single telemetry event against static SIEM regex rules."""
    t0 = time.perf_counter()
    for rule_name, category, pattern in _RULES:
        if pattern.search(event.raw_log):
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return RegexPrediction(
                is_anomaly=True,
                attack_category=category,
                matched_rule=rule_name,
                latency_ms=elapsed_ms,
            )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return RegexPrediction(
        is_anomaly=False,
        attack_category="benign",
        matched_rule=None,
        latency_ms=elapsed_ms,
    )
