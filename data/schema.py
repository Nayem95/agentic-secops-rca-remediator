"""Canonical schemas for telemetry events, agent outputs, and benchmark records."""

from __future__ import annotations

import ipaddress
from typing import Literal

from pydantic import BaseModel, Field, field_validator

AttackCategory = Literal[
    "benign",
    "ssh_bruteforce",
    "priv_escalation",
    "sqli_probe",
    "api_dos_latency",
    "storage_tampering",
    "unknown_anomaly",
]

TelemetrySource = Literal["auth", "nginx", "payment_api", "storage", "loghub", "cicids2017"]

MITRE_MAP: dict[str, str] = {
    "benign": "NONE",
    "ssh_bruteforce": "T1110.001",
    "priv_escalation": "T1548.003",
    "sqli_probe": "T1190",
    "api_dos_latency": "T1498.001",
    "storage_tampering": "T1565.001",
    "unknown_anomaly": "T1078",
}

RFC5737_NETWORKS = (
    ipaddress.ip_network("192.0.2.0/24"),
    ipaddress.ip_network("198.51.100.0/24"),
    ipaddress.ip_network("203.0.113.0/24"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("127.0.0.0/8"),
)


def is_clean_room_ip(ip_str: str) -> bool:
    """Return True if an IP belongs to RFC 5737 documentation or RFC 1918 private space."""
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    return any(addr in net for net in RFC5737_NETWORKS)


class TelemetryEvent(BaseModel):
    """Normalized Wazuh-style multi-source telemetry record."""

    event_id: str
    timestamp: str
    dataset_origin: Literal["synthetic_wazuh", "loghub", "cicids2017"] = "synthetic_wazuh"
    split: Literal["train", "test_standard", "test_drift", "external"] = "train"
    source: TelemetrySource
    host: str
    src_ip: str
    dst_port: int = Field(ge=0, le=65535)
    status_code: int = Field(default=0, ge=0, le=599)
    latency_ms: float = Field(default=0.0, ge=0.0)
    rule_level: int = Field(default=3, ge=0, le=15)
    raw_log: str
    is_anomaly: bool
    attack_category: AttackCategory
    mitre_technique: str = "NONE"
    drift_type: str | None = None
    is_hard_negative: bool = False
    template_id: str = "unknown"

    @field_validator("src_ip")
    @classmethod
    def validate_ip_format(cls, value: str) -> str:
        ipaddress.ip_address(value)
        return value


class AgentRCAResponse(BaseModel):
    """Structured JSON contract enforced on Tier-2 Agentic RCA responses."""

    is_anomaly: bool
    attack_category: AttackCategory
    confidence: float = Field(ge=0.0, le=1.0, default=0.8)
    rca_summary: str = Field(min_length=5, max_length=1200)
    mitre_technique: str = Field(default="NONE")
    evidence: list[str] = Field(default_factory=list)
    recommended_action: str = Field(default="no_action")
    ansible_playbook_yaml: str = Field(default="")


class VerificationResult(BaseModel):
    """Result from multi-stage Ansible playbook safety, syntax, and actionability verification."""

    passed: bool
    syntax_passed: bool
    policy_passed: bool
    actionable_passed: bool = True
    grounding_passed: bool = True
    grounding_score: float = Field(default=0.0, ge=0.0, le=1.0)
    matched_modules: list[str] = Field(default_factory=list)
    lint_passed: bool | None = None
    used_external_ansible: bool = False
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    sha256: str = ""
