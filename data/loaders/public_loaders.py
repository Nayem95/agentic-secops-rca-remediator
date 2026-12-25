"""Adapters for public academic datasets (LogHub & CIC-IDS2017).

Converts raw open-access logs into the canonical `TelemetryEvent` JSONL schema so the
exact same hybrid SecOps benchmark runs on both clean-room synthetic Wazuh telemetry and
external academic corpora without code changes.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

from data.generate_logs import write_jsonl
from data.schema import MITRE_MAP, TelemetryEvent

_LOGHUB_LINUX_RE = re.compile(
    r"^(?P<month>[A-Z][a-z]{2})\s+(?P<day>\d{1,2})\s+(?P<time>\d{2}:\d{2}:\d{2})\s+"
    r"(?P<host>\S+)\s+(?P<service>[^:\[]+)(?:\[\d+\])?:\s*(?P<msg>.*)$"
)
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


def _extract_safe_ip(text: str, fallback: str = "198.51.100.1") -> str:
    """Extract an IPv4 if present, else return a clean RFC 5737 documentation IP."""
    match = _IPV4_RE.search(text)
    if not match:
        return fallback
    return match.group(0)


def load_loghub_linux(log_path: Path, max_events: int = 500) -> list[TelemetryEvent]:
    """Parse a LogHub Linux syslog file into normalized TelemetryEvent objects.

    Labels are weakly derived from known auth/security failure signatures ONLY for
    exploratory cross-domain evaluation; always verify ground-truth labels manually
    before citing supervised F1 on external corpora.
    """
    events: list[TelemetryEvent] = []
    with log_path.open("r", encoding="utf-8", errors="replace") as fh:
        for idx, line in enumerate(fh, start=1):
            if len(events) >= max_events:
                break
            line = line.strip()
            if not line:
                continue
            m = _LOGHUB_LINUX_RE.match(line)
            host = m.group("host") if m else "loghub-linux-host"
            msg = m.group("msg") if m else line
            lower = msg.lower()

            if "authentication failure" in lower or "failed password" in lower:
                is_anom, cat = True, "ssh_bruteforce"
            elif "not in sudoers" in lower or "permission denied" in lower:
                is_anom, cat = True, "priv_escalation"
            else:
                is_anom, cat = False, "benign"

            events.append(
                TelemetryEvent(
                    event_id=f"loghub-{idx:05d}",
                    timestamp="2026-01-01T00:00:00+00:00",
                    dataset_origin="loghub",
                    split="external",
                    source="loghub",
                    host=host,
                    src_ip=_extract_safe_ip(msg),
                    dst_port=22 if "ssh" in lower else 0,
                    status_code=0,
                    latency_ms=0.0,
                    rule_level=0,
                    raw_log=line[:500],
                    is_anomaly=is_anom,
                    attack_category=cat,  # type: ignore[arg-type]
                    mitre_technique=MITRE_MAP[cat],
                    template_id=f"loghub_{cat}",
                )
            )
    return events


def load_cicids2017_csv(csv_path: Path, max_events: int = 500) -> list[TelemetryEvent]:
    """Parse a CIC-IDS2017 flow CSV into normalized TelemetryEvent records."""
    label_map = {
        "BENIGN": "benign",
        "FTP-Patator": "ssh_bruteforce",
        "SSH-Patator": "ssh_bruteforce",
        "DoS Hulk": "api_dos_latency",
        "DoS GoldenEye": "api_dos_latency",
        "DoS slowloris": "api_dos_latency",
        "DoS Slowhttptest": "api_dos_latency",
        "DDoS": "api_dos_latency",
        "Web Attack – Sql Injection": "sqli_probe",
        "Web Attack - Sql Injection": "sqli_probe",
    }

    events: list[TelemetryEvent] = []
    with csv_path.open("r", encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader, start=1):
            if len(events) >= max_events:
                break
            norm = {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in row.items() if k}
            raw_label = norm.get("Label", "BENIGN")
            cat = label_map.get(raw_label, "unknown_anomaly" if raw_label.upper() != "BENIGN" else "benign")
            is_anom = cat != "benign"

            try:
                dst_port = int(float(norm.get("Destination Port", 0) or 0))
                dst_port = max(0, min(65535, dst_port))
            except ValueError:
                dst_port = 0

            try:
                flow_dur_us = float(norm.get("Flow Duration", 0) or 0)
                lat_ms = max(0.0, flow_dur_us / 1000.0)
            except ValueError:
                lat_ms = 0.0

            summary = (
                f"cicids2017 dst_port={dst_port} flow_dur_ms={lat_ms:.2f} "
                f"fwd_pkts={norm.get('Total Fwd Packets', '0')} "
                f"bwd_pkts={norm.get('Total Backward Packets', '0')} "
                f"bytes_per_s={norm.get('Flow Bytes/s', '0')}"
            )
            events.append(
                TelemetryEvent(
                    event_id=f"cicids-{idx:05d}",
                    timestamp="2026-01-01T00:00:00+00:00",
                    dataset_origin="cicids2017",
                    split="external",
                    source="cicids2017",
                    host="cicids2017-sensor",
                    src_ip="203.0.113.10",
                    dst_port=dst_port,
                    status_code=0,
                    latency_ms=round(lat_ms, 2),
                    rule_level=0,
                    raw_log=summary,
                    is_anomaly=is_anom,
                    attack_category=cat,  # type: ignore[arg-type]
                    mitre_technique=MITRE_MAP.get(cat, "T1078"),
                    template_id=f"cicids_{cat}",
                )
            )
    return events


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert LogHub or CIC-IDS2017 files to JSONL.")
    parser.add_argument("--dataset", choices=["loghub", "cicids2017"], required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-events", type=int, default=500)
    args = parser.parse_args()

    if args.dataset == "loghub":
        events = load_loghub_linux(args.input, args.max_events)
    else:
        events = load_cicids2017_csv(args.input, args.max_events)

    write_jsonl(args.output, events)
    print(f"Converted {len(events)} {args.dataset} events -> {args.output}")


if __name__ == "__main__":
    main()
