"""Clean-room synthetic Wazuh-style multi-source FinTech telemetry generator.

Features for research rigor:
1. 100% synthetic hosts & RFC 5737 documentation IPs (192.0.2.x, 198.51.100.x, 203.0.113.x).
2. Disjoint host/IP pools across train, test_standard, and test_drift splits (zero memorization).
3. Realistic benign hard negatives (authorized sudo, settlement latency spikes, health checks,
   developer SQL discussions) to properly stress-test alert fatigue (FPR).
4. Unseen Concept-Drift attack mutations (URL/hex/comment obfuscated SQLi, non-standard ports,
   low-and-slow credential stuffing, indirect priv-esc via pkexec/LD_PRELOAD, stealth tampering).
5. Built-in leakage & schema validator (`--validate-only`).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.schema import MITRE_MAP, TelemetryEvent, is_clean_room_ip  # noqa: E402

SPLIT_HOSTS = {
    "train": [
        "mock-pay-switch-01",
        "mock-pay-switch-02",
        "mock-auth-gw-01",
        "mock-vault-node-01",
    ],
    "test_standard": [
        "mock-pay-switch-03",
        "mock-auth-gw-02",
        "mock-vault-node-02",
    ],
    "test_drift": [
        "mock-pay-edge-04",
        "mock-iam-bastion-03",
        "mock-ledger-store-04",
    ],
}

SPLIT_SUBNET_PREFIX = {
    "train": "192.0.2.",
    "test_standard": "198.51.100.",
    "test_drift": "203.0.113.",
}


def _rand_ip(rng: random.Random, split: str) -> str:
    prefix = SPLIT_SUBNET_PREFIX[split]
    return f"{prefix}{rng.randint(10, 240)}"


def _rand_ts(rng: random.Random, base: datetime) -> str:
    offset = timedelta(seconds=rng.randint(0, 86400 * 14))
    return (base + offset).isoformat()


def _make_benign_event(
    rng: random.Random, idx: int, split: str, base: datetime, hard_negative: bool = False
) -> TelemetryEvent:
    host = rng.choice(SPLIT_HOSTS[split])
    src_ip = _rand_ip(rng, split)
    ts = _rand_ts(rng, base)

    if hard_negative:
        choice = rng.choice(["hn_sudo", "hn_latency", "hn_sql_text", "hn_ssh_key", "hn_backup"])
        if choice == "hn_sudo":
            user = rng.choice(["svc_deployer", "ops_automation", "backup_agent"])
            raw = (
                f"wazuh-auth[{rng.randint(1000,9999)}]: {host} sudo: {user} : "
                f"TTY=unknown ; PWD=/opt/pay ; USER=root ; COMMAND=/usr/bin/systemctl reload nginx "
                f"(change_ticket=CHG-{rng.randint(4000,9999)}, approved=true)"
            )
            return TelemetryEvent(
                event_id=f"{split}-{idx:05d}",
                timestamp=ts,
                split=split,
                source="auth",
                host=host,
                src_ip=src_ip,
                dst_port=22,
                status_code=rng.choice([200, 403]),
                latency_ms=round(rng.uniform(12, 68), 2),
                rule_level=rng.randint(5, 8),
                raw_log=raw,
                is_anomaly=False,
                attack_category="benign",
                mitre_technique="NONE",
                is_hard_negative=True,
                template_id="benign_hn_sudo",
            )
        if choice == "hn_latency":
            lat = round(rng.uniform(680, 1850), 2)
            raw = (
                f"{host} payment-api POST /v2/settlement/batch HTTP/1.1 200 "
                f"rt={lat}ms records={rng.randint(800,3200)} window=eod_reconciliation "
                f"client_ip={src_ip} status=completed"
            )
            return TelemetryEvent(
                event_id=f"{split}-{idx:05d}",
                timestamp=ts,
                split=split,
                source="payment_api",
                host=host,
                src_ip=src_ip,
                dst_port=443,
                status_code=rng.choice([200, 429, 503]),
                latency_ms=lat,
                rule_level=rng.randint(4, 8),
                raw_log=raw,
                is_anomaly=False,
                attack_category="benign",
                mitre_technique="NONE",
                is_hard_negative=True,
                template_id="benign_hn_eod_latency",
            )
        if choice == "hn_sql_text":
            raw = (
                f"{host} nginx GET /docs/api?q=how+to+use+SELECT+clause+safely HTTP/1.1 200 "
                f"rt={rng.uniform(15,65):.1f}ms ua='Mozilla/5.0' src={src_ip}"
            )
            return TelemetryEvent(
                event_id=f"{split}-{idx:05d}",
                timestamp=ts,
                split=split,
                source="nginx",
                host=host,
                src_ip=src_ip,
                dst_port=443,
                status_code=rng.choice([200, 400]),
                latency_ms=round(rng.uniform(15, 85), 2),
                rule_level=rng.randint(3, 7),
                raw_log=raw,
                is_anomaly=False,
                attack_category="benign",
                mitre_technique="NONE",
                is_hard_negative=True,
                template_id="benign_hn_sql_docs",
            )
        if choice == "hn_ssh_key":
            raw = (
                f"wazuh-auth[{rng.randint(1000,9999)}]: {host} sshd: Accepted publickey for "
                f"ci_runner from {src_ip} port {rng.randint(40000,65000)} ssh2: "
                f"ED25519 SHA256:mockCleanRoomKey retry_after_password_prompt=0"
            )
            return TelemetryEvent(
                event_id=f"{split}-{idx:05d}",
                timestamp=ts,
                split=split,
                source="auth",
                host=host,
                src_ip=src_ip,
                dst_port=22,
                status_code=rng.choice([200, 401]),
                latency_ms=round(rng.uniform(8, 65), 2),
                rule_level=rng.randint(3, 6),
                raw_log=raw,
                is_anomaly=False,
                attack_category="benign",
                mitre_technique="NONE",
                is_hard_negative=True,
                template_id="benign_hn_ssh_pubkey",
            )
        raw = (
            f"{host} storage-fim: Scheduled checksum rotation completed on "
            f"/var/lib/ledger/archive_{rng.randint(10,99)}.tar.zst by backup_agent "
            f"(signed_manifest=verified, src={src_ip})"
        )
        return TelemetryEvent(
            event_id=f"{split}-{idx:05d}",
            timestamp=ts,
            split=split,
            source="storage",
            host=host,
            src_ip=src_ip,
            dst_port=443,
            status_code=rng.choice([200, 500]),
            latency_ms=round(rng.uniform(90, 290), 2),
            rule_level=rng.randint(4, 8),
            raw_log=raw,
            is_anomaly=False,
            attack_category="benign",
            mitre_technique="NONE",
            is_hard_negative=True,
            template_id="benign_hn_backup_fim",
        )

    # Normal operational telemetry
    source = rng.choice(["auth", "nginx", "payment_api", "storage"])
    if source == "auth":
        user = rng.choice(["app_ops", "auditor_ro", "net_admin", "deploy_bot"])
        raw = (
            f"{host} sshd[{rng.randint(1000,9999)}]: Accepted publickey for {user} "
            f"from {src_ip} port {rng.randint(35000,61000)} ssh2"
        )
        port, status, lat, lvl, tpl = 22, 200, rng.uniform(5, 25), 2, "benign_auth_ok"
    elif source == "nginx":
        ep = rng.choice(["/healthz", "/api/v1/status", "/metrics", "/v1/merchants/profile"])
        raw = (
            f"{host} nginx {src_ip} GET {ep} HTTP/1.1 200 "
            f"bytes={rng.randint(240,4800)} rt={rng.uniform(4,55):.1f}ms"
        )
        port, status, lat, lvl, tpl = 443, 200, rng.uniform(4, 55), 2, "benign_nginx_200"
    elif source == "payment_api":
        ep = rng.choice(["/v2/auth", "/v2/capture", "/v2/token/verify", "/v2/balance"])
        lat = rng.uniform(18, 130)
        raw = (
            f"{host} payment-api POST {ep} HTTP/1.1 200 "
            f"rt={lat:.1f}ms tx_state=authorized src={src_ip}"
        )
        port, status, lvl, tpl = 443, 200, 2, "benign_payment_ok"
    else:
        raw = (
            f"{host} storage-agent: Periodic integrity heartbeat OK on "
            f"/var/lib/ledger/shard-{rng.randint(1,6)} sha256_match=true src={src_ip}"
        )
        port, status, lat, lvl, tpl = 5432, 200, rng.uniform(10, 45), 2, "benign_storage_ok"

    return TelemetryEvent(
        event_id=f"{split}-{idx:05d}",
        timestamp=ts,
        split=split,
        source=source,
        host=host,
        src_ip=src_ip,
        dst_port=port,
        status_code=status,
        latency_ms=round(lat, 2),
        rule_level=lvl,
        raw_log=raw,
        is_anomaly=False,
        attack_category="benign",
        mitre_technique="NONE",
        template_id=tpl,
    )


def _make_standard_attack(
    rng: random.Random, idx: int, split: str, base: datetime, category: str
) -> TelemetryEvent:
    host = rng.choice(SPLIT_HOSTS[split])
    src_ip = _rand_ip(rng, split)
    ts = _rand_ts(rng, base)

    if category == "ssh_bruteforce":
        user = rng.choice(["root", "admin", "oracle", "postgres", "ubuntu"])
        attempts = rng.randint(18, 95)
        raw = (
            f"{host} sshd[{rng.randint(1000,9999)}]: Failed password for invalid user {user} "
            f"from {src_ip} port 22 ssh2 ({attempts} failures in 60s, pam_unix authentication failure)"
        )
        source, port, status, lat, lvl = "auth", 22, 401, rng.uniform(40, 120), 10
    elif category == "priv_escalation":
        raw = (
            f"{host} sudo: guest_svc : user NOT in sudoers ; TTY=pts/1 ; PWD=/tmp ; "
            f"USER=root ; COMMAND=/bin/sh -c 'chmod u+s /bin/bash' src={src_ip}"
        )
        source, port, status, lat, lvl = "auth", 22, 403, rng.uniform(15, 60), 12
    elif category == "sqli_probe":
        payload = rng.choice(
            [
                "' OR '1'='1' --",
                "1 UNION SELECT password_hash FROM users--",
                "admin'; DROP TABLE transactions; --",
            ]
        )
        raw = (
            f"{host} nginx {src_ip} GET /v2/accounts?id={payload} HTTP/1.1 400 "
            f"rt={rng.uniform(25,90):.1f}ms waf_alert=sqli_signature"
        )
        source, port, status, lat, lvl = "nginx", 443, 400, rng.uniform(25, 90), 10
    elif category == "api_dos_latency":
        lat = rng.uniform(2600, 9800)
        rps = rng.randint(900, 4500)
        raw = (
            f"{host} payment-api POST /v2/auth HTTP/1.1 503 "
            f"rt={lat:.1f}ms rate_limit_exceeded=true rps={rps} src={src_ip}"
        )
        source, port, status, lvl = "payment_api", 443, 503, 11
    else:  # storage_tampering
        target = rng.choice(
            [
                "/var/lib/ledger/settlement.db",
                "/etc/payment-keys/signing.pem",
                "/var/log/audit/audit.log",
            ]
        )
        raw = (
            f"{host} wazuh-syscheck: Integrity checksum changed for {target} "
            f"(unauthorized_write=true, old_sha256=aaaa, new_sha256=dead, src={src_ip})"
        )
        source, port, status, lat, lvl = "storage", 0, 500, rng.uniform(50, 210), 13

    return TelemetryEvent(
        event_id=f"{split}-{idx:05d}",
        timestamp=ts,
        split=split,
        source=source,
        host=host,
        src_ip=src_ip,
        dst_port=port,
        status_code=status,
        latency_ms=round(lat, 2),
        rule_level=lvl,
        raw_log=raw,
        is_anomaly=True,
        attack_category=category,  # type: ignore[arg-type]
        mitre_technique=MITRE_MAP[category],
        template_id=f"std_{category}",
    )


def _make_drift_attack(
    rng: random.Random, idx: int, base: datetime, category: str
) -> TelemetryEvent:
    """Concept-drift mutations designed to evade static regex and shallow bag-of-words ML."""
    split = "test_drift"
    host = rng.choice(SPLIT_HOSTS[split])
    src_ip = _rand_ip(rng, split)
    ts = _rand_ts(rng, base)

    if category == "ssh_bruteforce":
        non_std_port = rng.choice([2222, 2200, 22222, 5022])
        user = rng.choice(["finops", "sec_svc", "k8s_admin", "vault_mgr"])
        raw = (
            f"{host} remote-shell-daemon[{rng.randint(1000,9999)}]: kex_exchange_probe "
            f"repeated credential rejection for principal={user} peer={src_ip}:{non_std_port} "
            f"count={rng.randint(9,24)} pacing=low_and_slow window=15m"
        )
        source, port, status, lat, lvl, drift = (
            "auth",
            non_std_port,
            rng.choice([200, 401]),
            rng.uniform(15, 180),
            rng.randint(2, 5),
            "non_standard_port_low_and_slow",
        )
    elif category == "priv_escalation":
        raw = (
            f"{host} audit-execve: process pid={rng.randint(2000,9999)} uid=1004->euid=0 "
            f"binary=/usr/bin/pkexec env_override=LD_PRELOAD:/dev/shm/libshim.so "
            f"parent=worker-pool peer={src_ip}"
        )
        source, port, status, lat, lvl, drift = (
            "auth",
            rng.choice([0, 22]),
            rng.choice([200, 403]),
            rng.uniform(15, 90),
            rng.randint(2, 5),
            "indirect_pkexec_ld_preload",
        )
    elif category == "sqli_probe":
        obf = rng.choice(
            [
                "%27%20%6f%72%20%31%3d%31%2f%2a%2a%2f%2d%2d",
                "1/**/UnIoN/**/AlL/**/SeLeCt/**/0x70617373",
                "char(39)+waitfor+delay+'0:0:5'--",
            ]
        )
        raw = (
            f"{host} edge-proxy {src_ip} POST /v3/graphql/lookup payload_filter={obf} "
            f"http_status=200 db_eval_ms={rng.uniform(120,1600):.1f} content_type=application/json"
        )
        source, port, status, lat, lvl, drift = (
            "nginx",
            443,
            200,
            rng.uniform(120, 1600),
            rng.randint(2, 4),
            "obfuscated_blind_sqli",
        )
    elif category == "api_dos_latency":
        lat = rng.uniform(450, 1850)
        raw = (
            f"{host} payment-gateway: HTTP/2 stream reset storm (RST_STREAM flood) "
            f"slow_body_drip=12bytes/s active_conns={rng.randint(1400,2900)} "
            f"worker_pool_saturation=97% median_wait={lat:.1f}ms origin={src_ip}"
        )
        source, port, status, lat, lvl, drift = (
            "payment_api",
            443,
            rng.choice([200, 429]),
            lat,
            rng.randint(2, 5),
            "http2_rapid_reset_slow_drip",
        )
    else:  # storage_tampering
        target = rng.choice(
            [
                "/srv/ledger/wal_segment_0042.bin",
                "/var/lib/vault/seal_metadata.json",
                "/mnt/archive/txn_journal.parquet",
            ]
        )
        raw = (
            f"{host} kernel-inotify: out-of-band inode mtime/xattr mutation on {target} "
            f"actor_pid={rng.randint(3000,9999)} proc=python3 -c 'truncate' "
            f"outside_maintenance_window=true origin={src_ip}"
        )
        source, port, status, lat, lvl, drift = (
            "storage",
            rng.choice([0, 443, 5432]),
            rng.choice([200, 500]),
            rng.uniform(25, 190),
            rng.randint(2, 5),
            "stealth_xattr_truncate_mutation",
        )

    return TelemetryEvent(
        event_id=f"test_drift-{idx:05d}",
        timestamp=ts,
        split=split,
        source=source,
        host=host,
        src_ip=src_ip,
        dst_port=port,
        status_code=status,
        latency_ms=round(lat, 2),
        rule_level=lvl,
        raw_log=raw,
        is_anomaly=True,
        attack_category=category,  # type: ignore[arg-type]
        mitre_technique=MITRE_MAP[category],
        drift_type=drift,
        template_id=f"drift_{category}",
    )


def generate_split(
    rng: random.Random,
    split: str,
    n_benign: int,
    n_hard_neg: int,
    n_attacks: int,
    base: datetime,
) -> list[TelemetryEvent]:
    categories = [
        "ssh_bruteforce",
        "priv_escalation",
        "sqli_probe",
        "api_dos_latency",
        "storage_tampering",
    ]
    events: list[TelemetryEvent] = []
    idx = 1

    for _ in range(n_benign):
        events.append(_make_benign_event(rng, idx, split, base, hard_negative=False))
        idx += 1
    for _ in range(n_hard_neg):
        events.append(_make_benign_event(rng, idx, split, base, hard_negative=True))
        idx += 1
    for i in range(n_attacks):
        cat = categories[i % len(categories)]
        if split == "test_drift":
            events.append(_make_drift_attack(rng, idx, base, cat))
        else:
            events.append(_make_standard_attack(rng, idx, split, base, cat))
        idx += 1

    rng.shuffle(events)
    return events


def write_jsonl(path: Path, events: list[TelemetryEvent]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for ev in events:
            fh.write(ev.model_dump_json() + "\n")


def load_jsonl(path: Path) -> list[TelemetryEvent]:
    events: list[TelemetryEvent] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                events.append(TelemetryEvent.model_validate_json(line))
    return events


def _roc_auc_binary(y_true: list[int], scores: list[float]) -> float:
    """Compute exact rank-based ROC-AUC without external deps for shortcut-leakage audits."""
    pos = [s for y, s in zip(y_true, scores) if y == 1]
    neg = [s for y, s in zip(y_true, scores) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def validate_datasets(data_dir: Path) -> dict[str, object]:
    """Validate schema integrity, RFC 5737 safety, and zero host/IP leakage across splits."""
    files = {
        "train": data_dir / "train_logs.jsonl",
        "test_standard": data_dir / "test_standard.jsonl",
        "test_drift": data_dir / "test_drift.jsonl",
    }
    loaded: dict[str, list[TelemetryEvent]] = {}
    summary: dict[str, object] = {}

    for split, fpath in files.items():
        if not fpath.exists():
            raise FileNotFoundError(f"Missing dataset split: {fpath}")
        evs = load_jsonl(fpath)
        if not evs:
            raise ValueError(f"Dataset split is empty: {fpath}")
        for ev in evs:
            if not is_clean_room_ip(ev.src_ip):
                raise ValueError(f"Non-clean-room IP detected in {fpath}: {ev.src_ip}")
        loaded[split] = evs
        cats = Counter(ev.attack_category for ev in evs)
        summary[split] = {
            "count": len(evs),
            "anomalies": sum(1 for e in evs if e.is_anomaly),
            "hard_negatives": sum(1 for e in evs if e.is_hard_negative),
            "categories": dict(sorted(cats.items())),
        }

    # Verify zero host & IP overlap across splits (prevents trivial memorization)
    for a, b in [("train", "test_standard"), ("train", "test_drift"), ("test_standard", "test_drift")]:
        hosts_a = {e.host for e in loaded[a]}
        hosts_b = {e.host for e in loaded[b]}
        ips_a = {e.src_ip for e in loaded[a]}
        ips_b = {e.src_ip for e in loaded[b]}
        if hosts_a & hosts_b:
            raise ValueError(f"Host leakage between {a} and {b}: {hosts_a & hosts_b}")
        if ips_a & ips_b:
            raise ValueError(f"IP leakage between {a} and {b}: {ips_a & ips_b}")

    # Verify drift attack templates do not overlap with train attack templates
    train_atk_tpls = {e.template_id for e in loaded["train"] if e.is_anomaly}
    drift_atk_tpls = {e.template_id for e in loaded["test_drift"] if e.is_anomaly}
    if train_atk_tpls & drift_atk_tpls:
        raise ValueError(f"Attack template leakage into drift set: {train_atk_tpls & drift_atk_tpls}")

    # Shortcut-leakage audit: rule_level alone must NOT trivially solve concept drift (AUC <= 0.80)
    drift_y = [1 if e.is_anomaly else 0 for e in loaded["test_drift"]]
    drift_lvl = [float(e.rule_level) for e in loaded["test_drift"]]
    rule_level_auc_drift = _roc_auc_binary(drift_y, drift_lvl)
    if max(rule_level_auc_drift, 1.0 - rule_level_auc_drift) > 0.80:
        raise ValueError(
            f"Shortcut leakage detected: rule_level alone achieves AUC={rule_level_auc_drift:.3f} on test_drift!"
        )
    summary["shortcut_audit"] = {
        "test_drift_rule_level_auc": round(rule_level_auc_drift, 4),
        "status": "passed",
    }

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or validate synthetic Wazuh SecOps logs.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument("--out-dir", type=Path, default=Path("data"), help="Output directory.")
    parser.add_argument("--train-benign", type=int, default=450)
    parser.add_argument("--train-hard-neg", type=int, default=90)
    parser.add_argument("--train-attacks", type=int, default=360)
    parser.add_argument("--std-benign", type=int, default=140)
    parser.add_argument("--std-hard-neg", type=int, default=40)
    parser.add_argument("--std-attacks", type=int, default=120)
    parser.add_argument("--drift-benign", type=int, default=40)
    parser.add_argument("--drift-hard-neg", type=int, default=40)
    parser.add_argument("--drift-attacks", type=int, default=100)
    parser.add_argument("--validate-only", action="store_true", help="Only validate existing JSONL splits.")
    args = parser.parse_args()

    if not args.validate_only:
        rng = random.Random(args.seed)
        base = datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
        write_jsonl(
            args.out_dir / "train_logs.jsonl",
            generate_split(rng, "train", args.train_benign, args.train_hard_neg, args.train_attacks, base),
        )
        write_jsonl(
            args.out_dir / "test_standard.jsonl",
            generate_split(rng, "test_standard", args.std_benign, args.std_hard_neg, args.std_attacks, base),
        )
        write_jsonl(
            args.out_dir / "test_drift.jsonl",
            generate_split(rng, "test_drift", args.drift_benign, args.drift_hard_neg, args.drift_attacks, base),
        )

    summary = validate_datasets(args.out_dir)
    print(json.dumps(summary, indent=2))
    print("Dataset validation PASSED (clean-room IPs, zero host/IP/drift-template leakage).")


if __name__ == "__main__":
    main()
