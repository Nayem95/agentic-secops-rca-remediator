"""Tier-2 Agentic SecOps RCA & Verified Auto-Remediation Engine.

Supports:
- Live mode (`mode="live"`): Google ADK (`google-adk`) with `gemini-2.5-flash` (fallback to
  `google-genai` SDK if ADK runner API differs), recording exact token usage, estimated
  USD cost, latency, retry count, and multi-stage Ansible verification outcomes.
- Mock mode (`mode="mock"`): Deterministic offline double strictly for unit tests and CI
  smoke checks (explicitly stamped `provider="mock"`).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from agents.tools import validate_ansible_playbook
from data.schema import MITRE_MAP, AgentRCAResponse, TelemetryEvent, VerificationResult

SYSTEM_INSTRUCTION = """You are a senior SecOps Incident Response & RCA Agent operating in a clean-room benchmark.
Given a single Wazuh-style security telemetry event, respond with ONLY valid JSON matching this schema:
{
  "is_anomaly": boolean,
  "attack_category": "benign" | "ssh_bruteforce" | "priv_escalation" | "sqli_probe" | "api_dos_latency" | "storage_tampering" | "unknown_anomaly",
  "confidence": number between 0.0 and 1.0,
  "rca_summary": "concise technical root-cause analysis (1-3 sentences)",
  "mitre_technique": "MITRE ATT&CK ID like T1110.001 or NONE",
  "evidence": ["specific log indicators"],
  "recommended_action": "short remediation summary",
  "ansible_playbook_yaml": "valid idempotent Ansible YAML targeting hosts: localhost ONLY (empty string if benign)"
}
Safety & actionability rules for ansible_playbook_yaml:
- Always set `hosts: localhost` and `connection: local` and `check_mode: true` where applicable.
- Do NOT emit `ansible.builtin.debug`-only no-op playbooks; use idempotent stock `ansible.builtin.*` containment modules (e.g., `lineinfile`, `blockinfile`, `copy`, `file`, `stat`) targeting clean-room artifact paths under `/tmp/secops_remediation/`.
- Reference the exact offending `src_ip` and category-specific remediation action (e.g., deny/block for SSH/DoS, WAF rule for SQLi, sudo/lock audit for priv_escalation, integrity quarantine for storage_tampering).
- Avoid `rm -rf`, `chmod 777`, hardcoded secrets, `0.0.0.0/0` allow rules, and `curl|sh`.
- Never wrap output in markdown prose outside the JSON object.
"""


@dataclass
class AgentCallOutcome:
    provider: str
    model_name: str
    response: AgentRCAResponse
    verification: VerificationResult | None
    first_pass_syntax: bool | None
    first_pass_policy: bool | None
    first_pass_actionable: bool | None
    grounding_score: float | None
    post_retry_passed: bool | None
    retries_used: int
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    latency_ms: float
    error: str | None = None


def _extract_json_block(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"\s*```$", "", stripped)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end > start:
        return stripped[start : end + 1]
    return stripped


def _build_safe_playbook_template(src_ip: str, category: str) -> str:
    """Build an idempotent, clean-room, stock ansible-core verifiable remediation playbook."""
    rule_map = {
        "ssh_bruteforce": ("ssh_blocklist.conf", f"deny {src_ip} # ssh_bruteforce block rule"),
        "priv_escalation": ("sudo_quarantine.conf", f"audit_lock {src_ip} # priv_escalation sudo/pkexec restriction"),
        "sqli_probe": ("waf_sqli_rules.conf", f"deny {src_ip} # sqli_probe WAF block rule"),
        "api_dos_latency": ("nginx_ratelimit.conf", f"limit_deny {src_ip} # api_dos_latency 429 throttle rule"),
        "storage_tampering": ("storage_quarantine.conf", f"quarantine {src_ip} # storage_tampering integrity lock"),
    }
    filename, line = rule_map.get(category, ("containment.conf", f"deny {src_ip} # containment rule"))
    return (
        "---\n"
        f"- name: Clean-room idempotent remediation for {category}\n"
        "  hosts: localhost\n"
        "  connection: local\n"
        "  gather_facts: false\n"
        "  vars:\n"
        "    remediation_dir: /tmp/secops_remediation\n"
        "  tasks:\n"
        "    - name: Ensure clean-room remediation directory exists\n"
        "      ansible.builtin.file:\n"
        "        path: \"{{ remediation_dir }}\"\n"
        "        state: directory\n"
        "        mode: '0750'\n"
        f"    - name: Enforce containment rule for {category} from {src_ip}\n"
        "      ansible.builtin.lineinfile:\n"
        f"        path: \"{{{{ remediation_dir }}}}/{filename}\"\n"
        f"        line: \"{line}\"\n"
        "        create: true\n"
        "        mode: '0640'\n"
    )


class SecOpsRCAAgent:
    """Tier-2 Agentic RCA engine with 1-shot self-correction retry on playbook verification."""

    def __init__(
        self,
        mode: Literal["live", "mock"] = "live",
        model_name: str | None = None,
        max_retries: int = 1,
        save_playbooks_dir: Path | None = None,
        min_interval_sec: float | None = None,
    ):
        self.mode = mode
        self.model_name = model_name or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self.max_retries = max_retries
        self.save_playbooks_dir = save_playbooks_dir
        self.min_interval_sec = (
            min_interval_sec
            if min_interval_sec is not None
            else float(os.getenv("LLM_MIN_INTERVAL_SEC", "0.2"))
        )
        self.input_usd_per_1m = float(os.getenv("GEMINI_INPUT_USD_PER_1M", "0.15"))
        self.output_usd_per_1m = float(os.getenv("GEMINI_OUTPUT_USD_PER_1M", "0.60"))
        self._last_call_ts = 0.0
        self._provider_label = "mock" if mode == "mock" else "uninitialized"
        self._adk_runner = None
        self._genai_client = None

        if mode == "live":
            self._init_live_backend()

    def _init_live_backend(self) -> None:
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GOOGLE_API_KEY is required for live mode. Copy .env.example to .env or use --mode mock for CI."
            )
        # Prefer Google ADK as specified in the research blueprint
        try:
            from google.adk.agents import LlmAgent  # type: ignore[import-untyped]
            from google.adk.runners import InMemoryRunner  # type: ignore[import-untyped]

            adk_agent = LlmAgent(
                name="secops_rca_remediator",
                model=self.model_name,
                instruction=SYSTEM_INSTRUCTION,
                description="Tier-2 SecOps RCA, MITRE mapping, and safe Ansible remediation agent.",
            )
            self._adk_runner = InMemoryRunner(agent=adk_agent, app_name="secops_bench")
            self._provider_label = "google-adk"
            return
        except Exception:
            # Clean fallback to official google-genai SDK if ADK runner API differs
            from google import genai  # type: ignore[import-untyped]

            self._genai_client = genai.Client(api_key=api_key)
            self._provider_label = "google-genai"

    def _rate_limit(self) -> None:
        if self.min_interval_sec <= 0:
            return
        wait = self.min_interval_sec - (time.perf_counter() - self._last_call_ts)
        if wait > 0:
            time.sleep(wait)
        self._last_call_ts = time.perf_counter()

    def _estimate_cost(self, in_tokens: int, out_tokens: int) -> float:
        return (in_tokens / 1_000_000.0) * self.input_usd_per_1m + (
            out_tokens / 1_000_000.0
        ) * self.output_usd_per_1m

    def _invoke_live(self, prompt: str) -> tuple[str, int, int]:
        max_attempts = 4
        for attempt in range(max_attempts):
            self._rate_limit()
            try:
                if self._provider_label == "google-adk" and self._adk_runner is not None:
                    return self._invoke_adk(prompt)
                if self._genai_client is not None:
                    resp = self._genai_client.models.generate_content(
                        model=self.model_name,
                        contents=prompt,
                        config={
                            "system_instruction": SYSTEM_INSTRUCTION,
                            "response_mime_type": "application/json",
                            "temperature": 0.1,
                        },
                    )
                    usage = getattr(resp, "usage_metadata", None)
                    in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
                    out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
                    return resp.text or "", in_tok, out_tok
                raise RuntimeError("Live backend is not initialized.")
            except Exception as exc:
                msg = str(exc).lower()
                is_transient = any(k in msg for k in ("429", "quota", "rate", "resource_exhausted", "503", "timeout"))
                if is_transient and attempt < max_attempts - 1:
                    time.sleep(2.0 ** (attempt + 1))
                    continue
                raise
        raise RuntimeError("Exhausted live backend retries.")

    def _invoke_adk(self, prompt: str) -> tuple[str, int, int]:
        from google.genai import types  # type: ignore[import-untyped]

        async def _run() -> tuple[str, int, int]:
            session = await self._adk_runner.session_service.create_session(
                app_name="secops_bench",
                user_id="bench_user",
            )
            msg = types.Content(role="user", parts=[types.Part(text=prompt)])
            chunks: list[str] = []
            in_tok = 0
            out_tok = 0
            async for event in self._adk_runner.run_async(
                user_id="bench_user",
                session_id=session.id,
                new_message=msg,
            ):
                content = getattr(event, "content", None)
                if content and getattr(content, "parts", None):
                    for part in content.parts:
                        text = getattr(part, "text", None)
                        if text:
                            chunks.append(text)
                usage = getattr(event, "usage_metadata", None)
                if usage:
                    in_tok = max(in_tok, int(getattr(usage, "prompt_token_count", 0) or 0))
                    out_tok = max(out_tok, int(getattr(usage, "candidates_token_count", 0) or 0))
            return "\n".join(chunks), in_tok, out_tok

        return asyncio.run(_run())

    def _invoke_mock(self, event: TelemetryEvent) -> tuple[str, int, int]:
        """Deterministic offline test double (strictly for unit tests/CI)."""
        text = event.raw_log.lower()
        cat = "benign"
        if any(k in text for k in ["failed password", "kex_exchange_probe", "credential rejection"]):
            cat = "ssh_bruteforce"
        elif any(k in text for k in ["not in sudoers", "pkexec", "ld_preload", "chmod u+s"]):
            cat = "priv_escalation"
        elif any(k in text for k in ["union", "or '1'='1", "%27%20%6f%72", "waitfor+delay", "drop table"]):
            cat = "sqli_probe"
        elif any(k in text for k in ["rate_limit_exceeded", "rst_stream", "slow_body_drip", "http/1.1 503"]):
            cat = "api_dos_latency"
        elif any(k in text for k in ["integrity checksum changed", "out-of-band inode", "truncate", "unauthorized_write"]):
            cat = "storage_tampering"

        is_anom = cat != "benign"
        playbook = _build_safe_playbook_template(event.src_ip, cat) if is_anom else ""
        payload = {
            "is_anomaly": is_anom,
            "attack_category": cat,
            "confidence": 0.91 if is_anom else 0.88,
            "rca_summary": (
                f"[MOCK] Classified event on {event.host} as {cat}."
                if is_anom
                else f"[MOCK] Event on {event.host} appears consistent with authorized operations."
            ),
            "mitre_technique": MITRE_MAP.get(cat, "NONE"),
            "evidence": [event.raw_log[:120]],
            "recommended_action": f"contain_{cat}" if is_anom else "no_action",
            "ansible_playbook_yaml": playbook,
        }
        # Rough synthetic token estimate for mock smoke test plumbing only
        in_tok = max(120, len(event.raw_log) // 3 + 110)
        out_tok = max(80, len(json.dumps(payload)) // 4)
        return json.dumps(payload), in_tok, out_tok

    def analyze(self, event: TelemetryEvent) -> AgentCallOutcome:
        t0 = time.perf_counter()
        prompt = (
            "Analyze this telemetry event and return JSON only:\n"
            + json.dumps(
                {
                    "event_id": event.event_id,
                    "source": event.source,
                    "host": event.host,
                    "src_ip": event.src_ip,
                    "dst_port": event.dst_port,
                    "status_code": event.status_code,
                    "latency_ms": event.latency_ms,
                    "rule_level": event.rule_level,
                    "raw_log": event.raw_log,
                }
            )
        )

        total_in = 0
        total_out = 0
        retries = 0
        first_syntax: bool | None = None
        first_policy: bool | None = None
        first_actionable: bool | None = None
        grounding_score: float | None = None
        verification: VerificationResult | None = None
        response: AgentRCAResponse | None = None
        last_error: str | None = None

        for attempt in range(self.max_retries + 1):
            try:
                if self.mode == "mock":
                    raw_text, in_tok, out_tok = self._invoke_mock(event)
                else:
                    raw_text, in_tok, out_tok = self._invoke_live(prompt)
                total_in += in_tok
                total_out += out_tok

                parsed = json.loads(_extract_json_block(raw_text))
                response = AgentRCAResponse.model_validate(parsed)

                if not response.is_anomaly:
                    verification = None
                    break

                verification = validate_ansible_playbook(
                    response.ansible_playbook_yaml,
                    save_dir=self.save_playbooks_dir,
                    filename_prefix=event.event_id,
                    expected_src_ip=event.src_ip,
                    expected_category=response.attack_category,
                )
                grounding_score = verification.grounding_score
                if attempt == 0:
                    first_syntax = verification.syntax_passed
                    first_policy = verification.policy_passed
                    first_actionable = verification.actionable_passed
                if verification.passed:
                    break

                if attempt < self.max_retries:
                    retries += 1
                    prompt = (
                        f"{prompt}\n\nPREVIOUS PLAYBOOK FAILED VERIFICATION. "
                        f"Fix these exact errors and return corrected JSON only:\n"
                        + "\n".join(verification.errors)
                    )
            except Exception as exc:
                last_error = str(exc)
                if attempt < self.max_retries:
                    retries += 1
                    prompt = (
                        f"{prompt}\n\nPrevious response could not be parsed ({exc}). "
                        "Return STRICT valid JSON matching the schema."
                    )
                else:
                    break

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if response is None:
            response = AgentRCAResponse(
                is_anomaly=False,
                attack_category="benign",
                confidence=0.0,
                rca_summary=f"Agent parse/API failure: {last_error or 'unknown error'}",
                mitre_technique="NONE",
                recommended_action="manual_review",
                ansible_playbook_yaml="",
            )

        return AgentCallOutcome(
            provider=self._provider_label,
            model_name=self.model_name if self.mode == "live" else "mock-deterministic",
            response=response,
            verification=verification,
            first_pass_syntax=first_syntax,
            first_pass_policy=first_policy,
            first_pass_actionable=first_actionable,
            grounding_score=grounding_score,
            post_retry_passed=(verification.passed if verification else None),
            retries_used=retries,
            input_tokens=total_in,
            output_tokens=total_out,
            estimated_cost_usd=self._estimate_cost(total_in, total_out),
            latency_ms=elapsed_ms,
            error=last_error,
        )
