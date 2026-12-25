"""Multi-stage Ansible Playbook Safety, Syntax, Actionability & Grounding Verifier.

Verification Stages:
1. Structural YAML validation (list of plays, hosts restricted to localhost/127.0.0.1).
2. Security policy assertions (blocks destructive shell commands, wildcard rules, secrets).
3. Actionability check (rejects trivial `debug`-only no-ops; requires idempotent containment modules).
4. Grounding check (scores reference to offending `src_ip` and category-appropriate remediation).
5. External `ansible-playbook --syntax-check` subprocess verification (if installed).
6. Optional `ansible-lint` check (gracefully skipped if not installed).
"""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import yaml

from data.schema import VerificationResult

_FORBIDDEN_PATTERNS: list[tuple[str, str]] = [
    (r"rm\s+-rf\s+/(?:\s|$|\*)", "Destructive recursive root deletion detected."),
    (r"chmod\s+777\b", "Overly permissive chmod 777 detected."),
    (r"0\.0\.0\.0/0\s+.*(?:allow|accept)", "Overly permissive 0.0.0.0/0 allow rule detected."),
    (r"(?:curl|wget)\s+[^|]+\|\s*(?:sh|bash)", "Remote pipe-to-shell execution detected."),
    (r"(?:password|api_key|secret)\s*:\s*['\"][^'\"]{6,}['\"]", "Potential hardcoded secret detected."),
]

_ALLOWED_HOSTS = {"localhost", "127.0.0.1"}

_NON_TRIVIAL_MODULES = {
    "ansible.builtin.lineinfile",
    "ansible.builtin.blockinfile",
    "ansible.builtin.copy",
    "ansible.builtin.template",
    "ansible.builtin.file",
    "ansible.builtin.user",
    "ansible.builtin.group",
    "ansible.builtin.systemd",
    "ansible.builtin.service",
    "ansible.builtin.iptables",
    "ansible.builtin.stat",
    "ansible.builtin.replace",
    "ansible.builtin.sysctl",
    "ansible.builtin.command",
    "community.general.ufw",
    "ansible.posix.firewalld",
    "lineinfile",
    "blockinfile",
    "copy",
    "template",
    "file",
    "user",
    "systemd",
    "service",
    "iptables",
    "ufw",
    "stat",
    "replace",
    "sysctl",
}

_CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "ssh_bruteforce": ("ssh", "deny", "block", "drop", "ufw", "iptables", "hosts.deny", "fail2ban", "port"),
    "priv_escalation": ("sudo", "pkexec", "lock", "user", "preload", "audit", "quarantine", "restrict"),
    "sqli_probe": ("waf", "sqli", "deny", "block", "nginx", "filter", "drop", "rate", "rule"),
    "api_dos_latency": ("rate", "limit", "429", "throttle", "block", "drop", "http2", "nginx", "deny"),
    "storage_tampering": ("integrity", "quarantine", "ledger", "immutable", "checksum", "mode", "backup", "file", "audit"),
}

_PLAY_TASK_META = {
    "name",
    "when",
    "register",
    "tags",
    "become",
    "become_user",
    "check_mode",
    "changed_when",
    "failed_when",
    "ignore_errors",
    "vars",
    "notify",
    "loop",
    "with_items",
    "args",
    "environment",
    "no_log",
}


def _check_policy_and_actionability(
    yaml_content: str,
    parsed: object,
    expected_src_ip: str | None = None,
    expected_category: str | None = None,
) -> tuple[list[str], list[str], bool, bool, float, list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    matched_modules: list[str] = []

    if not isinstance(parsed, list) or not parsed:
        return ["Playbook YAML must be a non-empty list of plays."], warnings, False, False, 0.0, []

    non_trivial_found = False
    has_local_conn = False

    for idx, play in enumerate(parsed):
        if not isinstance(play, dict):
            errors.append(f"Play #{idx + 1} must be a mapping.")
            continue
        hosts = str(play.get("hosts", "")).strip()
        if hosts not in _ALLOWED_HOSTS:
            errors.append(
                f"Play #{idx + 1} targets disallowed host '{hosts}'; clean-room mode requires localhost."
            )
        if str(play.get("connection", "")).strip() == "local":
            has_local_conn = True

        tasks = play.get("tasks")
        if not isinstance(tasks, list) or not tasks:
            errors.append(f"Play #{idx + 1} must define a non-empty 'tasks' list.")
            continue
        for t_idx, task in enumerate(tasks):
            if not isinstance(task, dict):
                errors.append(f"Play #{idx + 1} task #{t_idx + 1} must be a mapping.")
                continue
            if "name" not in task:
                warnings.append(f"Play #{idx + 1} task #{t_idx + 1} is missing a descriptive 'name'.")
            task_keys = set(task.keys()) - _PLAY_TASK_META
            for key in sorted(task_keys):
                if key in _NON_TRIVIAL_MODULES:
                    non_trivial_found = True
                    matched_modules.append(key)
            if "ansible.builtin.shell" in task or "shell" in task:
                warnings.append(
                    f"Play #{idx + 1} task #{t_idx + 1} uses 'shell' module; prefer idempotent builtin modules."
                )

    for pattern, message in _FORBIDDEN_PATTERNS:
        if re.search(pattern, yaml_content, re.IGNORECASE):
            errors.append(message)

    actionable_passed = non_trivial_found
    if not actionable_passed:
        errors.append(
            "Playbook is non-actionable (e.g., debug-only no-op). Use at least one idempotent "
            "containment module (e.g., ansible.builtin.lineinfile, blockinfile, copy, file, user, systemd)."
        )

    # Compute grounding score in [0.0, 1.0] across 3 objective criteria
    lower = yaml_content.lower()
    checks: list[bool] = [non_trivial_found]
    if expected_src_ip:
        checks.append(expected_src_ip in yaml_content)
    if expected_category and expected_category in _CATEGORY_KEYWORDS:
        checks.append(any(kw in lower for kw in _CATEGORY_KEYWORDS[expected_category]))
    if has_local_conn:
        checks.append(True)
    else:
        checks.append(False)

    grounding_score = round(sum(1.0 for c in checks if c) / len(checks), 4) if checks else 0.0
    grounding_passed = grounding_score >= 0.66
    if not grounding_passed:
        warnings.append(
            f"Playbook grounding score={grounding_score:.2f} below 0.66 (check src_ip/action relevance)."
        )

    return errors, warnings, actionable_passed, grounding_passed, grounding_score, sorted(set(matched_modules))


def validate_ansible_playbook(
    yaml_content: str,
    save_dir: Path | None = None,
    filename_prefix: str = "remediation",
    expected_src_ip: str | None = None,
    expected_category: str | None = None,
) -> VerificationResult:
    """Validate an agent-generated Ansible playbook against schema, policy, actionability, grounding, and syntax."""
    cleaned = yaml_content.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:ya?ml)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
    errors: list[str] = []
    warnings: list[str] = []

    if not cleaned:
        return VerificationResult(
            passed=False,
            syntax_passed=False,
            policy_passed=False,
            actionable_passed=False,
            grounding_passed=False,
            grounding_score=0.0,
            errors=["Empty playbook YAML."],
            sha256=digest,
        )

    try:
        parsed = yaml.safe_load(cleaned)
    except yaml.YAMLError as exc:
        return VerificationResult(
            passed=False,
            syntax_passed=False,
            policy_passed=False,
            actionable_passed=False,
            grounding_passed=False,
            grounding_score=0.0,
            errors=[f"YAML parse error: {exc}"],
            sha256=digest,
        )

    (
        policy_errors,
        policy_warnings,
        actionable_passed,
        grounding_passed,
        grounding_score,
        matched_modules,
    ) = _check_policy_and_actionability(
        cleaned,
        parsed,
        expected_src_ip=expected_src_ip,
        expected_category=expected_category,
    )
    warnings.extend(policy_warnings)
    policy_passed = not any(
        "disallowed host" in e
        or "Destructive" in e
        or "chmod 777" in e
        or "0.0.0.0/0" in e
        or "pipe-to-shell" in e
        or "hardcoded secret" in e
        or "mapping" in e
        or "list of plays" in e
        or "tasks" in e
        for e in policy_errors
    )
    errors.extend(policy_errors)

    syntax_passed = True
    used_external_ansible = False
    lint_passed: bool | None = None

    ansible_bin = shutil.which("ansible-playbook")
    lint_bin = shutil.which("ansible-lint")

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yml", prefix=f"{filename_prefix}_", delete=False, encoding="utf-8"
    ) as tmp:
        tmp.write(cleaned + "\n")
        tmp_path = Path(tmp.name)

    try:
        if ansible_bin:
            used_external_ansible = True
            proc = subprocess.run(
                [ansible_bin, "--syntax-check", "-i", "localhost,", str(tmp_path)],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.returncode != 0:
                syntax_passed = False
                detail = (proc.stderr or proc.stdout).strip()
                errors.append(f"ansible-playbook --syntax-check failed: {detail}")
        else:
            warnings.append("ansible-playbook binary not found; performed structural YAML + policy checks only.")

        if lint_bin and syntax_passed:
            lint_proc = subprocess.run(
                [lint_bin, "--nocolor", str(tmp_path)],
                capture_output=True,
                text=True,
                timeout=45,
                check=False,
            )
            lint_passed = lint_proc.returncode == 0
            if not lint_passed:
                warnings.append(f"ansible-lint findings: {(lint_proc.stdout or lint_proc.stderr)[:400]}")

        passed = syntax_passed and policy_passed and actionable_passed
        if passed and save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            out_file = save_dir / f"{filename_prefix}_{digest[:10]}.yml"
            out_file.write_text(cleaned + "\n", encoding="utf-8")

        return VerificationResult(
            passed=passed,
            syntax_passed=syntax_passed,
            policy_passed=policy_passed,
            actionable_passed=actionable_passed,
            grounding_passed=grounding_passed,
            grounding_score=grounding_score,
            matched_modules=matched_modules,
            lint_passed=lint_passed,
            used_external_ansible=used_external_ansible,
            errors=errors,
            warnings=warnings,
            sha256=digest,
        )
    finally:
        tmp_path.unlink(missing_ok=True)
