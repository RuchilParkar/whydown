"""Non-Streamlit session and formatting helpers for the WhyDown UI."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from engine.inference import DiagnosisSession, FaultDiagnosis, NeedQuestion, Result
from engine.memory import WorkingMemory
from engine.questions import format_question
from engine.rules_loader import RuleBase, load_rules_file

RULES_DIR = Path(__file__).resolve().parent.parent / "rules"
LOW_CONFIDENCE_THRESHOLD = 0.50

BRANCH_LABELS: tuple[tuple[str, str], ...] = (
    ("no_internet", "No internet"),
    ("slow_network", "Slow network"),
    ("wifi_issues", "Wi-Fi problems"),
    ("pc_wont_boot", "PC won't boot"),
    ("pc_slow_or_freezing", "PC slow or freezing"),
)

FAULT_LABELS: dict[str, str] = {
    "router_down": "Router down",
    "bad_cable": "Bad Ethernet cable or port",
    "dns_failure": "DNS failure",
    "isp_outage": "ISP outage",
    "dhcp_failure": "DHCP failure",
    "ip_conflict": "IP address conflict",
    "bandwidth_saturation": "Bandwidth saturation",
    "isp_congestion_or_throttling": "ISP congestion or throttling",
    "vpn_or_proxy_overhead": "VPN or proxy overhead",
    "weak_wifi_throughput": "Weak Wi-Fi throughput",
    "background_sync_saturation": "Background sync saturation",
    "router_buffer_bloat": "Router buffer bloat",
    "weak_wifi_signal": "Weak Wi-Fi signal",
    "wifi_channel_interference": "Wi-Fi channel interference",
    "router_hardware_or_overheating": "Router hardware or overheating",
    "driver_problem": "Wi-Fi driver or adapter problem",
    "wifi_power_saving_disconnect": "Wi-Fi power-saving disconnect",
    "wifi_auth_mismatch": "Wi-Fi password or security mismatch",
    "psu_failure": "PSU failure",
    "power_cord_or_outlet_issue": "Power cord or wall outlet issue",
    "monitor_or_display_cable_issue": "Monitor or display cable issue",
    "ram_fault": "RAM fault",
    "corrupted_os_or_bootloader": "Corrupted OS or bootloader",
    "failing_storage_drive": "Failing storage drive",
    "overheating": "CPU/GPU overheating",
    "disk_full": "Disk full",
    "ram_exhaustion_or_startup_bloat": "RAM exhaustion or startup bloat",
    "malware": "Malware",
    "slow_or_failing_hdd": "Slow or failing HDD",
}


def available_branches(rules_dir: Path | str = RULES_DIR) -> list[tuple[str, str]]:
    """Return (branch_id, label) pairs for branch JSON files present in rules_dir."""
    directory = Path(rules_dir)
    found: list[tuple[str, str]] = []
    known = dict(BRANCH_LABELS)
    for branch_id, label in BRANCH_LABELS:
        if (directory / f"{branch_id}.json").is_file():
            found.append((branch_id, label))
    for path in sorted(directory.glob("*.json")):
        if path.name == "questions.json":
            continue
        if path.stem not in known:
            found.append((path.stem, path.stem.replace("_", " ").capitalize()))
    return found


def load_branch_kb(
    branch: str,
    rules_dir: Path | str = RULES_DIR,
) -> tuple[RuleBase, dict[str, str]]:
    """Load only the selected branch JSON file into a RuleBase and question map."""
    branch_file = Path(rules_dir) / f"{branch}.json"
    rules = load_rules_file(branch_file)
    rule_base = RuleBase(rules)

    raw = json.loads(branch_file.read_text(encoding="utf-8"))
    question_map: dict[str, str] = {}
    if isinstance(raw, dict) and isinstance(raw.get("questions"), dict):
        for fact, text in raw["questions"].items():
            if isinstance(fact, str) and isinstance(text, str) and text.strip():
                question_map[fact] = text.strip()
    return rule_base, question_map


@dataclass
class DiagnosisFlowState:
    """Tracks the active branch diagnosis session and answer history for Back/Restart."""

    branch: str
    rule_base: RuleBase
    question_map: dict[str, str]
    session: DiagnosisSession
    history: list[tuple[str, str]] = field(default_factory=list)


def start_branch_flow(
    branch: str,
    rules_dir: Path | str = RULES_DIR,
) -> DiagnosisFlowState:
    """Create a fresh DiagnosisFlowState for the chosen symptom branch."""
    rule_base, question_map = load_branch_kb(branch, rules_dir=rules_dir)
    session = DiagnosisSession(rule_base, branch=branch)
    return DiagnosisFlowState(
        branch=branch,
        rule_base=rule_base,
        question_map=question_map,
        session=session,
    )


def current_step(state: DiagnosisFlowState) -> NeedQuestion | Result:
    """Return the current NeedQuestion or Result for the active flow state."""
    return state.session.step()


def submit_answer(state: DiagnosisFlowState, fact: str, response: str) -> DiagnosisFlowState:
    """Record a user answer on the active session and append it to answer history."""
    state.session.answer(fact, response)
    state.history.append((fact, response))
    return state


def step_back(state: DiagnosisFlowState) -> DiagnosisFlowState | None:
    """Undo the most recent answer by replaying prior answers on a fresh session.

    Returns None when no answers have been given yet (caller returns to start screen).
    """
    if not state.history:
        return None

    prior_history = state.history[:-1]
    fresh_session = DiagnosisSession(state.rule_base, branch=state.branch)
    for fact, response in prior_history:
        outcome = fresh_session.step()
        if isinstance(outcome, Result):
            break
        fresh_session.answer(fact, response)

    return DiagnosisFlowState(
        branch=state.branch,
        rule_base=state.rule_base,
        question_map=state.question_map,
        session=fresh_session,
        history=prior_history,
    )


def format_fault_title(fault: str) -> str:
    """Return an explicit readable label for fault, with a capitalized fallback."""
    if fault in FAULT_LABELS:
        return FAULT_LABELS[fault]
    return fault.replace("_", " ").capitalize()


def is_low_confidence(result: Result) -> bool:
    """Return True when faults exist but the top fault CF is below the warning threshold."""
    return bool(result.faults) and result.faults[0].cf < LOW_CONFIDENCE_THRESHOLD


def format_fault_rows(result: Result) -> list[dict[str, Any]]:
    """Convert Result.faults into display-friendly dicts for the result screen."""
    rows: list[dict[str, Any]] = []
    for diag in result.faults:
        pct = round(diag.cf * 100)
        rows.append(
            {
                "fault": diag.fault,
                "title": format_fault_title(diag.fault),
                "cf": diag.cf,
                "percent": pct,
                "fix": list(diag.fix),
                "rule_ids": list(diag.rule_ids),
                "sources": list(diag.sources),
            }
        )
    return rows


def gathered_facts_summary(
    memory: WorkingMemory,
    question_map: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Return user-provided facts from working memory for empty-result display."""
    items: list[dict[str, Any]] = []
    for entry in memory.all_entries():
        if not any(d.source == "user" for d in entry.derivations):
            continue
        if entry.value is True:
            answer_text = "Yes"
        elif entry.value is False:
            answer_text = "No"
        elif entry.value is None:
            answer_text = "Not sure"
        else:
            answer_text = str(entry.value)
        items.append(
            {
                "fact": entry.fact,
                "question": format_question(entry.fact, question_map),
                "answer": answer_text,
                "cf": entry.cf,
            }
        )
    return items


def format_suggested_checks(
    result: Result,
    question_map: dict[str, str] | None = None,
) -> list[dict[str, str]]:
    """Return suggested facts to check with readable questions for inconclusive results."""
    return [
        {
            "fact": fact,
            "question": format_question(fact, question_map),
        }
        for fact in result.suggested_facts
    ]
