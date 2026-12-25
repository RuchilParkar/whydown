"""Unit tests for non-Streamlit session and formatting helpers in ui.helpers."""

from engine.inference import FaultDiagnosis, NeedQuestion, Result
from engine.memory import WorkingMemory
from engine.rules_loader import load_rules
from ui.helpers import (
    FAULT_LABELS,
    available_branches,
    current_step,
    format_fault_rows,
    format_fault_title,
    format_suggested_checks,
    gathered_facts_summary,
    is_low_confidence,
    load_branch_kb,
    start_branch_flow,
    step_back,
    submit_answer,
)


def test_every_kb_fault_has_explicit_label_and_fallback() -> None:
    rb = load_rules("rules")
    kb_faults = set(rb.candidate_faults())
    assert kb_faults
    for fault_id in kb_faults:
        assert fault_id in FAULT_LABELS, f"Missing FAULT_LABELS entry for {fault_id!r}"
    assert format_fault_title("dns_failure") == "DNS failure"
    assert format_fault_title("ram_fault") == "RAM fault"
    assert format_fault_title("psu_failure") == "PSU failure"
    assert format_fault_title("isp_outage") == "ISP outage"
    assert format_fault_title("unmapped_custom_fault") == "Unmapped custom fault"


def test_available_branches_and_single_branch_loading() -> None:
    branches = available_branches()
    assert branches == [
        ("no_internet", "No internet"),
        ("slow_network", "Slow network"),
        ("wifi_issues", "Wi-Fi problems"),
        ("pc_wont_boot", "PC won't boot"),
        ("pc_slow_or_freezing", "PC slow or freezing"),
    ]

    rb, questions = load_branch_kb("no_internet")
    assert rb.branches == ("no_internet",)
    assert "router_lights_on" in questions
    assert "fans_loud_and_pc_hot" not in questions


def test_flow_step_back_and_restart_isolation() -> None:
    state = start_branch_flow("no_internet")
    assert step_back(state) is None

    q1 = current_step(state)
    assert isinstance(q1, NeedQuestion)
    submit_answer(state, q1.fact, "yes")

    q2 = current_step(state)
    assert isinstance(q2, NeedQuestion)
    assert q2.fact != q1.fact
    assert len(state.history) == 1

    # Going back restores the exact first question with fresh working memory.
    rewound = step_back(state)
    assert rewound is not None
    assert rewound.history == []
    assert rewound.session.memory.all_entries() == []
    assert current_step(rewound) == q1

    # Restarting produces a completely fresh session.
    restarted = start_branch_flow("no_internet")
    assert restarted.history == []
    assert restarted.session.memory.all_entries() == []


def test_result_formatting_and_low_confidence_warning() -> None:
    state = start_branch_flow("no_internet")

    while True:
        outcome = current_step(state)
        if isinstance(outcome, Result):
            break
        submit_answer(state, outcome.fact, "no")

    assert isinstance(outcome, Result)
    assert outcome.faults
    assert outcome.faults[0].fault == "router_down"
    assert outcome.inconclusive is False
    assert is_low_confidence(outcome) is False

    rows = format_fault_rows(outcome)
    assert rows[0]["fault"] == "router_down"
    assert rows[0]["title"] == "Router down"
    assert rows[0]["percent"] == round(outcome.faults[0].cf * 100)
    assert rows[0]["fix"]

    low_cf_result = Result(
        faults=(
            FaultDiagnosis(
                fault="router_down",
                cf=0.40,
                fix=("Check power cable",),
                rule_ids=("NI-06",),
                sources=("Guide",),
                derivations=(),
            ),
        ),
        memory=WorkingMemory(),
    )
    assert is_low_confidence(low_cf_result) is True


def test_inconclusive_result_and_suggested_checks() -> None:
    state = start_branch_flow("no_internet")

    while True:
        outcome = current_step(state)
        if isinstance(outcome, Result):
            break
        if outcome.fact == "router_lights_on":
            submit_answer(state, outcome.fact, "not sure")
        else:
            submit_answer(state, outcome.fact, "no")

    assert isinstance(outcome, Result)
    assert outcome.faults == ()
    assert outcome.inconclusive is True
    suggestions = format_suggested_checks(outcome, state.question_map)
    assert suggestions
    assert suggestions[0]["fact"] == "router_lights_on"
    assert "?" in suggestions[0]["question"]


def test_empty_result_and_gathered_facts_summary() -> None:
    state = start_branch_flow("wifi_issues")

    while True:
        outcome = current_step(state)
        if isinstance(outcome, Result):
            break
        # Answering "no" to every question avoids concluding any fault in wifi_issues.
        submit_answer(state, outcome.fact, "no")

    assert isinstance(outcome, Result)
    assert outcome.faults == ()
    assert outcome.inconclusive is True
    assert outcome.suggested_facts == ()
    assert is_low_confidence(outcome) is False
    assert format_fault_rows(outcome) == []

    gathered = gathered_facts_summary(outcome.memory, state.question_map)
    assert len(gathered) == len(state.history)
    assert all(item["answer"] == "No" for item in gathered)
