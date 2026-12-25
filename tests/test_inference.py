"""Unit tests for engine.inference."""

import pytest

from engine.inference import DiagnosisSession, NeedQuestion, Result
from engine.memory import NOT_SURE_CF
from engine.rules_loader import RuleBase, parse_rule


def _make_rule(
    rule_id: str,
    conditions: list[tuple[str, object]],
    then_fact: str,
    then_value: object,
    cf: float = 0.9,
    source: str = "Test guide",
    fix: list[str] | None = None,
    branch: str = "general",
):
    return parse_rule(
        {
            "id": rule_id,
            "if": [{"fact": f, "value": v} for f, v in conditions],
            "then": {"fact": then_fact, "value": then_value, "cf": cf},
            "source": source,
            "fix": fix or [],
            "branch": branch,
        }
    )


def _run_session(session: DiagnosisSession, answers: dict[str, object]) -> tuple[Result, list[str]]:
    """Drive a DiagnosisSession using canned answers and return (result, asked_order)."""
    asked: list[str] = []
    while True:
        outcome = session.step()
        if isinstance(outcome, Result):
            return outcome, asked
        assert isinstance(outcome, NeedQuestion)
        asked.append(outcome.fact)
        session.answer(outcome.fact, answers[outcome.fact])


def test_backward_chaining_with_intermediate_rule_and_goal_stack() -> None:
    rb = RuleBase(
        [
            _make_rule("R1", [("ping_ip_works", True)], "local_ok", True, cf=0.9),
            _make_rule(
                "R2",
                [("local_ok", True), ("ping_domain_works", False)],
                "fault",
                "dns_failure",
                cf=0.8,
                source="Microsoft guide",
                fix=["Change DNS to 8.8.8.8"],
            ),
        ]
    )
    session = DiagnosisSession(rb)

    first = session.step()
    assert isinstance(first, NeedQuestion)
    assert first.fact == "ping_ip_works"
    assert [f.fact for f in first.goal_stack] == ["fault", "local_ok"]
    assert first.rule.id == "R1"
    # Repeating step() before answering returns the same NeedQuestion idempotently.
    assert session.step() == first

    session.answer("ping_ip_works", "yes")
    second = session.step()
    assert isinstance(second, NeedQuestion)
    assert second.fact == "ping_domain_works"
    assert second.rule.id == "R2"

    session.answer("ping_domain_works", "no")
    result = session.step()
    assert isinstance(result, Result)
    assert len(result.faults) == 1
    diag = result.faults[0]
    assert diag.fault == "dns_failure"
    # R1 = 0.9 * 1.0 = 0.9; R2 = 0.8 * min(0.9, 1.0) = 0.72
    assert diag.cf == pytest.approx(0.72)
    assert diag.fix == ("Change DNS to 8.8.8.8",)
    assert diag.rule_ids == ("R2",)
    assert diag.sources == ("Microsoft guide",)


def test_picks_question_resolving_most_candidate_faults_and_prunes() -> None:
    rb = RuleBase(
        [
            _make_rule("R1", [("unique_a", True), ("shared", True)], "fault", "fault_a", cf=0.9),
            _make_rule("R2", [("shared", False), ("unique_b", True)], "fault", "fault_b", cf=0.9),
            _make_rule("R3", [("shared", False), ("unique_c", True)], "fault", "fault_c", cf=0.9),
        ]
    )
    session = DiagnosisSession(rb)

    # 'shared' affects all 3 faults, whereas unique_* each affect 1.
    q1 = session.step()
    assert isinstance(q1, NeedQuestion)
    assert q1.fact == "shared"
    assert set(q1.candidate_faults) == {"fault_a", "fault_b", "fault_c"}

    # Answering True rules out fault_b and fault_c, so unique_b and unique_c are never asked.
    session.answer("shared", True)
    q2 = session.step()
    assert isinstance(q2, NeedQuestion)
    assert q2.fact == "unique_a"

    session.answer("unique_a", True)
    result = session.step()
    assert isinstance(result, Result)
    assert [f.fault for f in result.faults] == ["fault_a"]
    assert session.memory.asked_facts == frozenset({"shared", "unique_a"})


def test_never_asks_same_fact_twice_including_not_sure() -> None:
    rb = RuleBase(
        [
            _make_rule("R1", [("ping_ip_works", True)], "fault", "dns_failure", cf=0.8),
            _make_rule("R2", [("ping_ip_works", False)], "fault", "isp_outage", cf=0.6),
        ]
    )
    session = DiagnosisSession(rb)

    result, asked = _run_session(session, {"ping_ip_works": "not sure"})

    assert asked == ["ping_ip_works"]
    assert len(asked) == len(set(asked))
    # "not sure" must not satisfy either a True or False condition.
    assert result.faults == ()
    assert result.inconclusive is True
    assert result.suggested_facts == ("ping_ip_works",)

    with pytest.raises(ValueError, match="already been asked"):
        session.answer("ping_ip_works", "yes")


def test_inconclusive_suggests_most_informative_fact_to_check() -> None:
    rb = RuleBase(
        [
            _make_rule("R1", [("shared_check", True)], "fault", "fault_a", cf=0.9),
            _make_rule("R2", [("shared_check", False)], "fault", "fault_b", cf=0.9),
            _make_rule("R3", [("single_check", True), ("leaf_y", True)], "fault", "fault_c", cf=0.9),
        ]
    )
    session = DiagnosisSession(rb)
    result, _ = _run_session(
        session,
        {"shared_check": "not sure", "single_check": "not sure", "leaf_y": "yes"},
    )

    assert result.faults == ()
    assert result.inconclusive is True
    # shared_check unlocks 2 candidate faults (fault_a and fault_b) vs 1 for single_check.
    assert result.suggested_facts[0] == "shared_check"
    assert set(result.suggested_facts) == {"shared_check", "single_check"}


def test_inconclusive_with_definite_contradictions_has_no_suggestions() -> None:
    rb = RuleBase(
        [
            _make_rule("R1", [("a", True)], "fault", "fault_a", cf=0.9),
        ]
    )
    session = DiagnosisSession(rb)
    result, _ = _run_session(session, {"a": "no"})

    assert result.faults == ()
    assert result.inconclusive is True
    assert result.suggested_facts == ()


def test_combines_cf_from_multiple_rules_for_same_fault() -> None:
    rb = RuleBase(
        [
            _make_rule(
                "R1",
                [("a", True)],
                "fault",
                "dns_failure",
                cf=0.8,
                source="Guide A",
                fix=["Change DNS", "Flush DNS"],
            ),
            _make_rule(
                "R2",
                [("b", True)],
                "fault",
                "dns_failure",
                cf=0.5,
                source="Guide B",
                fix=["Flush DNS", "Restart router"],
            ),
        ]
    )
    session = DiagnosisSession(rb)
    result, _ = _run_session(session, {"a": True, "b": True})

    assert len(result.faults) == 1
    diag = result.faults[0]
    assert diag.fault == "dns_failure"
    assert diag.cf == pytest.approx(0.9)  # 0.8 + 0.5 * (1 - 0.8)
    assert diag.fix == ("Change DNS", "Flush DNS", "Restart router")
    assert diag.rule_ids == ("R1", "R2")


def test_circular_rules_terminate_without_infinite_loop() -> None:
    rb = RuleBase(
        [
            _make_rule("R_fault", [("a", True), ("leaf_x", True)], "fault", "loop_fault", cf=0.9),
            _make_rule("R_ab", [("b", True)], "a", True, cf=0.9),
            _make_rule("R_ba", [("a", True)], "b", True, cf=0.9),
        ]
    )
    session = DiagnosisSession(rb)
    result, asked = _run_session(session, {"leaf_x": True})

    assert result.faults == ()
    assert asked == []


def test_circular_rule_does_not_block_valid_alternative_rule() -> None:
    rb = RuleBase(
        [
            _make_rule("R_fault", [("a", True)], "fault", "dns_failure", cf=0.9),
            _make_rule("R_cycle_1", [("b", True)], "a", True, cf=0.9),
            _make_rule("R_cycle_2", [("a", True)], "b", True, cf=0.9),
            _make_rule("R_valid", [("leaf_ok", True)], "a", True, cf=0.8),
        ]
    )
    session = DiagnosisSession(rb)
    result, asked = _run_session(session, {"leaf_ok": True})

    assert asked == ["leaf_ok"]
    assert len(result.faults) == 1
    assert result.faults[0].fault == "dns_failure"
    assert result.faults[0].cf == pytest.approx(0.72)


def test_branch_filtering_restricts_candidate_faults() -> None:
    rb = RuleBase(
        [
            _make_rule("R1", [("dns_bad", True)], "fault", "dns_failure", branch="dns_issues"),
            _make_rule("R2", [("cable_bad", True)], "fault", "faulty_cable", branch="no_internet"),
        ]
    )
    session = DiagnosisSession(rb, branch="dns_issues")
    result, asked = _run_session(session, {"dns_bad": True})

    assert asked == ["dns_bad"]
    assert [f.fault for f in result.faults] == ["dns_failure"]
