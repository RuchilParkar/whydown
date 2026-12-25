"""Unit tests for engine.validator."""

import json
from pathlib import Path

from engine.rules_loader import RuleBase, parse_rule
from engine.validator import format_report, main, validate_kb


def _rule(
    rule_id: str,
    conditions: list[tuple[str, object]],
    then_fact: str,
    then_value: object,
    *,
    cf: float = 0.9,
    branch: str = "net",
    fix: list[str] | None = None,
):
    return parse_rule(
        {
            "id": rule_id,
            "if": [{"fact": f, "value": v} for f, v in conditions],
            "then": {"fact": then_fact, "value": then_value, "cf": cf},
            "source": "Test guide",
            "fix": fix if fix is not None else (["Fix it"] if then_fact == "fault" else []),
            "branch": branch,
        }
    )


def test_clean_kb_has_no_errors_or_warnings() -> None:
    kb = RuleBase(
        [
            _rule("R1", [("a", True)], "mid", True, cf=0.9),
            _rule("R2", [("mid", True), ("b", False)], "fault", "dns_failure", cf=0.85),
        ]
    )
    questions = {"a": "Is a true?", "b": "Is b true?"}

    issues = validate_kb(kb, questions=questions)

    assert [i for i in issues if i.severity in {"error", "warning"}] == []
    summary = [i for i in issues if i.kind == "coverage_summary"]
    assert len(summary) == 1
    assert "net: 2 rules, 1 faults (dns_failure)" in summary[0].message


def test_conflicting_rules_identical_and_subset_boolean() -> None:
    kb = RuleBase(
        [
            _rule("R1", [("a", True)], "fault", "dns_failure"),
            _rule("R2", [("a", True)], "fault", "isp_outage"),
            _rule("R3", [("b", True)], "mid", True),
            _rule("R4", [("b", True), ("c", True)], "mid", False),
            _rule("R5", [("mid", True)], "fault", "f1"),
            _rule("R6", [("mid", False)], "fault", "f2"),
        ]
    )

    issues = validate_kb(kb, questions={"a": "A?", "b": "B?", "c": "C?"})
    conflicts = [i for i in issues if i.kind == "conflicting_rules"]

    assert any(i.severity == "error" and set(i.rule_ids) == {"R1", "R2"} for i in conflicts)
    assert any(i.severity == "warning" and set(i.rule_ids) == {"R3", "R4"} for i in conflicts)


def test_redundant_and_subsumed_rules() -> None:
    kb = RuleBase(
        [
            _rule("R1", [("a", True)], "fault", "dns_failure", cf=0.9),
            _rule("R2", [("a", True)], "fault", "dns_failure", cf=0.8),
            _rule("R3", [("a", True), ("b", True)], "fault", "dns_failure", cf=0.85),
        ]
    )

    issues = validate_kb(kb, questions={"a": "A?", "b": "B?"})

    assert any(
        i.severity == "warning"
        and i.kind == "redundant_rule"
        and set(i.rule_ids) == {"R1", "R2"}
        for i in issues
    )
    assert any(
        i.severity == "warning"
        and i.kind == "subsumed_rule"
        and i.rule_ids == ["R3", "R1"]
        for i in issues
    )


def test_unreachable_rules_dead_conclusion_and_missing_fact() -> None:
    kb = RuleBase(
        [
            _rule("R1", [("a", True)], "unused_mid", True),
            _rule("R2", [("unknown_fact", True)], "fault", "some_fault"),
        ]
    )

    issues = validate_kb(kb, questions={"a": "A?"})
    errors = [i for i in issues if i.severity == "error" and i.kind == "unreachable_rule"]

    assert any(i.rule_ids == ["R1"] and "never used" in i.message for i in errors)
    assert any(i.rule_ids == ["R2"] and "unknown_fact" in i.message for i in errors)


def test_dead_askable_facts_reported_as_info() -> None:
    kb = RuleBase([_rule("R1", [("a", True)], "fault", "f1")])
    questions = {"a": "A?", "unused_q": "Unused?"}

    issues = validate_kb(kb, questions=questions)
    dead = [i for i in issues if i.kind == "dead_askable_fact"]

    assert len(dead) == 1
    assert dead[0].severity == "info"
    assert "unused_q" in dead[0].message


def test_circular_dependencies_detected() -> None:
    kb = RuleBase(
        [
            _rule("R1", [("b", True)], "a", True),
            _rule("R2", [("a", True)], "b", True),
            _rule("R3", [("a", True)], "fault", "loop_fault"),
        ]
    )

    issues = validate_kb(kb, questions={})
    cycles = [i for i in issues if i.kind == "circular_dependency"]

    assert len(cycles) == 1
    assert cycles[0].severity == "error"
    assert set(cycles[0].rule_ids) == {"R1", "R2"}


def test_cross_branch_overlap_and_shared_facts_summary() -> None:
    kb = RuleBase(
        [
            _rule(
                "A1",
                [("s1", True), ("s2", True), ("s3", True)],
                "fault",
                "fault_a",
                branch="branch_a",
            ),
            _rule(
                "B1",
                [("s1", True), ("s2", True), ("s3", True), ("s4", True)],
                "fault",
                "fault_b",
                branch="branch_b",
            ),
        ]
    )

    issues = validate_kb(kb, questions={"s1": "1?", "s2": "2?", "s3": "3?", "s4": "4?"})

    overlaps = [i for i in issues if i.kind == "cross_branch_overlap"]
    assert len(overlaps) == 1
    assert overlaps[0].severity == "info"
    assert "75%" in overlaps[0].message

    summary = [i for i in issues if i.kind == "coverage_summary"][0]
    assert "s1 (branch_a/branch_b)" in summary.message


def test_format_report_and_cli_exit_codes(tmp_path: Path, capsys) -> None:
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    (clean_dir / "net.json").write_text(
        json.dumps(
            {
                "branch": "net",
                "questions": {"a": "Is a true?"},
                "rules": [
                    {
                        "id": "N-01",
                        "if": [{"fact": "a", "value": True}],
                        "then": {"fact": "fault", "value": "f1", "cf": 0.9},
                        "source": "Guide",
                        "fix": ["Fix it"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    assert main([str(clean_dir)]) == 0
    clean_out = capsys.readouterr().out
    assert "0 error(s)" in clean_out

    broken_dir = tmp_path / "broken"
    broken_dir.mkdir()
    (broken_dir / "net.json").write_text(
        json.dumps(
            {
                "branch": "net",
                "questions": {},
                "rules": [
                    {
                        "id": "N-01",
                        "if": [{"fact": "missing_leaf", "value": True}],
                        "then": {"fact": "fault", "value": "f1", "cf": 0.9},
                        "source": "Guide",
                        "fix": ["Fix it"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    assert main([str(broken_dir)]) == 1
    broken_out = capsys.readouterr().out
    assert "1 error(s)" in broken_out
    assert "[ERRORS] (1)" in format_report(
        validate_kb(RuleBase([_rule("N-01", [("missing", True)], "fault", "f1")]), questions={})
    )
