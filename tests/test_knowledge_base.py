"""Integration tests validating the WhyDown knowledge base in rules/*.json."""

import json
from pathlib import Path
from typing import Any

from engine.inference import DiagnosisSession, NeedQuestion, Result
from engine.questions import load_questions
from engine.rules_loader import RuleBase, load_rules

RULES_DIR = Path(__file__).resolve().parent.parent / "rules"

BRANCH_PREFIXES = {
    "no_internet": "NI-",
    "slow_network": "SN-",
    "wifi_issues": "WI-",
    "pc_wont_boot": "PB-",
    "pc_slow_or_freezing": "PS-",
}


def _find_satisfying_leaves(
    rb: RuleBase,
    branch: str,
    fact: str,
    value: Any,
    assignment: dict[str, Any],
    seen: set[tuple[str, Any]],
) -> bool:
    """Recursively find a consistent leaf-fact assignment that proves (fact, value)."""
    if fact not in rb.derived_facts():
        if fact in assignment:
            return assignment[fact] == value
        assignment[fact] = value
        return True

    key = (fact, value)
    if key in seen:
        return False
    next_seen = seen | {key}

    for rule in rb.rules_for(fact, value, branch=branch):
        trial = dict(assignment)
        if all(
            _find_satisfying_leaves(rb, branch, cond.fact, cond.value, trial, next_seen)
            for cond in rule.conditions
        ):
            assignment.clear()
            assignment.update(trial)
            return True
    return False


def test_knowledge_base_loads_with_unique_ids_and_valid_counts() -> None:
    rb = load_rules(RULES_DIR)

    assert set(rb.branches) == set(BRANCH_PREFIXES)
    assert 40 <= len(rb.rules) <= 60

    seen_ids: set[str] = set()
    for branch, prefix in BRANCH_PREFIXES.items():
        branch_rules = [r for r in rb.rules if r.branch == branch]
        assert 8 <= len(branch_rules) <= 12
        for rule in branch_rules:
            assert rule.id not in seen_ids
            seen_ids.add(rule.id)
            assert rule.id.startswith(prefix)
            assert rule.source.strip()
            if rule.conclusion.fact == "fault":
                assert len(rule.fix) >= 1


def test_every_askable_fact_has_question_and_every_rule_has_description() -> None:
    rb = load_rules(RULES_DIR)
    questions = load_questions(RULES_DIR)

    for leaf in rb.leaf_facts():
        assert leaf in questions, f"Missing question text for askable fact {leaf!r}"
        assert questions[leaf].strip().endswith("?")

    cfs: set[float] = set()
    for branch in BRANCH_PREFIXES:
        raw = json.loads((RULES_DIR / f"{branch}.json").read_text(encoding="utf-8"))
        for rule_dict in raw["rules"]:
            assert isinstance(rule_dict.get("description"), str)
            assert rule_dict["description"].strip()
            cf = rule_dict["then"]["cf"]
            assert 0.6 <= cf <= 0.95
            cfs.add(cf)

    assert len(cfs) >= 8


def test_every_branch_has_reachable_goal_faults() -> None:
    rb = load_rules(RULES_DIR)

    for branch in BRANCH_PREFIXES:
        faults = rb.candidate_faults(branch=branch)
        assert faults, f"Branch {branch!r} has no fault conclusions"

        for fault_name in faults:
            leaf_answers: dict[str, Any] = {}
            found = _find_satisfying_leaves(
                rb, branch, "fault", fault_name, leaf_answers, set()
            )
            assert found, f"Could not construct satisfying inputs for {branch}/{fault_name}"

            session = DiagnosisSession(rb, branch=branch)
            while True:
                outcome = session.step()
                if isinstance(outcome, Result):
                    concluded = [diag.fault for diag in outcome.faults]
                    assert fault_name in concluded, (
                        f"Fault {fault_name!r} in branch {branch!r} was not reached"
                    )
                    break
                assert isinstance(outcome, NeedQuestion)
                # Default irrelevant facts to False when not specified in the witness.
                answer = leaf_answers.get(outcome.fact, False)
                session.answer(outcome.fact, answer)
