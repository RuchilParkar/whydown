"""Tests for evaluation/scenarios.json schema and evaluation runners."""

import json
from pathlib import Path

from engine.rules_loader import load_rules
from evaluation.run_eval import evaluate_all, load_scenarios

SCENARIOS_PATH = Path(__file__).resolve().parent.parent / "evaluation" / "scenarios.json"
VALID_ANSWERS = {"yes", "no", "not_sure"}


def test_scenarios_schema_and_validity() -> None:
    rb = load_rules("rules")
    scenarios = load_scenarios(SCENARIOS_PATH)

    assert len(scenarios) == 40
    seen_ids: set[str] = set()
    counts_per_branch: dict[str, int] = {}

    leaf_facts_by_branch = {
        branch: {
            cond.fact
            for rule in rb.rules
            if rule.branch == branch
            for cond in rule.conditions
            if cond.fact not in rb.derived_facts()
        }
        for branch in rb.branches
    }

    for sc in scenarios:
        sc_id = sc["id"]
        assert sc_id not in seen_ids
        seen_ids.add(sc_id)

        branch = sc["branch"]
        assert branch in rb.branches
        counts_per_branch[branch] = counts_per_branch.get(branch, 0) + 1

        assert isinstance(sc["description"], str) and sc["description"].strip()

        valid_faults = set(rb.candidate_faults(branch=branch))
        assert sc["expected_fault"] in valid_faults
        for alt in sc.get("acceptable_faults", []):
            assert alt in valid_faults

        answers = sc["answers"]
        assert isinstance(answers, dict) and answers
        for fact, val in answers.items():
            assert fact in leaf_facts_by_branch[branch], (
                f"{sc_id}: {fact!r} is not a valid leaf fact for branch {branch!r}"
            )
            assert val in VALID_ANSWERS

    assert set(counts_per_branch) == set(rb.branches)
    assert all(count == 8 for count in counts_per_branch.values())


def test_run_eval_smoke_on_two_scenarios() -> None:
    scenarios = load_scenarios(SCENARIOS_PATH)[:2]
    report = evaluate_all(scenarios)

    assert report["overall"]["count"] == 2
    assert len(report["per_scenario"]) == 2
    for row in report["per_scenario"]:
        assert row["top_fault"] == row["expected_fault"]
        assert row["top1_hit"] is True
        assert row["questions_asked"] >= 1
        assert "Reasoning trace:" in row["trace"]
