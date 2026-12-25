"""Unit tests for engine.questions."""

import json
from pathlib import Path

import pytest

from engine.inference import GoalFrame, NeedQuestion
from engine.memory import NOT_SURE_CF
from engine.questions import (
    ask_question_cli,
    format_question,
    load_questions,
    parse_answer,
    select_best_fact,
)
from engine.rules_loader import load_rules, parse_rule


def test_parse_answer_variants() -> None:
    assert parse_answer("yes") == (True, 1.0)
    assert parse_answer(" Y ") == (True, 1.0)
    assert parse_answer("no") == (False, 1.0)
    assert parse_answer("Not Sure") == (None, NOT_SURE_CF)
    assert parse_answer(True) == (True, 1.0)
    assert parse_answer(False) == (False, 1.0)
    assert parse_answer(None) == (None, NOT_SURE_CF)

    with pytest.raises(ValueError, match="Unsupported answer"):
        parse_answer("maybe later")


def test_select_best_fact_prefers_most_faults_then_rules() -> None:
    assert select_best_fact({}, {}) is None

    faults_by_fact = {
        "fact_a": ["f1"],
        "fact_b": ["f1", "f2"],
        "fact_c": ["f2", "f3"],
    }
    rules_by_fact = {
        "fact_a": {"R1"},
        "fact_b": {"R2", "R3"},
        "fact_c": {"R4", "R5", "R6"},
    }
    # fact_b and fact_c both cover 2 faults, so fact_c wins on 3 viable rules.
    assert select_best_fact(faults_by_fact, rules_by_fact) == "fact_c"


def test_load_questions_and_rules_coexist(tmp_path: Path) -> None:
    (tmp_path / "questions.json").write_text(
        json.dumps({"ping_ip_works": "Can you ping 8.8.8.8?"}),
        encoding="utf-8",
    )
    (tmp_path / "dns_issues.json").write_text(
        json.dumps(
            {
                "branch": "dns_issues",
                "questions": {"ping_domain_works": "Can you ping google.com?"},
                "rules": [
                    {
                        "id": "R12",
                        "if": [
                            {"fact": "ping_ip_works", "value": True},
                            {"fact": "ping_domain_works", "value": False},
                        ],
                        "then": {"fact": "fault", "value": "dns_failure", "cf": 0.9},
                        "source": "Microsoft guide",
                        "fix": ["Change DNS to 8.8.8.8"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    prompts = load_questions(tmp_path)
    rb = load_rules(tmp_path)

    assert prompts == {
        "ping_ip_works": "Can you ping 8.8.8.8?",
        "ping_domain_works": "Can you ping google.com?",
    }
    assert len(rb.rules) == 1
    assert format_question("ping_ip_works", prompts) == "Can you ping 8.8.8.8?"
    assert format_question("router_lights_on", prompts) == "Is 'router lights on' true?"


def test_ask_question_cli_supports_why_and_invalid_retry() -> None:
    rule = parse_rule(
        {
            "id": "R12",
            "if": [{"fact": "ping_ip_works", "value": True}],
            "then": {"fact": "fault", "value": "dns_failure", "cf": 0.9},
            "source": "Microsoft guide",
        }
    )
    nq = NeedQuestion(
        fact="ping_ip_works",
        rule=rule,
        goal_stack=(GoalFrame(fact="fault", value="dns_failure", rule_id="R12"),),
        candidate_faults=("dns_failure",),
    )

    inputs = iter(["why", "invalid", "not sure"])
    outputs: list[str] = []

    answer = ask_question_cli(
        nq,
        question_map={"ping_ip_works": "Can you ping 8.8.8.8?"},
        explain_why_fn=lambda q: f"Testing {q.rule.id} for {q.candidate_faults[0]}",
        input_fn=lambda _: next(inputs),
        output_fn=outputs.append,
    )

    assert answer == "not sure"
    assert any("Testing R12 for dns_failure" in line for line in outputs)
    assert any("Please answer" in line for line in outputs)
