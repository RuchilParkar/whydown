"""Unit tests for engine.rules_loader."""

import json
from pathlib import Path

import pytest

from engine.rules_loader import (
    RuleLoadError,
    load_rules,
    load_rules_file,
    parse_rule,
)


def _sample_rule(rule_id: str = "R12", fault: str = "dns_failure") -> dict:
    return {
        "id": rule_id,
        "if": [
            {"fact": "ping_ip_works", "value": True},
            {"fact": "ping_domain_works", "value": False},
        ],
        "then": {"fact": "fault", "value": fault, "cf": 0.9},
        "source": "Microsoft network troubleshooting guide",
        "fix": ["Change DNS to 8.8.8.8", "Run ipconfig /flushdns"],
    }


def test_parse_valid_rule() -> None:
    rule = parse_rule(_sample_rule(), default_branch="dns_issues")

    assert rule.id == "R12"
    assert rule.branch == "dns_issues"
    assert len(rule.conditions) == 2
    assert rule.conditions[0].fact == "ping_ip_works"
    assert rule.conditions[0].value is True
    assert rule.conclusion.fact == "fault"
    assert rule.conclusion.value == "dns_failure"
    assert rule.conclusion.cf == pytest.approx(0.9)
    assert rule.fix == ("Change DNS to 8.8.8.8", "Run ipconfig /flushdns")


def test_load_rules_from_directory_supports_list_and_object_formats(tmp_path: Path) -> None:
    (tmp_path / "dns_issues.json").write_text(
        json.dumps([_sample_rule("R12", "dns_failure")]),
        encoding="utf-8",
    )
    (tmp_path / "no_internet.json").write_text(
        json.dumps(
            {
                "branch": "no_internet",
                "rules": [
                    {
                        "id": "R01",
                        "if": [{"fact": "router_lights_on", "value": False}],
                        "then": {"fact": "local_link_down", "value": True, "cf": 1.0},
                        "source": "Router manual",
                    },
                    {
                        "id": "R02",
                        "if": [{"fact": "local_link_down", "value": True}],
                        "then": {"fact": "fault", "value": "router_power_failure", "cf": 0.95},
                        "source": "Router manual",
                        "fix": ["Check router power cable"],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    rb = load_rules(tmp_path)

    assert set(rb.branches) == {"dns_issues", "no_internet"}
    assert rb.candidate_faults() == ["dns_failure", "router_power_failure"]
    assert rb.candidate_faults(branch="no_internet") == ["router_power_failure"]
    assert len(rb.rules_for("fault", "dns_failure")) == 1
    assert rb.rules_for("local_link_down", True)[0].id == "R01"
    assert rb.derived_facts() == {"fault", "local_link_down"}
    assert rb.leaf_facts() == {"ping_ip_works", "ping_domain_works", "router_lights_on"}


def test_load_rules_rejects_duplicate_rule_ids(tmp_path: Path) -> None:
    (tmp_path / "a.json").write_text(json.dumps([_sample_rule("R1")]), encoding="utf-8")
    (tmp_path / "b.json").write_text(json.dumps([_sample_rule("R1")]), encoding="utf-8")

    with pytest.raises(RuleLoadError, match="Duplicate rule id"):
        load_rules(tmp_path)


def test_parse_rule_validation_errors() -> None:
    bad_cf = _sample_rule()
    bad_cf["then"]["cf"] = 1.5
    with pytest.raises(RuleLoadError):
        parse_rule(bad_cf)

    empty_if = _sample_rule()
    empty_if["if"] = []
    with pytest.raises(RuleLoadError):
        parse_rule(empty_if)

    missing_source = _sample_rule()
    del missing_source["source"]
    with pytest.raises(RuleLoadError):
        parse_rule(missing_source)

    bad_fix = _sample_rule()
    bad_fix["fix"] = "not a list"
    with pytest.raises(RuleLoadError):
        parse_rule(bad_fix)


def test_load_rules_invalid_json_and_missing_paths(tmp_path: Path) -> None:
    bad_file = tmp_path / "broken.json"
    bad_file.write_text("{not valid json", encoding="utf-8")

    with pytest.raises(RuleLoadError, match="invalid JSON"):
        load_rules_file(bad_file)

    with pytest.raises(RuleLoadError, match="not found"):
        load_rules(tmp_path / "does_not_exist")
