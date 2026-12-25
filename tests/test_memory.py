"""Unit tests for engine.memory."""

import pytest

from engine.memory import (
    NOT_SURE_CF,
    WorkingMemory,
    combine_cf,
    rule_certainty,
    validate_cf,
)


def test_validate_cf_bounds_and_types() -> None:
    assert validate_cf(0) == 0.0
    assert validate_cf(1) == 1.0
    assert validate_cf(0.75) == 0.75

    with pytest.raises(ValueError):
        validate_cf(-0.1)
    with pytest.raises(ValueError):
        validate_cf(1.1)
    with pytest.raises(TypeError):
        validate_cf(True)
    with pytest.raises(TypeError):
        validate_cf("0.5")  # type: ignore[arg-type]


def test_combine_cf_formula() -> None:
    assert combine_cf(0.9, 0.5) == pytest.approx(0.95)
    assert combine_cf(0.0, 0.6) == pytest.approx(0.6)
    assert combine_cf(0.8, 0.0) == pytest.approx(0.8)
    assert combine_cf(1.0, 0.4) == pytest.approx(1.0)


def test_rule_certainty_uses_min_condition_cf() -> None:
    assert rule_certainty(0.9, [1.0, 0.5, 0.8]) == pytest.approx(0.45)
    assert rule_certainty(0.8, []) == pytest.approx(0.8)


def test_add_and_query_boolean_fact() -> None:
    mem = WorkingMemory()
    mem.add_fact("ping_ip_works", True, 1.0, source="user")

    assert mem.is_known("ping_ip_works") is True
    assert mem.is_asked("ping_ip_works") is True
    assert mem.get_certainty("ping_ip_works", True) == pytest.approx(1.0)
    assert mem.get_certainty("ping_ip_works", False) is None


def test_not_sure_does_not_satisfy_boolean_conditions() -> None:
    mem = WorkingMemory()
    mem.add_fact("ping_domain_works", None, NOT_SURE_CF, source="user")

    assert mem.is_known("ping_domain_works") is True
    assert mem.is_asked("ping_domain_works") is True
    assert mem.get_certainty("ping_domain_works", True) is None
    assert mem.get_certainty("ping_domain_works", False) is None
    assert mem.get_certainty("ping_domain_works", None) == pytest.approx(NOT_SURE_CF)


def test_multiple_rules_combine_cf_and_preserve_derivations() -> None:
    mem = WorkingMemory()
    mem.add_fact(
        "fault",
        "dns_failure",
        0.8,
        source="rule",
        rule_id="R12",
        rule_source="Microsoft guide",
        conditions=[("ping_ip_works", True, 1.0), ("ping_domain_works", False, 1.0)],
        fix=["Change DNS to 8.8.8.8"],
    )
    mem.add_fact(
        "fault",
        "dns_failure",
        0.5,
        source="rule",
        rule_id="R15",
        rule_source="ISP troubleshooting guide",
        conditions=[("nslookup_fails", True, 1.0)],
        fix=["Run ipconfig /flushdns"],
    )

    entry = mem.get_entry("fault", "dns_failure")
    assert entry is not None
    assert entry.cf == pytest.approx(0.9)  # 0.8 + 0.5 * (1 - 0.8)
    assert [d.rule_id for d in entry.derivations] == ["R12", "R15"]


def test_multiple_distinct_faults_ranked_by_certainty() -> None:
    mem = WorkingMemory()
    mem.add_fact("fault", "isp_outage", 0.6, source="rule", rule_id="R02")
    mem.add_fact("fault", "dns_failure", 0.9, source="rule", rule_id="R12")

    faults = mem.get_faults()
    assert [(f.value, f.cf) for f in faults] == [
        ("dns_failure", 0.9),
        ("isp_outage", 0.6),
    ]


def test_bool_and_int_values_do_not_collide() -> None:
    mem = WorkingMemory()
    mem.add_fact("flag", True, 1.0, source="initial")

    assert mem.get_entry("flag", True) is not None
    assert mem.get_entry("flag", 1) is None
    assert mem.is_asked("flag") is False


def test_mark_asked_trace_and_reset() -> None:
    mem = WorkingMemory()
    mem.mark_asked("router_power_on")
    mem.mark_asked("router_power_on")

    assert mem.asked_facts == frozenset({"router_power_on"})
    assert [e.kind for e in mem.trace] == ["question_asked"]

    mem.reset()
    assert mem.all_entries() == []
    assert mem.asked_facts == frozenset()
    assert mem.trace == []
