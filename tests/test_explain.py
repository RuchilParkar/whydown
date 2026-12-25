"""Unit tests for engine.explain."""

from engine.explain import explain_how, explain_why, format_full_trace
from engine.inference import DiagnosisSession, NeedQuestion, Result
from engine.memory import WorkingMemory
from engine.rules_loader import RuleBase, parse_rule


def _build_sample_rule_base() -> RuleBase:
    return RuleBase(
        [
            parse_rule(
                {
                    "id": "R1",
                    "if": [{"fact": "ping_ip_works", "value": True}],
                    "then": {"fact": "local_ok", "value": True, "cf": 0.9},
                    "source": "Local connectivity check",
                }
            ),
            parse_rule(
                {
                    "id": "R12",
                    "if": [
                        {"fact": "local_ok", "value": True},
                        {"fact": "ping_domain_works", "value": False},
                    ],
                    "then": {"fact": "fault", "value": "dns_failure", "cf": 0.8},
                    "source": "Microsoft network troubleshooting guide",
                    "fix": ["Change DNS to 8.8.8.8", "Run ipconfig /flushdns"],
                }
            ),
        ]
    )


def test_explain_why_includes_rule_goal_chain_and_faults() -> None:
    rb = _build_sample_rule_base()
    session = DiagnosisSession(rb)

    q1 = session.step()
    assert isinstance(q1, NeedQuestion)

    why_text = explain_why(q1)
    assert "ping_ip_works" in why_text
    assert "Rule R1" in why_text
    assert "fault=dns_failure (via R12)" in why_text
    assert "local_ok=yes (via R1)" in why_text
    assert "dns_failure" in why_text


def test_explain_how_traces_nested_rules_and_fixes() -> None:
    rb = _build_sample_rule_base()
    session = DiagnosisSession(rb)

    q1 = session.step()
    assert isinstance(q1, NeedQuestion)
    session.answer(q1.fact, "yes")

    q2 = session.step()
    assert isinstance(q2, NeedQuestion)
    session.answer(q2.fact, "no")

    result = session.step()
    assert isinstance(result, Result)

    how_text = explain_how("dns_failure", result.memory)
    assert "How 'dns_failure' was diagnosed (combined CF: 0.72):" in how_text
    assert "Rule R12 contributed CF 0.72" in how_text
    assert "Rule R1 concluded local_ok = yes" in how_text
    assert "ping_ip_works = yes (user, CF 1.00)" in how_text
    assert "ping_domain_works = no (user, CF 1.00)" in how_text
    assert "Change DNS to 8.8.8.8" in how_text

    assert "was not concluded" in explain_how("isp_outage", result.memory)


def test_format_full_trace_shows_chronological_steps_and_ranking() -> None:
    empty_mem = WorkingMemory()
    assert format_full_trace(empty_mem) == "No reasoning steps recorded."

    rb = _build_sample_rule_base()
    session = DiagnosisSession(rb)

    q1 = session.step()
    assert isinstance(q1, NeedQuestion)
    session.answer(q1.fact, "yes")
    q2 = session.step()
    assert isinstance(q2, NeedQuestion)
    session.answer(q2.fact, "no")
    result = session.step()
    assert isinstance(result, Result)

    trace_text = format_full_trace(result.memory)
    assert "Reasoning trace:" in trace_text
    assert "Fact set: ping_ip_works = yes" in trace_text
    assert "Rule R1 fired -> local_ok = yes" in trace_text
    assert "Rule R12 fired -> fault = dns_failure" in trace_text
    assert "1. dns_failure (CF 0.72)" in trace_text
