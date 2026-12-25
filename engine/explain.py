"""Explanation generator providing 'Why?', 'How?', and full reasoning trace outputs."""

from __future__ import annotations

from typing import Any

from engine.inference import NeedQuestion
from engine.memory import FactEntry, WorkingMemory


def _format_value(value: Any) -> str:
    if value is True:
        return "yes"
    if value is False:
        return "no"
    if value is None:
        return "not sure"
    return str(value)


def explain_why(need_question: NeedQuestion) -> str:
    """Explain why a question is being asked using the active goal stack and rule."""
    rule = need_question.rule
    needed_cond = next(
        (c for c in rule.conditions if c.fact == need_question.fact),
        None,
    )
    target_text = (
        f"{need_question.fact} = {_format_value(needed_cond.value)}"
        if needed_cond is not None
        else need_question.fact
    )

    lines = [
        f"Why ask about '{need_question.fact}'?",
        f"- Needed to check: {target_text} (Rule {rule.id}: -> {rule.conclusion.fact} = {_format_value(rule.conclusion.value)}, CF {rule.conclusion.cf:.2f})",
        f"- Rule source: {rule.source}",
    ]

    if need_question.goal_stack:
        chain = " -> ".join(
            f"{frame.fact}={_format_value(frame.value)} (via {frame.rule_id})"
            if frame.rule_id
            else f"{frame.fact}={_format_value(frame.value)}"
            for frame in need_question.goal_stack
        )
        lines.append(f"- Goal chain: {chain}")

    if need_question.candidate_faults:
        lines.append(
            f"- Helps evaluate fault(s): {', '.join(need_question.candidate_faults)}"
        )

    return "\n".join(lines)


def _append_fact_tree(
    lines: list[str],
    memory: WorkingMemory,
    fact: str,
    value: Any,
    cf: float,
    indent: int,
    visited: set[tuple[str, type, Any]],
) -> None:
    prefix = "  " * indent
    key = (fact, type(value), value)
    if key in visited:
        lines.append(f"{prefix}- {fact} = {_format_value(value)} (CF {cf:.2f}) [already shown]")
        return

    entry: FactEntry | None = memory.get_entry(fact, value)
    if entry is None and isinstance(value, bool):
        uncertain = memory.get_entry(fact, None)
        if uncertain is not None:
            lines.append(
                f"{prefix}- {fact}: user answered not sure (needed {_format_value(value)}, CF {uncertain.cf:.2f})"
            )
            return

    if entry is None:
        lines.append(f"{prefix}- {fact} = {_format_value(value)} (CF {cf:.2f})")
        return

    next_visited = visited | {key}
    for deriv in entry.derivations:
        if deriv.source == "rule" and deriv.rule_id:
            src_note = f" [{deriv.rule_source}]" if deriv.rule_source else ""
            lines.append(
                f"{prefix}- Rule {deriv.rule_id} concluded {fact} = {_format_value(value)} (CF {deriv.cf:.2f}){src_note}"
            )
            for cond_fact, cond_val, cond_cf in deriv.conditions:
                _append_fact_tree(
                    lines,
                    memory,
                    cond_fact,
                    cond_val,
                    cond_cf,
                    indent + 1,
                    next_visited,
                )
        else:
            lines.append(
                f"{prefix}- {fact} = {_format_value(value)} ({deriv.source}, CF {deriv.cf:.2f})"
            )


def explain_how(fault: str, memory: WorkingMemory) -> str:
    """Explain how a fault conclusion was reached from rules and supporting facts."""
    entry = memory.get_entry("fault", fault)
    if entry is None:
        return f"No explanation available: fault '{fault}' was not concluded."

    lines = [f"How '{fault}' was diagnosed (combined CF: {entry.cf:.2f}):"]
    visited: set[tuple[str, type, Any]] = {("fault", type(fault), fault)}

    fixes: list[str] = []
    for deriv in entry.derivations:
        src_note = f" [{deriv.rule_source}]" if deriv.rule_source else ""
        rule_label = f"Rule {deriv.rule_id}" if deriv.rule_id else deriv.source
        lines.append(f"- {rule_label} contributed CF {deriv.cf:.2f}{src_note}")
        for cond_fact, cond_val, cond_cf in deriv.conditions:
            _append_fact_tree(lines, memory, cond_fact, cond_val, cond_cf, 1, visited)
        for step in deriv.fix:
            if step not in fixes:
                fixes.append(step)

    if fixes:
        lines.append("Recommended fixes:")
        for step in fixes:
            lines.append(f"- {step}")

    return "\n".join(lines)


def format_full_trace(memory: WorkingMemory) -> str:
    """Format the full chronological reasoning trace and final ranked faults."""
    events = memory.trace
    if not events:
        return "No reasoning steps recorded."

    lines = ["Reasoning trace:"]
    for idx, event in enumerate(events, start=1):
        if event.kind == "question_asked":
            lines.append(f"{idx}. Asked about '{event.fact}'")
        elif event.kind == "rule_fired":
            cf_text = f"{event.cf:.2f}" if event.cf is not None else "n/a"
            detail = f" ({event.detail})" if event.detail else ""
            lines.append(
                f"{idx}. Rule {event.rule_id} fired -> {event.fact} = {_format_value(event.value)} (CF {cf_text}){detail}"
            )
        else:
            cf_text = f"{event.cf:.2f}" if event.cf is not None else "n/a"
            lines.append(
                f"{idx}. Fact set: {event.fact} = {_format_value(event.value)} (CF {cf_text})"
            )

    faults = memory.get_faults()
    if faults:
        lines.append("Final ranked faults:")
        for rank, entry in enumerate(faults, start=1):
            lines.append(f"{rank}. {entry.value} (CF {entry.cf:.2f})")
    else:
        lines.append("Final ranked faults: none concluded.")

    return "\n".join(lines)
