"""Rule base validator for detecting conflicting, redundant, circular, or unreachable rules."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from engine.questions import load_questions
from engine.rules_loader import Rule, RuleBase, RuleLoadError, load_rules


@dataclass(frozen=True)
class Issue:
    """A single validation finding returned by validate_kb."""

    severity: str  # "error" | "warning" | "info"
    kind: str
    rule_ids: list[str]
    message: str


def _cond_set(rule: Rule) -> frozenset[tuple[str, type, Any]]:
    return frozenset((c.fact, type(c.value), c.value) for c in rule.conditions)


def _value_key(value: Any) -> tuple[type, Any]:
    return (type(value), value)


def _goal_key(fact: str, value: Any) -> tuple[str, type, Any]:
    return (fact, type(value), value)


def _check_conflicts_and_redundancy(kb: RuleBase) -> list[Issue]:
    issues: list[Issue] = []
    rules = kb.rules

    for i in range(len(rules)):
        r1 = rules[i]
        c1 = _cond_set(r1)
        g1 = _goal_key(r1.conclusion.fact, r1.conclusion.value)

        for j in range(i + 1, len(rules)):
            r2 = rules[j]
            c2 = _cond_set(r2)
            g2 = _goal_key(r2.conclusion.fact, r2.conclusion.value)

            # Same conclusion: duplicate or subsumed rule.
            if g1 == g2:
                if c1 == c2:
                    issues.append(
                        Issue(
                            severity="warning",
                            kind="redundant_rule",
                            rule_ids=[r1.id, r2.id],
                            message=(
                                f"Rules {r1.id} and {r2.id} have identical conditions "
                                f"and the same conclusion ({r1.conclusion.fact}={r1.conclusion.value!r})."
                            ),
                        )
                    )
                elif c2 < c1 and r1.conclusion.cf <= r2.conclusion.cf:
                    issues.append(
                        Issue(
                            severity="warning",
                            kind="subsumed_rule",
                            rule_ids=[r1.id, r2.id],
                            message=(
                                f"Rule {r1.id} (CF {r1.conclusion.cf:.2f}) is subsumed by "
                                f"{r2.id} (CF {r2.conclusion.cf:.2f}) with a strict superset of conditions."
                            ),
                        )
                    )
                elif c1 < c2 and r2.conclusion.cf <= r1.conclusion.cf:
                    issues.append(
                        Issue(
                            severity="warning",
                            kind="subsumed_rule",
                            rule_ids=[r2.id, r1.id],
                            message=(
                                f"Rule {r2.id} (CF {r2.conclusion.cf:.2f}) is subsumed by "
                                f"{r1.id} (CF {r1.conclusion.cf:.2f}) with a strict superset of conditions."
                            ),
                        )
                    )
                continue

            # Same conclusion fact, different values: conflict check.
            if r1.conclusion.fact == r2.conclusion.fact:
                if c1 == c2:
                    issues.append(
                        Issue(
                            severity="error",
                            kind="conflicting_rules",
                            rule_ids=[r1.id, r2.id],
                            message=(
                                f"Rules {r1.id} and {r2.id} have identical conditions but "
                                f"conclude different values for '{r1.conclusion.fact}': "
                                f"{r1.conclusion.value!r} vs {r2.conclusion.value!r}."
                            ),
                        )
                    )
                elif (
                    isinstance(r1.conclusion.value, bool)
                    and isinstance(r2.conclusion.value, bool)
                    and r1.conclusion.value == (not r2.conclusion.value)
                    and (c1 < c2 or c2 < c1)
                ):
                    issues.append(
                        Issue(
                            severity="warning",
                            kind="conflicting_rules",
                            rule_ids=[r1.id, r2.id],
                            message=(
                                f"Rules {r1.id} and {r2.id} conclude opposite boolean values "
                                f"for '{r1.conclusion.fact}' with subset conditions."
                            ),
                        )
                    )

    return issues


def _check_unreachable_and_missing(
    kb: RuleBase,
    questions: dict[str, str] | None,
) -> list[Issue]:
    issues: list[Issue] = []
    derived_facts = kb.derived_facts()

    # Map (branch, fact, type, val) -> rules concluding it, plus global map.
    concluded_global: set[tuple[str, type, Any]] = {
        _goal_key(r.conclusion.fact, r.conclusion.value) for r in kb.rules
    }
    concluded_by_branch: dict[str, set[tuple[str, type, Any]]] = {}
    for r in kb.rules:
        concluded_by_branch.setdefault(r.branch, set()).add(
            _goal_key(r.conclusion.fact, r.conclusion.value)
        )

    # Check 3a: every condition must be askable or concluded by a rule.
    for rule in kb.rules:
        branch_concluded = concluded_by_branch.get(rule.branch, set())
        for cond in rule.conditions:
            c_goal = _goal_key(cond.fact, cond.value)
            if questions is not None:
                is_askable = cond.fact in questions
                is_concluded_in_branch = c_goal in branch_concluded
                if not is_askable and not is_concluded_in_branch:
                    if c_goal in concluded_global:
                        issues.append(
                            Issue(
                                severity="error",
                                kind="unreachable_rule",
                                rule_ids=[rule.id],
                                message=(
                                    f"Rule {rule.id} (branch '{rule.branch}') depends on "
                                    f"'{cond.fact}={cond.value!r}', which is only derived in another branch."
                                ),
                            )
                        )
                    else:
                        issues.append(
                            Issue(
                                severity="error",
                                kind="unreachable_rule",
                                rule_ids=[rule.id],
                                message=(
                                    f"Rule {rule.id} depends on '{cond.fact}={cond.value!r}', "
                                    "which is neither askable nor concluded by any rule."
                                ),
                            )
                        )
            else:
                # Without a question bank, leaf facts count as askable; catch derived
                # facts whose required value is never concluded anywhere.
                if cond.fact in derived_facts and c_goal not in concluded_global:
                    issues.append(
                        Issue(
                            severity="error",
                            kind="unreachable_rule",
                            rule_ids=[rule.id],
                            message=(
                                f"Rule {rule.id} depends on derived fact "
                                f"'{cond.fact}={cond.value!r}', which no rule concludes."
                            ),
                        )
                    )

    # Check 3b: reverse reachability from goal faults ('fault' conclusions).
    # A non-fault rule whose conclusion never feeds any path to a fault is unreachable.
    rules_by_goal: dict[tuple[str, type, Any], list[Rule]] = {}
    for rule in kb.rules:
        rules_by_goal.setdefault(
            _goal_key(rule.conclusion.fact, rule.conclusion.value), []
        ).append(rule)

    reachable_rule_ids: set[str] = set()
    stack: list[Rule] = [r for r in kb.rules if r.conclusion.fact == "fault"]
    while stack:
        current = stack.pop()
        if current.id in reachable_rule_ids:
            continue
        reachable_rule_ids.add(current.id)
        for cond in current.conditions:
            for provider in rules_by_goal.get(_goal_key(cond.fact, cond.value), []):
                if provider.id not in reachable_rule_ids:
                    stack.append(provider)

    for rule in kb.rules:
        if rule.id not in reachable_rule_ids:
            issues.append(
                Issue(
                    severity="error",
                    kind="unreachable_rule",
                    rule_ids=[rule.id],
                    message=(
                        f"Rule {rule.id} concludes '{rule.conclusion.fact}={rule.conclusion.value!r}', "
                        "which is never used by any rule leading to a fault goal."
                    ),
                )
            )

    return issues


def _check_dead_askable_facts(
    kb: RuleBase,
    questions: dict[str, str] | None,
) -> list[Issue]:
    if questions is None:
        return []

    used_facts = kb.all_condition_facts()
    issues: list[Issue] = []
    for fact in sorted(questions):
        if fact not in used_facts:
            issues.append(
                Issue(
                    severity="info",
                    kind="dead_askable_fact",
                    rule_ids=[],
                    message=f"Askable fact '{fact}' has a question prompt but is not used by any rule.",
                )
            )
    return issues


def _check_circular_dependencies(kb: RuleBase) -> list[Issue]:
    """Detect cycles across rules via DFS over rule -> provider-rule dependencies."""
    rules_by_goal: dict[tuple[str, type, Any], list[Rule]] = {}
    for rule in kb.rules:
        rules_by_goal.setdefault(
            _goal_key(rule.conclusion.fact, rule.conclusion.value), []
        ).append(rule)

    # Directed edges: rule_id -> list of provider rule_ids needed by its conditions.
    deps: dict[str, list[str]] = {}
    for rule in kb.rules:
        providers: list[str] = []
        for cond in rule.conditions:
            for provider in rules_by_goal.get(_goal_key(cond.fact, cond.value), []):
                if provider.id not in providers:
                    providers.append(provider.id)
        deps[rule.id] = providers

    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    path: list[str] = []
    seen_cycles: set[frozenset[str]] = set()
    issues: list[Issue] = []

    def dfs(rule_id: str) -> None:
        state[rule_id] = 1
        path.append(rule_id)
        for nxt in deps.get(rule_id, []):
            nxt_state = state.get(nxt, 0)
            if nxt_state == 1:
                idx = path.index(nxt)
                cycle = path[idx:]
                cycle_key = frozenset(cycle)
                if cycle_key not in seen_cycles:
                    seen_cycles.add(cycle_key)
                    chain = " -> ".join(cycle + [nxt])
                    issues.append(
                        Issue(
                            severity="error",
                            kind="circular_dependency",
                            rule_ids=list(cycle),
                            message=f"Circular rule dependency detected: {chain}.",
                        )
                    )
            elif nxt_state == 0:
                dfs(nxt)
        path.pop()
        state[rule_id] = 2

    for rule in kb.rules:
        if state.get(rule.id, 0) == 0:
            dfs(rule.id)

    return issues


def _expanded_fault_conditions(
    kb: RuleBase,
    branch: str,
    fault_name: str,
) -> set[tuple[str, type, Any]]:
    """Collect underlying leaf conditions (or direct conditions) for a branch fault."""
    derived_in_branch = {
        _goal_key(r.conclusion.fact, r.conclusion.value)
        for r in kb.rules
        if r.branch == branch
    }
    leaves: set[tuple[str, type, Any]] = set()
    visited_goals: set[tuple[str, type, Any]] = set()
    stack: list[tuple[str, Any]] = [("fault", fault_name)]

    while stack:
        fact, value = stack.pop()
        g_key = _goal_key(fact, value)
        if g_key in visited_goals:
            continue
        visited_goals.add(g_key)

        for rule in kb.rules_for(fact, value, branch=branch):
            for cond in rule.conditions:
                c_key = _goal_key(cond.fact, cond.value)
                if c_key in derived_in_branch:
                    stack.append((cond.fact, cond.value))
                else:
                    leaves.add(c_key)
    return leaves


def _check_cross_branch_overlap(kb: RuleBase) -> list[Issue]:
    fault_entries: list[tuple[str, str, set[tuple[str, type, Any]], list[str]]] = []
    for branch in kb.branches:
        for fault in kb.candidate_faults(branch=branch):
            conds = _expanded_fault_conditions(kb, branch, fault)
            rule_ids = [
                r.id for r in kb.rules_for("fault", fault, branch=branch)
            ]
            fault_entries.append((branch, fault, conds, rule_ids))

    issues: list[Issue] = []
    for i in range(len(fault_entries)):
        b1, f1, s1, rids1 = fault_entries[i]
        for j in range(i + 1, len(fault_entries)):
            b2, f2, s2, rids2 = fault_entries[j]
            if b1 == b2:
                continue
            union = s1 | s2
            if not union:
                continue
            jaccard = len(s1 & s2) / len(union)
            if jaccard > 0.60:
                issues.append(
                    Issue(
                        severity="info",
                        kind="cross_branch_overlap",
                        rule_ids=rids1 + rids2,
                        message=(
                            f"Cross-branch condition overlap ({jaccard:.0%} Jaccard) between "
                            f"'{b1}:{f1}' and '{b2}:{f2}'."
                        ),
                    )
                )
    return issues


def _coverage_summary_issues(kb: RuleBase) -> list[Issue]:
    branch_lines: list[str] = []
    facts_by_branch: dict[str, set[str]] = {}

    for branch in kb.branches:
        branch_rules = [r for r in kb.rules if r.branch == branch]
        faults = kb.candidate_faults(branch=branch)
        branch_facts = {
            cond.fact for r in branch_rules for cond in r.conditions
        }
        facts_by_branch[branch] = branch_facts
        branch_lines.append(
            f"{branch}: {len(branch_rules)} rules, {len(faults)} faults ({', '.join(faults)})"
        )

    fact_to_branches: dict[str, list[str]] = {}
    for branch, facts in facts_by_branch.items():
        for fact in facts:
            fact_to_branches.setdefault(fact, []).append(branch)

    shared_facts = {
        fact: branches
        for fact, branches in sorted(fact_to_branches.items())
        if len(branches) > 1
    }
    shared_text = (
        ", ".join(f"{fact} ({'/'.join(branches)})" for fact, branches in shared_facts.items())
        if shared_facts
        else "none"
    )

    summary_msg = (
        f"Coverage summary ({len(kb.rules)} total rules across {len(kb.branches)} branches): "
        + "; ".join(branch_lines)
        + f". Shared facts across branches: {shared_text}."
    )
    return [
        Issue(
            severity="info",
            kind="coverage_summary",
            rule_ids=[],
            message=summary_msg,
        )
    ]


def validate_kb(
    kb: RuleBase,
    questions: dict[str, str] | None = None,
) -> list[Issue]:
    """Run all static validation checks on a loaded RuleBase."""
    issues: list[Issue] = []
    issues.extend(_check_conflicts_and_redundancy(kb))
    issues.extend(_check_unreachable_and_missing(kb, questions))
    issues.extend(_check_dead_askable_facts(kb, questions))
    issues.extend(_check_circular_dependencies(kb))
    issues.extend(_check_cross_branch_overlap(kb))
    issues.extend(_coverage_summary_issues(kb))
    return issues


def format_report(issues: list[Issue]) -> str:
    """Format validation issues into a human-readable report grouped by severity."""
    grouped: dict[str, list[Issue]] = {"error": [], "warning": [], "info": []}
    for issue in issues:
        grouped.setdefault(issue.severity, []).append(issue)

    lines = [
        "WhyDown Knowledge Base Validation Report",
        f"Summary: {len(grouped['error'])} error(s), "
        f"{len(grouped['warning'])} warning(s), {len(grouped['info'])} info",
    ]

    for severity, heading in (("error", "ERRORS"), ("warning", "WARNINGS"), ("info", "INFO")):
        bucket = grouped.get(severity, [])
        lines.append(f"\n[{heading}] ({len(bucket)})")
        if not bucket:
            lines.append("  (none)")
            continue
        for item in bucket:
            rules_note = f" [rules: {', '.join(item.rule_ids)}]" if item.rule_ids else ""
            lines.append(f"  - ({item.kind}){rules_note} {item.message}")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint: python -m engine.validator [rules_dir]."""
    args = sys.argv[1:] if argv is None else argv
    rules_dir = Path(args[0]) if args else Path("rules")

    try:
        kb = load_rules(rules_dir)
    except RuleLoadError as exc:
        print(f"ERROR loading rules from {rules_dir}: {exc}", file=sys.stderr)
        return 1

    questions = load_questions(rules_dir)
    issues = validate_kb(kb, questions=questions)
    print(format_report(issues))
    return 1 if any(issue.severity == "error" for issue in issues) else 0


if __name__ == "__main__":
    raise SystemExit(main())
