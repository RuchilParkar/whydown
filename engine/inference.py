"""Backward-chaining inference engine with an explicit goal stack and CF combination."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from engine.memory import (
    FactDerivation,
    WorkingMemory,
    rule_certainty,
)
from engine.questions import parse_answer as parse_user_answer
from engine.questions import select_best_fact
from engine.rules_loader import Rule, RuleBase


@dataclass(frozen=True)
class GoalFrame:
    """A single goal frame on the explicit backward-chaining goal stack."""

    fact: str
    value: Any
    rule_id: str | None = None


@dataclass(frozen=True)
class NeedQuestion:
    """Returned when inference needs an answer for an unasked leaf fact."""

    fact: str
    rule: Rule
    goal_stack: tuple[GoalFrame, ...]
    candidate_faults: tuple[str, ...]


@dataclass(frozen=True)
class FaultDiagnosis:
    """A concluded fault with combined certainty, fix steps, and rule provenance."""

    fault: str
    cf: float
    fix: tuple[str, ...]
    rule_ids: tuple[str, ...]
    sources: tuple[str, ...]
    derivations: tuple[FactDerivation, ...]


@dataclass(frozen=True)
class Result:
    """Final diagnosis result containing faults ranked from highest to lowest CF."""

    faults: tuple[FaultDiagnosis, ...]
    memory: WorkingMemory
    inconclusive: bool = False
    suggested_facts: tuple[str, ...] = ()


class DiagnosisSession:
    """Stateful, I/O-free backward-chaining diagnosis session."""

    def __init__(
        self,
        rule_base: RuleBase,
        memory: WorkingMemory | None = None,
        *,
        branch: str | None = None,
    ) -> None:
        self.rule_base = rule_base
        self.memory = memory if memory is not None else WorkingMemory()
        self.branch = branch
        self._fired_rules: set[str] = set()
        self._failed_rules: set[str] = set()
        self._pending_question: NeedQuestion | None = None
        self._derived_fact_names = rule_base.derived_facts()

    def _goal_key(self, fact: str, value: Any) -> tuple[str, type, Any]:
        return (fact, type(value), value)

    def _rules_for(self, fact: str, value: Any) -> list[Rule]:
        return self.rule_base.rules_for(fact, value, branch=self.branch)

    def _is_leaf_fact(self, fact: str) -> bool:
        """Return True if no rule in the rule base derives this fact."""
        return fact not in self._derived_fact_names

    def _is_contradicted(self, fact: str, expected_value: Any) -> bool:
        """Return True if working memory or a prior question rules out expected_value."""
        if self.memory.get_certainty(fact, expected_value) is not None:
            return False
        return self.memory.is_known(fact) or self.memory.is_asked(fact)

    def _evaluate_known_goals(self) -> None:
        """Use an explicit goal stack to fire all rules already satisfied in memory."""
        candidate_faults = self.rule_base.candidate_faults(branch=self.branch)

        while True:
            fired_any = False
            for fault_name in candidate_faults:
                if self._try_derive_with_stack("fault", fault_name):
                    fired_any = True
            if not fired_any:
                break

    def _try_derive_with_stack(self, root_fact: str, root_value: Any) -> bool:
        """Run an explicit goal-stack pass from (root_fact, root_value), firing ready rules."""
        fired_any = False

        # Each stack frame holds: [goal_fact, goal_value, rules_list, next_rule_idx]
        root_rules = self._rules_for(root_fact, root_value)
        stack: list[list[Any]] = [[root_fact, root_value, root_rules, 0]]
        active_goals: set[tuple[str, type, Any]] = {self._goal_key(root_fact, root_value)}

        while stack:
            frame = stack[-1]
            goal_fact, goal_value, rules, idx = frame

            if idx >= len(rules):
                active_goals.discard(self._goal_key(goal_fact, goal_value))
                stack.pop()
                continue

            rule: Rule = rules[idx]
            frame[3] = idx + 1

            if rule.id in self._fired_rules or rule.id in self._failed_rules:
                continue

            cond_cfs: list[float] = []
            cond_evidence: list[tuple[str, Any, float]] = []
            contradicted = False
            subgoals_to_push: list[tuple[str, Any]] = []
            has_cycle = False

            for cond in rule.conditions:
                cf = self.memory.get_certainty(cond.fact, cond.value)
                if cf is not None:
                    cond_cfs.append(cf)
                    cond_evidence.append((cond.fact, cond.value, cf))
                    continue

                if self._is_contradicted(cond.fact, cond.value):
                    contradicted = True
                    break

                if not self._is_leaf_fact(cond.fact):
                    c_key = self._goal_key(cond.fact, cond.value)
                    if c_key in active_goals:
                        # Circular dependency on the active goal stack: skip this path.
                        has_cycle = True
                        break
                    subgoals_to_push.append((cond.fact, cond.value))

            if contradicted:
                self._failed_rules.add(rule.id)
                continue

            if has_cycle:
                continue

            if subgoals_to_push:
                blocked_on_subgoal = False
                for sub_fact, sub_value in subgoals_to_push:
                    viable_sub_rules = [
                        r for r in self._rules_for(sub_fact, sub_value)
                        if r.id not in self._fired_rules and r.id not in self._failed_rules
                    ]
                    if not viable_sub_rules:
                        blocked_on_subgoal = True
                        break
                    sub_key = self._goal_key(sub_fact, sub_value)
                    if sub_key not in active_goals:
                        active_goals.add(sub_key)
                        stack.append([sub_fact, sub_value, viable_sub_rules, 0])

                if blocked_on_subgoal:
                    self._failed_rules.add(rule.id)
                continue

            if len(cond_cfs) == len(rule.conditions):
                out_cf = rule_certainty(rule.conclusion.cf, cond_cfs)
                self.memory.add_fact(
                    rule.conclusion.fact,
                    rule.conclusion.value,
                    out_cf,
                    source="rule",
                    rule_id=rule.id,
                    rule_source=rule.source,
                    conditions=cond_evidence,
                    fix=list(rule.fix),
                )
                self._fired_rules.add(rule.id)
                fired_any = True

        return fired_any

    def _collect_needed_leaves(
        self,
        fault_name: str,
    ) -> list[tuple[str, Rule, tuple[GoalFrame, ...]]]:
        """Collect unasked leaf facts needed by viable rules for fault_name.

        Uses an explicit stack with cycle tracking so circular rules terminate.
        """
        collected: list[tuple[str, Rule, tuple[GoalFrame, ...]]] = []

        # Stack items: ("goal", fact, value, path_frames, active_goal_keys)
        #           or ("leaf", leaf_fact, rule, path_frames)
        root_key = self._goal_key("fault", fault_name)
        dfs_stack: list[tuple[Any, ...]] = [
            ("goal", "fault", fault_name, (), frozenset({root_key}))
        ]
        visited_goals: set[tuple[str, type, Any]] = set()

        while dfs_stack:
            item = dfs_stack.pop()
            if item[0] == "leaf":
                _, leaf, rule, path = item
                collected.append((leaf, rule, path))
                continue

            _, fact, value, path, active_keys = item
            g_key = self._goal_key(fact, value)
            if g_key in visited_goals and path:
                continue
            visited_goals.add(g_key)

            pending_items: list[tuple[Any, ...]] = []
            for rule in self._rules_for(fact, value):
                if rule.id in self._fired_rules or rule.id in self._failed_rules:
                    continue

                if any(self._is_contradicted(c.fact, c.value) for c in rule.conditions):
                    self._failed_rules.add(rule.id)
                    continue

                new_path = path + (GoalFrame(fact=fact, value=value, rule_id=rule.id),)
                rule_has_cycle_or_dead_subgoal = False
                rule_items: list[tuple[Any, ...]] = []

                for cond in rule.conditions:
                    if self.memory.get_certainty(cond.fact, cond.value) is not None:
                        continue
                    if self._is_leaf_fact(cond.fact):
                        if not self.memory.is_asked(cond.fact):
                            rule_items.append(("leaf", cond.fact, rule, new_path))
                    else:
                        c_key = self._goal_key(cond.fact, cond.value)
                        if c_key in active_keys:
                            rule_has_cycle_or_dead_subgoal = True
                            break
                        if not self._has_viable_path(cond.fact, cond.value, active_keys):
                            rule_has_cycle_or_dead_subgoal = True
                            break
                        rule_items.append(
                            ("goal", cond.fact, cond.value, new_path, active_keys | {c_key})
                        )

                if not rule_has_cycle_or_dead_subgoal:
                    pending_items.extend(rule_items)

            # Push in reverse so LIFO pops preserve rule/condition order on ties.
            dfs_stack.extend(reversed(pending_items))

        return collected

    def _has_viable_path(
        self,
        fact: str,
        value: Any,
        active_keys: frozenset[tuple[str, type, Any]],
    ) -> bool:
        """Return True if (fact, value) has at least one non-cyclic, viable derivation."""
        if self.memory.get_certainty(fact, value) is not None:
            return True
        if self._is_leaf_fact(fact):
            return not self._is_contradicted(fact, value)

        goal_key = self._goal_key(fact, value)
        if goal_key in active_keys:
            return False

        next_active = active_keys | {goal_key}
        for rule in self._rules_for(fact, value):
            if rule.id in self._fired_rules or rule.id in self._failed_rules:
                continue
            if any(self._is_contradicted(c.fact, c.value) for c in rule.conditions):
                continue
            if all(
                self._has_viable_path(c.fact, c.value, next_active)
                for c in rule.conditions
            ):
                return True
        return False

    def _select_next_question(self) -> NeedQuestion | None:
        """Select the unasked leaf fact that helps resolve the most candidate faults."""
        faults_by_fact: dict[str, list[str]] = {}
        rule_count_by_fact: dict[str, set[str]] = {}
        first_context_by_fact: dict[str, tuple[Rule, tuple[GoalFrame, ...]]] = {}

        for fault_name in self.rule_base.candidate_faults(branch=self.branch):
            for leaf, rule, goal_path in self._collect_needed_leaves(fault_name):
                fault_list = faults_by_fact.setdefault(leaf, [])
                if fault_name not in fault_list:
                    fault_list.append(fault_name)
                rule_count_by_fact.setdefault(leaf, set()).add(rule.id)
                first_context_by_fact.setdefault(leaf, (rule, goal_path))

        best_fact = select_best_fact(faults_by_fact, rule_count_by_fact)
        if best_fact is None:
            return None
        rule, goal_path = first_context_by_fact[best_fact]
        return NeedQuestion(
            fact=best_fact,
            rule=rule,
            goal_stack=goal_path,
            candidate_faults=tuple(faults_by_fact[best_fact]),
        )

    def _is_definitely_contradicted(self, fact: str, expected_value: Any) -> bool:
        """Return True only when a definite non-matching value is known for fact."""
        if self.memory.get_certainty(fact, expected_value) is not None:
            return False
        if self.memory.get_entry(fact, None) is not None:
            return False
        return self.memory.is_known(fact)

    def _has_potential_path(
        self,
        fact: str,
        value: Any,
        active_keys: frozenset[tuple[str, type, Any]],
    ) -> bool:
        """Return True if (fact, value) could succeed once 'not sure' facts are checked."""
        if self.memory.get_certainty(fact, value) is not None:
            return True
        if self._is_leaf_fact(fact):
            return not self._is_definitely_contradicted(fact, value)

        goal_key = self._goal_key(fact, value)
        if goal_key in active_keys:
            return False

        next_active = active_keys | {goal_key}
        for rule in self._rules_for(fact, value):
            if any(self._is_definitely_contradicted(c.fact, c.value) for c in rule.conditions):
                continue
            if all(
                self._has_potential_path(c.fact, c.value, next_active)
                for c in rule.conditions
            ):
                return True
        return False

    def _suggest_facts_to_check(self) -> tuple[str, ...]:
        """Suggest 'not sure' (or unchecked) facts that could unlock a diagnosis."""
        faults_by_fact: dict[str, set[str]] = {}
        rules_by_fact: dict[str, set[str]] = {}

        for fault_name in self.rule_base.candidate_faults(branch=self.branch):
            root_key = self._goal_key("fault", fault_name)
            stack: list[tuple[str, Any, frozenset[tuple[str, type, Any]]]] = [
                ("fault", fault_name, frozenset({root_key}))
            ]
            visited: set[tuple[str, type, Any]] = set()

            while stack:
                fact, value, active_keys = stack.pop()
                g_key = self._goal_key(fact, value)
                if g_key in visited:
                    continue
                visited.add(g_key)

                for rule in self._rules_for(fact, value):
                    if any(
                        self._is_definitely_contradicted(c.fact, c.value)
                        for c in rule.conditions
                    ):
                        continue
                    if not all(
                        self._has_potential_path(c.fact, c.value, active_keys)
                        for c in rule.conditions
                    ):
                        continue

                    for cond in rule.conditions:
                        if self.memory.get_certainty(cond.fact, cond.value) is not None:
                            continue
                        if self._is_leaf_fact(cond.fact):
                            if self.memory.get_entry(cond.fact, None) is not None:
                                faults_by_fact.setdefault(cond.fact, set()).add(fault_name)
                                rules_by_fact.setdefault(cond.fact, set()).add(rule.id)
                        else:
                            c_key = self._goal_key(cond.fact, cond.value)
                            if c_key not in active_keys:
                                stack.append((cond.fact, cond.value, active_keys | {c_key}))

        if faults_by_fact:
            ordered = sorted(
                faults_by_fact,
                key=lambda f: (-len(faults_by_fact[f]), -len(rules_by_fact.get(f, set())), f),
            )
            return tuple(ordered)

        # Fallback: any 'not sure' facts the user left unresolved.
        uncertain = [
            entry.fact
            for entry in self.memory.all_entries()
            if entry.value is None
        ]
        return tuple(dict.fromkeys(uncertain))

    def _build_result(self) -> Result:
        diagnoses: list[FaultDiagnosis] = []
        for entry in self.memory.get_faults():
            fixes: list[str] = []
            rule_ids: list[str] = []
            sources: list[str] = []
            for deriv in entry.derivations:
                if deriv.rule_id and deriv.rule_id not in rule_ids:
                    rule_ids.append(deriv.rule_id)
                if deriv.rule_source and deriv.rule_source not in sources:
                    sources.append(deriv.rule_source)
                for step in deriv.fix:
                    if step not in fixes:
                        fixes.append(step)
            diagnoses.append(
                FaultDiagnosis(
                    fault=str(entry.value),
                    cf=entry.cf,
                    fix=tuple(fixes),
                    rule_ids=tuple(rule_ids),
                    sources=tuple(sources),
                    derivations=tuple(entry.derivations),
                )
            )
        if not diagnoses:
            return Result(
                faults=(),
                memory=self.memory,
                inconclusive=True,
                suggested_facts=self._suggest_facts_to_check(),
            )
        return Result(faults=tuple(diagnoses), memory=self.memory)

    def step(self) -> NeedQuestion | Result:
        """Advance backward chaining until a question is needed or diagnosis finishes."""
        if self._pending_question is not None:
            return self._pending_question

        self._evaluate_known_goals()
        question = self._select_next_question()
        if question is not None:
            self._pending_question = question
            return question

        return self._build_result()

    def answer(self, fact: str, response: bool | str | None, *, cf: float | None = None) -> None:
        """Record a user answer ('yes', 'no', 'not sure', or bool) and clear pending prompt."""
        if self.memory.is_asked(fact):
            raise ValueError(f"Fact {fact!r} has already been asked")
        value, resolved_cf = parse_user_answer(response, cf=cf)
        self.memory.add_fact(fact, value, resolved_cf, source="user")
        if self._pending_question is not None and self._pending_question.fact == fact:
            self._pending_question = None
