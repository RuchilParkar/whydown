"""Rule base loader for WhyDown: reads and parses JSON rule files from rules/."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from engine.memory import validate_cf


class RuleLoadError(ValueError):
    """Raised when a rule file cannot be read or fails schema validation."""


@dataclass(frozen=True)
class Condition:
    """A single condition inside a rule's 'if' clause."""

    fact: str
    value: Any


@dataclass(frozen=True)
class Conclusion:
    """The conclusion produced when all of a rule's conditions hold."""

    fact: str
    value: Any
    cf: float


@dataclass(frozen=True)
class Rule:
    """A single IF-THEN diagnostic rule loaded from JSON."""

    id: str
    conditions: tuple[Condition, ...]
    conclusion: Conclusion
    source: str
    fix: tuple[str, ...] = ()
    branch: str = "general"


class RuleBase:
    """Indexed collection of rules loaded from one or more JSON files."""

    def __init__(self, rules: list[Rule]) -> None:
        self.rules: tuple[Rule, ...] = tuple(rules)
        self.by_id: dict[str, Rule] = {}
        self._by_conclusion: dict[tuple[str, type, Any], list[Rule]] = {}
        self._by_conclusion_fact: dict[str, list[Rule]] = {}
        branches_seen: list[str] = []

        for rule in self.rules:
            if rule.id in self.by_id:
                raise RuleLoadError(f"Duplicate rule id: {rule.id!r}")
            self.by_id[rule.id] = rule

            if rule.branch not in branches_seen:
                branches_seen.append(rule.branch)

            c_key = (rule.conclusion.fact, type(rule.conclusion.value), rule.conclusion.value)
            self._by_conclusion.setdefault(c_key, []).append(rule)
            self._by_conclusion_fact.setdefault(rule.conclusion.fact, []).append(rule)

        self.branches: tuple[str, ...] = tuple(branches_seen)

    def rules_for(
        self,
        fact: str,
        value: Any = None,
        *,
        branch: str | None = None,
    ) -> list[Rule]:
        """Return rules whose conclusion matches fact (and value, if provided).

        When branch is given, rules in that branch are returned; rules in other
        branches are excluded unless value/fact matches a shared general rule.
        """
        if value is None:
            candidates = self._by_conclusion_fact.get(fact, [])
        else:
            candidates = self._by_conclusion.get((fact, type(value), value), [])

        if branch is None:
            return list(candidates)
        return [r for r in candidates if r.branch == branch]

    def candidate_faults(self, branch: str | None = None) -> list[str]:
        """Return distinct fault names concluded by rules (optionally in a branch)."""
        seen: list[str] = []
        for rule in self.rules_for("fault", branch=branch):
            if rule.conclusion.value not in seen:
                seen.append(rule.conclusion.value)
        return seen

    def derived_facts(self) -> set[str]:
        """Return the set of fact names that appear as a rule conclusion."""
        return {rule.conclusion.fact for rule in self.rules}

    def all_condition_facts(self) -> set[str]:
        """Return the set of fact names referenced in rule conditions."""
        return {cond.fact for rule in self.rules for cond in rule.conditions}

    def leaf_facts(self) -> set[str]:
        """Return condition facts that no rule can derive (askable facts)."""
        return self.all_condition_facts() - self.derived_facts()


def _require_non_empty_str(value: Any, field_name: str, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RuleLoadError(f"{context}: '{field_name}' must be a non-empty string")
    return value.strip()


def parse_rule(raw: Any, *, default_branch: str = "general", context: str = "rule") -> Rule:
    """Validate and convert a raw JSON dict into a Rule object."""
    if not isinstance(raw, dict):
        raise RuleLoadError(f"{context}: rule must be a JSON object")

    rule_id = _require_non_empty_str(raw.get("id"), "id", context)
    rule_ctx = f"{context} ({rule_id})"

    raw_if = raw.get("if")
    if not isinstance(raw_if, list) or not raw_if:
        raise RuleLoadError(f"{rule_ctx}: 'if' must be a non-empty list of conditions")

    conditions: list[Condition] = []
    for idx, cond in enumerate(raw_if):
        if not isinstance(cond, dict):
            raise RuleLoadError(f"{rule_ctx}: condition #{idx} must be an object")
        fact = _require_non_empty_str(cond.get("fact"), "fact", f"{rule_ctx} condition #{idx}")
        if "value" not in cond or cond["value"] is None:
            raise RuleLoadError(f"{rule_ctx} condition #{idx}: 'value' is required")
        conditions.append(Condition(fact=fact, value=cond["value"]))

    raw_then = raw.get("then")
    if not isinstance(raw_then, dict):
        raise RuleLoadError(f"{rule_ctx}: 'then' must be an object")
    then_fact = _require_non_empty_str(raw_then.get("fact"), "fact", f"{rule_ctx} 'then'")
    if "value" not in raw_then or raw_then["value"] is None:
        raise RuleLoadError(f"{rule_ctx} 'then': 'value' is required")
    if "cf" not in raw_then:
        raise RuleLoadError(f"{rule_ctx} 'then': 'cf' is required")
    try:
        cf = validate_cf(raw_then["cf"])
    except (TypeError, ValueError) as exc:
        raise RuleLoadError(f"{rule_ctx} 'then': {exc}") from exc

    source = _require_non_empty_str(raw.get("source"), "source", rule_ctx)

    raw_fix = raw.get("fix", [])
    if not isinstance(raw_fix, list):
        raise RuleLoadError(f"{rule_ctx}: 'fix' must be a list of strings")
    fix_steps: list[str] = []
    for idx, step in enumerate(raw_fix):
        fix_steps.append(_require_non_empty_str(step, f"fix[{idx}]", rule_ctx))

    branch_raw = raw.get("branch", default_branch)
    branch = _require_non_empty_str(branch_raw, "branch", rule_ctx)

    return Rule(
        id=rule_id,
        conditions=tuple(conditions),
        conclusion=Conclusion(fact=then_fact, value=raw_then["value"], cf=cf),
        source=source,
        fix=tuple(fix_steps),
        branch=branch,
    )


def load_rules_file(path: Path | str) -> list[Rule]:
    """Load and validate all rules from a single JSON file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise RuleLoadError(f"Rule file not found: {file_path}")

    try:
        data = json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuleLoadError(f"{file_path}: invalid JSON ({exc})") from exc

    default_branch = file_path.stem

    if isinstance(data, list):
        raw_rules = data
    elif isinstance(data, dict):
        if "branch" in data:
            default_branch = _require_non_empty_str(
                data["branch"], "branch", str(file_path)
            )
        raw_rules = data.get("rules")
        if not isinstance(raw_rules, list):
            raise RuleLoadError(
                f"{file_path}: object format must contain a 'rules' list"
            )
    else:
        raise RuleLoadError(
            f"{file_path}: top-level JSON must be a list of rules or an object with 'rules'"
        )

    return [
        parse_rule(raw, default_branch=default_branch, context=f"{file_path.name}[{idx}]")
        for idx, raw in enumerate(raw_rules)
    ]


def load_rules(rules_dir: Path | str = "rules") -> RuleBase:
    """Load all *.json rule files from rules_dir into an indexed RuleBase."""
    directory = Path(rules_dir)
    if not directory.exists() or not directory.is_dir():
        raise RuleLoadError(f"Rules directory not found: {directory}")

    all_rules: list[Rule] = []
    for json_file in sorted(directory.glob("*.json")):
        if json_file.name == "questions.json":
            continue
        all_rules.extend(load_rules_file(json_file))

    return RuleBase(all_rules)
