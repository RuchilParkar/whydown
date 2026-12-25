"""Working memory for WhyDown: stores known facts, certainty factors, and provenance."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

MIN_CF = 0.0
MAX_CF = 1.0
NOT_SURE_CF = 0.5


def validate_cf(cf: float) -> float:
    """Validate that a certainty factor is numeric and within [0.0, 1.0]."""
    if isinstance(cf, bool) or not isinstance(cf, (int, float)):
        raise TypeError(f"Certainty factor must be a number, got {type(cf).__name__}")
    value = float(cf)
    if not (MIN_CF <= value <= MAX_CF):
        raise ValueError(f"Certainty factor must be in [{MIN_CF}, {MAX_CF}], got {cf}")
    return value


def combine_cf(cf1: float, cf2: float) -> float:
    """Combine two certainty factors supporting the same conclusion.

    Uses the standard independent-evidence formula: CF1 + CF2 * (1 - CF1).
    """
    c1 = validate_cf(cf1)
    c2 = validate_cf(cf2)
    return min(MAX_CF, c1 + c2 * (1.0 - c1))


def rule_certainty(rule_cf: float, condition_cfs: list[float]) -> float:
    """Compute a rule's output certainty as rule_cf * min(condition_cfs)."""
    base = validate_cf(rule_cf)
    if not condition_cfs:
        return base
    validated = [validate_cf(c) for c in condition_cfs]
    return base * min(validated)


@dataclass
class FactDerivation:
    """Provenance for a single assertion or rule firing."""

    cf: float
    source: str
    rule_id: str | None = None
    rule_source: str | None = None
    conditions: list[tuple[str, Any, float]] = field(default_factory=list)
    fix: list[str] = field(default_factory=list)


@dataclass
class FactEntry:
    """A (fact, value) pair stored in working memory with its combined certainty."""

    fact: str
    value: Any
    cf: float
    derivations: list[FactDerivation] = field(default_factory=list)


@dataclass(frozen=True)
class TraceEvent:
    """A chronological event recorded during a diagnosis session."""

    kind: str
    fact: str
    value: Any
    cf: float | None = None
    rule_id: str | None = None
    detail: str = ""


class WorkingMemory:
    """Stores known facts, certainty factors, asked questions, and reasoning trace."""

    def __init__(self) -> None:
        # Key includes type(value) because Python treats True == 1 and False == 0.
        self._entries: dict[tuple[str, type, Any], FactEntry] = {}
        self._asked_facts: set[str] = set()
        self._trace: list[TraceEvent] = []

    @staticmethod
    def _key(fact: str, value: Any) -> tuple[str, type, Any]:
        if not isinstance(fact, str) or not fact.strip():
            raise ValueError("Fact name must be a non-empty string")
        return (fact, type(value), value)

    def add_fact(
        self,
        fact: str,
        value: Any,
        cf: float,
        *,
        source: str = "user",
        rule_id: str | None = None,
        rule_source: str | None = None,
        conditions: list[tuple[str, Any, float]] | None = None,
        fix: list[str] | None = None,
    ) -> FactEntry:
        """Record a fact assertion or combine its CF if (fact, value) already exists."""
        validated_cf = validate_cf(cf)
        key = self._key(fact, value)

        derivation = FactDerivation(
            cf=validated_cf,
            source=source,
            rule_id=rule_id,
            rule_source=rule_source,
            conditions=list(conditions) if conditions else [],
            fix=list(fix) if fix else [],
        )

        if key in self._entries:
            entry = self._entries[key]
            entry.cf = combine_cf(entry.cf, validated_cf)
            entry.derivations.append(derivation)
        else:
            entry = FactEntry(
                fact=fact,
                value=value,
                cf=validated_cf,
                derivations=[derivation],
            )
            self._entries[key] = entry

        if source == "user":
            self._asked_facts.add(fact)

        event_kind = "rule_fired" if source == "rule" else "fact_set"
        self._trace.append(
            TraceEvent(
                kind=event_kind,
                fact=fact,
                value=value,
                cf=validated_cf,
                rule_id=rule_id,
                detail=f"combined_cf={entry.cf:.4f}",
            )
        )
        return entry

    def mark_asked(self, fact: str) -> None:
        """Record that a fact has been asked so it is never asked again."""
        if not isinstance(fact, str) or not fact.strip():
            raise ValueError("Fact name must be a non-empty string")
        if fact not in self._asked_facts:
            self._asked_facts.add(fact)
            self._trace.append(TraceEvent(kind="question_asked", fact=fact, value=None))

    def is_asked(self, fact: str) -> bool:
        """Return True if the user has already been asked about this fact."""
        return fact in self._asked_facts

    def is_known(self, fact: str) -> bool:
        """Return True if any value (including uncertain None) is recorded for fact."""
        return any(stored_fact == fact for (stored_fact, _, _) in self._entries)

    def get_entry(self, fact: str, value: Any) -> FactEntry | None:
        """Return the FactEntry for an exact (fact, value) pair, or None."""
        return self._entries.get(self._key(fact, value))

    def get_fact_entries(self, fact: str) -> list[FactEntry]:
        """Return all stored entries for fact, ordered from highest CF to lowest."""
        matches = [
            entry
            for (stored_fact, _, _), entry in self._entries.items()
            if stored_fact == fact
        ]
        matches.sort(key=lambda e: e.cf, reverse=True)
        return matches

    def get_certainty(self, fact: str, expected_value: Any) -> float | None:
        """Return the certainty factor for (fact, expected_value), or None if unknown.

        An uncertain ("not sure", value=None) answer is stored with NOT_SURE_CF
        for record-keeping, but does not satisfy a True or False condition.
        """
        exact = self.get_entry(fact, expected_value)
        if exact is not None:
            return exact.cf
        return None

    def get_faults(self) -> list[FactEntry]:
        """Return all concluded faults ranked from highest certainty to lowest."""
        return self.get_fact_entries("fault")

    def all_entries(self) -> list[FactEntry]:
        """Return a list of all stored FactEntry objects."""
        return list(self._entries.values())

    @property
    def asked_facts(self) -> frozenset[str]:
        """Return the set of facts already asked."""
        return frozenset(self._asked_facts)

    @property
    def trace(self) -> list[TraceEvent]:
        """Return a copy of the chronological reasoning trace."""
        return list(self._trace)

    def reset(self) -> None:
        """Clear all stored facts, asked flags, and trace events."""
        self._entries.clear()
        self._asked_facts.clear()
        self._trace.clear()
