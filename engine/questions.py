"""Question selection, prompt formatting, and interactive asking logic for WhyDown."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from engine.memory import NOT_SURE_CF

if TYPE_CHECKING:
    from engine.inference import NeedQuestion

ANSWER_CHOICES: tuple[str, ...] = ("yes", "no", "not sure")


def parse_answer(response: bool | str | None, cf: float | None = None) -> tuple[Any, float]:
    """Normalize a user response ('yes', 'no', 'not sure', or bool/None) into (value, cf)."""
    if isinstance(response, bool):
        return response, (1.0 if cf is None else cf)
    if response is None:
        return None, (NOT_SURE_CF if cf is None else cf)
    if isinstance(response, str):
        cleaned = response.strip().lower()
        if cleaned in {"yes", "y", "true"}:
            return True, (1.0 if cf is None else cf)
        if cleaned in {"no", "n", "false"}:
            return False, (1.0 if cf is None else cf)
        if cleaned in {"not sure", "unsure", "unknown", "maybe"}:
            return None, (NOT_SURE_CF if cf is None else cf)
    raise ValueError(f"Unsupported answer {response!r}; expected yes, no, or not sure")


def select_best_fact(
    faults_by_fact: dict[str, list[str]],
    rules_by_fact: dict[str, set[str]],
) -> str | None:
    """Pick the candidate fact that resolves the most candidate faults.

    Ties break by the number of viable rules referencing the fact, then by
    insertion order.
    """
    if not faults_by_fact:
        return None

    return max(
        faults_by_fact,
        key=lambda fact: (
            len(faults_by_fact[fact]),
            len(rules_by_fact.get(fact, set())),
        ),
    )


def load_questions(rules_dir: Path | str = "rules") -> dict[str, str]:
    """Load fact -> question prompt mappings from rules/*.json and questions.json."""
    directory = Path(rules_dir)
    if not directory.exists() or not directory.is_dir():
        return {}

    prompts: dict[str, str] = {}
    for json_file in sorted(directory.glob("*.json")):
        data = json.loads(json_file.read_text(encoding="utf-8"))
        if json_file.name == "questions.json" and isinstance(data, dict):
            for fact, text in data.items():
                if isinstance(fact, str) and isinstance(text, str) and text.strip():
                    prompts[fact] = text.strip()
        elif isinstance(data, dict) and isinstance(data.get("questions"), dict):
            for fact, text in data["questions"].items():
                if isinstance(fact, str) and isinstance(text, str) and text.strip():
                    prompts[fact] = text.strip()
    return prompts


def format_question(fact: str, question_map: dict[str, str] | None = None) -> str:
    """Return a human-readable prompt for fact, falling back to a readable default."""
    if question_map and fact in question_map:
        return question_map[fact]
    readable = fact.replace("_", " ").strip()
    return f"Is '{readable}' true?"


def ask_question_cli(
    need_question: NeedQuestion,
    *,
    question_map: dict[str, str] | None = None,
    explain_why_fn: Callable[[NeedQuestion], str] | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> str:
    """Prompt the user on CLI for NeedQuestion, supporting 'why' and yes/no/not sure."""
    prompt_text = format_question(need_question.fact, question_map)

    while True:
        output_fn(f"\n{prompt_text}")
        raw = input_fn("Answer (yes / no / not sure / why): ").strip()
        lowered = raw.lower()

        if lowered in {"why", "why?", "?"}:
            if explain_why_fn is not None:
                output_fn(explain_why_fn(need_question))
            else:
                faults = ", ".join(need_question.candidate_faults)
                output_fn(
                    f"Checking rule {need_question.rule.id} to evaluate: {faults}."
                )
            continue

        try:
            parse_answer(raw)
            return raw
        except ValueError:
            output_fn("Please answer 'yes', 'no', 'not sure', or 'why'.")
