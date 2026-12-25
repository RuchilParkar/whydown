"""Evaluation runner for the WhyDown rule-based inference engine."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Ensure project root is importable when executed as `python evaluation/run_eval.py`.
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engine.explain import format_full_trace
from engine.inference import DiagnosisSession, NeedQuestion, Result
from ui.helpers import RULES_DIR, load_branch_kb

DEFAULT_SCENARIOS_PATH = Path(__file__).resolve().parent / "scenarios.json"


def _normalize_answer(raw: str) -> str:
    cleaned = raw.strip().lower()
    if cleaned == "not_sure":
        return "not sure"
    return cleaned


def load_scenarios(path: Path | str = DEFAULT_SCENARIOS_PATH) -> list[dict[str, Any]]:
    """Load evaluation scenarios from JSON."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def evaluate_scenario(
    scenario: dict[str, Any],
    rules_dir: Path | str = RULES_DIR,
) -> dict[str, Any]:
    """Run a single scenario through DiagnosisSession using the branch KB."""
    branch = scenario["branch"]
    rule_base, _ = load_branch_kb(branch, rules_dir=rules_dir)
    total_askable = len(rule_base.leaf_facts())

    session = DiagnosisSession(rule_base, branch=branch)
    answers: dict[str, str] = scenario.get("answers", {})
    questions_asked = 0

    while True:
        outcome = session.step()
        if isinstance(outcome, Result):
            break
        assert isinstance(outcome, NeedQuestion)
        raw_answer = answers.get(outcome.fact, "not_sure")
        session.answer(outcome.fact, _normalize_answer(raw_answer))
        questions_asked += 1

    ranked = [(diag.fault, round(diag.cf, 4)) for diag in outcome.faults]
    top_fault = ranked[0][0] if ranked else None
    top_cf = ranked[0][1] if ranked else 0.0

    expected = scenario["expected_fault"]
    acceptable = list(scenario.get("acceptable_faults", []))
    valid_targets = {expected, *acceptable}

    top1_hit = top_fault in valid_targets if top_fault is not None else False
    top3_hit = any(fault in valid_targets for fault, _ in ranked[:3])

    return {
        "id": scenario["id"],
        "branch": branch,
        "description": scenario["description"],
        "expected_fault": expected,
        "acceptable_faults": acceptable,
        "top_fault": top_fault,
        "top_cf": top_cf,
        "ranked_faults": ranked,
        "inconclusive": outcome.inconclusive,
        "suggested_facts": list(outcome.suggested_facts),
        "top1_hit": top1_hit,
        "top3_hit": top3_hit,
        "questions_asked": questions_asked,
        "total_askable": total_askable,
        "trace": format_full_trace(outcome.memory),
    }


def _aggregate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    if count == 0:
        return {
            "count": 0,
            "top1_accuracy": 0.0,
            "top3_accuracy": 0.0,
            "avg_questions_asked": 0.0,
            "avg_askable_facts": 0.0,
            "avg_top_cf": 0.0,
        }
    return {
        "count": count,
        "top1_accuracy": sum(1 for r in rows if r["top1_hit"]) / count,
        "top3_accuracy": sum(1 for r in rows if r["top3_hit"]) / count,
        "avg_questions_asked": sum(r["questions_asked"] for r in rows) / count,
        "avg_askable_facts": sum(r["total_askable"] for r in rows) / count,
        "avg_top_cf": sum(r["top_cf"] for r in rows) / count,
    }


def evaluate_all(
    scenarios: list[dict[str, Any]],
    rules_dir: Path | str = RULES_DIR,
) -> dict[str, Any]:
    """Evaluate all scenarios and compute per-branch and overall metrics."""
    per_scenario = [evaluate_scenario(s, rules_dir=rules_dir) for s in scenarios]

    by_branch_rows: dict[str, list[dict[str, Any]]] = {}
    for row in per_scenario:
        by_branch_rows.setdefault(row["branch"], []).append(row)

    per_branch = {
        branch: _aggregate_metrics(rows)
        for branch, rows in sorted(by_branch_rows.items())
    }
    overall = _aggregate_metrics(per_scenario)
    failures = [row for row in per_scenario if not row["top1_hit"]]

    return {
        "overall": overall,
        "per_branch": per_branch,
        "per_scenario": per_scenario,
        "failures": failures,
    }


def format_eval_report(report: dict[str, Any]) -> str:
    """Format the evaluation results as a readable report with failures table."""
    lines = ["WhyDown Rule-Based Engine Evaluation", "=" * 38]

    lines.append("\nPer-scenario results:")
    lines.append(
        f"{'ID':<8} {'Branch':<20} {'Expected':<30} {'Actual':<30} {'CF':>5} {'Q':>5} {'T1':>3} {'T3':>3}"
    )
    lines.append("-" * 112)
    for r in report["per_scenario"]:
        actual = r["top_fault"] or "(inconclusive)"
        t1 = "OK" if r["top1_hit"] else "ERR"
        t3 = "OK" if r["top3_hit"] else "ERR"
        q_str = f"{r['questions_asked']}/{r['total_askable']}"
        lines.append(
            f"{r['id']:<8} {r['branch']:<20} {r['expected_fault']:<30} "
            f"{actual:<30} {r['top_cf']:>5.2f} {q_str:>5} {t1:>3} {t3:>3}"
        )

    lines.append("\nPer-branch summary:")
    lines.append(
        f"{'Branch':<22} {'N':>3} {'Top-1':>7} {'Top-3':>7} {'Avg Q / Askable':>16} {'Avg CF':>8}"
    )
    lines.append("-" * 68)
    for branch, stats in report["per_branch"].items():
        q_ratio = f"{stats['avg_questions_asked']:.2f} / {stats['avg_askable_facts']:.0f}"
        lines.append(
            f"{branch:<22} {stats['count']:>3} "
            f"{stats['top1_accuracy']*100:>6.1f}% "
            f"{stats['top3_accuracy']*100:>6.1f}% "
            f"{q_ratio:>16} "
            f"{stats['avg_top_cf']:>8.2f}"
        )

    ov = report["overall"]
    lines.append("-" * 68)
    ov_q = f"{ov['avg_questions_asked']:.2f} / {ov['avg_askable_facts']:.2f}"
    lines.append(
        f"{'OVERALL':<22} {ov['count']:>3} "
        f"{ov['top1_accuracy']*100:>6.1f}% "
        f"{ov['top3_accuracy']*100:>6.1f}% "
        f"{ov_q:>16} "
        f"{ov['avg_top_cf']:>8.2f}"
    )

    failures = report["failures"]
    lines.append(f"\nTop-1 Failures ({len(failures)}):")
    if not failures:
        lines.append("  (none)")
    else:
        for fail in failures:
            acc = (
                f" (acceptable: {', '.join(fail['acceptable_faults'])})"
                if fail["acceptable_faults"]
                else ""
            )
            actual_label = fail["top_fault"] or "(inconclusive)"
            lines.append(
                f"\n- {fail['id']} [{fail['branch']}]: expected {fail['expected_fault']}{acc}, "
                f"got {actual_label} (CF {fail['top_cf']:.2f})"
            )
            if fail.get("suggested_facts"):
                lines.append(f"    Suggested fact(s) to check: {', '.join(fail['suggested_facts'])}")
            for trace_line in fail["trace"].splitlines():
                lines.append(f"    {trace_line}")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate WhyDown rule-based engine.")
    parser.add_argument(
        "--scenarios",
        default=str(DEFAULT_SCENARIOS_PATH),
        help="Path to scenarios.json",
    )
    parser.add_argument(
        "--rules-dir",
        default=str(RULES_DIR),
        help="Path to rules/ directory",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Output JSON instead of formatted text",
    )
    args = parser.parse_args(argv)

    scenarios = load_scenarios(args.scenarios)
    report = evaluate_all(scenarios, rules_dir=args.rules_dir)
    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        print(format_eval_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
