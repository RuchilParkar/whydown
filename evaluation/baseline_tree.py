"""Decision tree baseline comparison for WhyDown using scikit-learn.

Synthetic Training Data Generation:
    For each symptom branch, this module generates a synthetic training dataset
    of 200 labelled cases completely separate from evaluation/scenarios.json.
    Each synthetic case is created by:
      1. Extracting valid leaf-fact patterns that satisfy a rule chain leading
         to one of the branch's candidate faults.
      2. Assigning random background values ({0.0, 0.5, 1.0}) to unrelated leaf
         facts.
      3. Injecting realistic user uncertainty/noise (randomly turning some
         required answers into 0.5 for "not sure" and occasionally flipping
         values).

    Note: Because this training set is synthetic (derived from domain rule
    patterns plus noise rather than real user logs), the DecisionTreeClassifier
    serves strictly as a supervised ML baseline for comparing accuracy,
    question count, explainability, and uncertainty handling against WhyDown's
    rule-based backward-chaining engine.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

from sklearn.tree import DecisionTreeClassifier

# Ensure project root is importable when executed as `python evaluation/baseline_tree.py`.
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engine.rules_loader import RuleBase
from evaluation.run_eval import DEFAULT_SCENARIOS_PATH, evaluate_all, load_scenarios
from ui.helpers import RULES_DIR, load_branch_kb

ANSWER_TO_FLOAT = {
    "no": 0.0,
    "not_sure": 0.5,
    "not sure": 0.5,
    "yes": 1.0,
}


def _collect_fault_witnesses(
    rule_base: RuleBase,
    branch: str,
    fact: str,
    value: Any,
    seen: set[tuple[str, Any]],
) -> list[dict[str, float]]:
    """Enumerate consistent leaf-fact assignments that prove (fact, value)."""
    if fact not in rule_base.derived_facts():
        return [{fact: 1.0 if value is True else 0.0}]

    key = (fact, value)
    if key in seen:
        return []
    next_seen = seen | {key}

    witnesses: list[dict[str, float]] = []
    for rule in rule_base.rules_for(fact, value, branch=branch):
        partial: list[dict[str, float]] = [{}]
        for cond in rule.conditions:
            sub_witnesses = _collect_fault_witnesses(
                rule_base, branch, cond.fact, cond.value, next_seen
            )
            next_partial: list[dict[str, float]] = []
            for p in partial:
                for sw in sub_witnesses:
                    if all(p[k] == v for k, v in sw.items() if k in p):
                        merged = dict(p)
                        merged.update(sw)
                        next_partial.append(merged)
            partial = next_partial
            if not partial:
                break
        witnesses.extend(partial)
    return witnesses


def generate_synthetic_branch_data(
    rule_base: RuleBase,
    branch: str,
    *,
    n_samples: int = 200,
    seed: int = 42,
) -> tuple[list[str], list[list[float]], list[str]]:
    """Generate ~n_samples synthetic labelled examples for a single branch."""
    rng = random.Random(seed)
    features = sorted(rule_base.leaf_facts())
    faults = rule_base.candidate_faults(branch=branch)

    witnesses_by_fault: dict[str, list[dict[str, float]]] = {}
    for fault in faults:
        w = _collect_fault_witnesses(rule_base, branch, "fault", fault, set())
        if w:
            witnesses_by_fault[fault] = w

    x_rows: list[list[float]] = []
    y_labels: list[str] = []

    for idx in range(n_samples):
        fault = faults[idx % len(faults)]
        pattern = rng.choice(witnesses_by_fault[fault])

        # Background unrelated facts sampled across No / Not sure / Yes.
        row_map = {
            feat: rng.choices([0.0, 0.5, 1.0], weights=[0.45, 0.15, 0.40], k=1)[0]
            for feat in features
        }
        for feat, val in pattern.items():
            # Inject realistic uncertainty ("not sure") and occasional noise on inputs.
            roll = rng.random()
            if roll < 0.10:
                row_map[feat] = 0.5
            elif roll < 0.13:
                row_map[feat] = 1.0 - val
            else:
                row_map[feat] = val

        x_rows.append([row_map[feat] for feat in features])
        y_labels.append(fault)

    return features, x_rows, y_labels


def _encode_scenario(
    scenario: dict[str, Any],
    features: list[str],
) -> list[float]:
    answers = scenario.get("answers", {})
    encoded: list[float] = []
    for feat in features:
        raw = str(answers.get(feat, "not_sure")).strip().lower()
        encoded.append(ANSWER_TO_FLOAT.get(raw, 0.5))
    return encoded


def evaluate_baseline_tree(
    scenarios: list[dict[str, Any]],
    rules_dir: Path | str = RULES_DIR,
    *,
    samples_per_branch: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Train one DecisionTreeClassifier per branch and evaluate on scenarios."""
    branches = sorted({s["branch"] for s in scenarios})
    models: dict[str, tuple[DecisionTreeClassifier, list[str]]] = {}
    tree_depths: dict[str, int] = {}

    for branch in branches:
        rb, _ = load_branch_kb(branch, rules_dir=rules_dir)
        features, x_train, y_train = generate_synthetic_branch_data(
            rb, branch, n_samples=samples_per_branch, seed=seed
        )
        clf = DecisionTreeClassifier(random_state=seed)
        clf.fit(x_train, y_train)
        models[branch] = (clf, features)
        tree_depths[branch] = int(clf.get_depth())

    per_scenario: list[dict[str, Any]] = []
    for scenario in scenarios:
        branch = scenario["branch"]
        clf, features = models[branch]
        vec = _encode_scenario(scenario, features)

        probs = clf.predict_proba([vec])[0]
        ranked_pairs = sorted(
            zip(clf.classes_, probs),
            key=lambda item: float(item[1]),
            reverse=True,
        )
        ranked = [(str(label), round(float(prob), 4)) for label, prob in ranked_pairs]
        top_fault = ranked[0][0] if ranked else None
        top_prob = ranked[0][1] if ranked else 0.0

        # Number of internal splits traversed in the fitted decision tree.
        path_splits = int(clf.decision_path([vec]).nnz - 1)

        expected = scenario["expected_fault"]
        acceptable = list(scenario.get("acceptable_faults", []))
        valid_targets = {expected, *acceptable}

        per_scenario.append(
            {
                "id": scenario["id"],
                "branch": branch,
                "expected_fault": expected,
                "acceptable_faults": acceptable,
                "top_fault": top_fault,
                "top_prob": top_prob,
                "ranked_faults": ranked,
                "top1_hit": top_fault in valid_targets,
                "top3_hit": any(f in valid_targets for f, _ in ranked[:3]),
                "path_splits": path_splits,
                "total_features": len(features),
            }
        )

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        if n == 0:
            return {}
        return {
            "count": n,
            "top1_accuracy": sum(1 for r in rows if r["top1_hit"]) / n,
            "top3_accuracy": sum(1 for r in rows if r["top3_hit"]) / n,
            "avg_path_splits": sum(r["path_splits"] for r in rows) / n,
            "avg_total_features": sum(r["total_features"] for r in rows) / n,
            "avg_top_prob": sum(r["top_prob"] for r in rows) / n,
        }

    by_branch_rows: dict[str, list[dict[str, Any]]] = {}
    for row in per_scenario:
        by_branch_rows.setdefault(row["branch"], []).append(row)

    per_branch = {}
    for branch, rows in sorted(by_branch_rows.items()):
        stats = _agg(rows)
        stats["tree_depth"] = tree_depths[branch]
        per_branch[branch] = stats

    overall = _agg(per_scenario)
    overall["avg_tree_depth"] = sum(tree_depths.values()) / len(tree_depths)
    failures = [r for r in per_scenario if not r["top1_hit"]]

    return {
        "training_samples_per_branch": samples_per_branch,
        "overall": overall,
        "per_branch": per_branch,
        "per_scenario": per_scenario,
        "failures": failures,
    }


def format_baseline_report(
    tree_report: dict[str, Any],
    rule_report: dict[str, Any],
) -> str:
    """Format Decision Tree baseline metrics and side-by-side comparison table."""
    lines = [
        "Decision Tree Baseline Evaluation (Synthetic Training Set)",
        "=" * 58,
        f"Training set: {tree_report['training_samples_per_branch']} synthetic cases per branch (separate from scenarios.json)",
    ]

    lines.append("\nPer-branch Decision Tree summary:")
    lines.append(
        f"{'Branch':<22} {'N':>3} {'Top-1':>7} {'Top-3':>7} {'Depth':>6} {'Avg Splits / Feats':>19} {'Avg Prob':>9}"
    )
    lines.append("-" * 78)
    for branch, st in tree_report["per_branch"].items():
        q_str = f"{st['avg_path_splits']:.2f} / {st['avg_total_features']:.0f}"
        lines.append(
            f"{branch:<22} {st['count']:>3} "
            f"{st['top1_accuracy']*100:>6.1f}% "
            f"{st['top3_accuracy']*100:>6.1f}% "
            f"{st['tree_depth']:>6} "
            f"{q_str:>19} "
            f"{st['avg_top_prob']:>9.2f}"
        )

    ov_t = tree_report["overall"]
    lines.append("-" * 78)
    ov_q = f"{ov_t['avg_path_splits']:.2f} / {ov_t['avg_total_features']:.2f}"
    lines.append(
        f"{'OVERALL':<22} {ov_t['count']:>3} "
        f"{ov_t['top1_accuracy']*100:>6.1f}% "
        f"{ov_t['top3_accuracy']*100:>6.1f}% "
        f"{ov_t['avg_tree_depth']:>6.1f} "
        f"{ov_q:>19} "
        f"{ov_t['avg_top_prob']:>9.2f}"
    )

    failures = tree_report["failures"]
    lines.append(f"\nDecision Tree Top-1 Failures ({len(failures)}):")
    if not failures:
        lines.append("  (none)")
    else:
        for fail in failures:
            acc = (
                f" (acceptable: {', '.join(fail['acceptable_faults'])})"
                if fail["acceptable_faults"]
                else ""
            )
            lines.append(
                f"  - {fail['id']} [{fail['branch']}]: expected {fail['expected_fault']}{acc}, "
                f"got {fail['top_fault']} (prob {fail['top_prob']:.2f})"
            )

    ov_r = rule_report["overall"]
    lines.extend(
        [
            "\nComparison: Rule-Based Engine vs. Decision Tree Baseline",
            "=" * 58,
            f"{'Dimension':<24} | {'WhyDown (Rule-Based)':<34} | {'DecisionTreeClassifier'}",
            "-" * 92,
            f"{'Top-1 accuracy':<24} | {ov_r['top1_accuracy']*100:>6.1f}%{'':<27} | {ov_t['top1_accuracy']*100:>6.1f}%",
            f"{'Top-3 accuracy':<24} | {ov_r['top3_accuracy']*100:>6.1f}%{'':<27} | {ov_t['top3_accuracy']*100:>6.1f}%",
            f"{'Questions needed':<24} | {ov_r['avg_questions_asked']:.2f} / {ov_r['avg_askable_facts']:.2f} avg asked{'':<14} | {ov_t['avg_total_features']:.2f} upfront ({ov_t['avg_path_splits']:.2f} tree splits)",
            f"{'Explainability':<24} | {'Why?/How? + rule sources & trace':<34} | {'Split thresholds only; no rationale'}",
            f"{'Handling of not sure':<24} | {'CF=0.5 attenuation & combination':<34} | {'Numeric 0.5 feature; no CF model'}",
            "",
            "Limitations of the Decision Tree baseline:",
            "- Cannot explain WHY a question is asked or HOW a fault follows from domain rules and citations.",
            "- Cannot propagate or combine certainty factors (CF1 + CF2*(1-CF1)) when answers are 'not sure'.",
            "- Expects a fixed feature vector rather than dynamically asking only necessary questions via backward chaining, and requires retraining whenever rules change.",
        ]
    )

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate DecisionTreeClassifier baseline.")
    parser.add_argument("--scenarios", default=str(DEFAULT_SCENARIOS_PATH))
    parser.add_argument("--rules-dir", default=str(RULES_DIR))
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    scenarios = load_scenarios(args.scenarios)
    tree_report = evaluate_baseline_tree(
        scenarios,
        rules_dir=args.rules_dir,
        samples_per_branch=args.samples,
        seed=args.seed,
    )
    rule_report = evaluate_all(scenarios, rules_dir=args.rules_dir)

    if args.as_json:
        print(json.dumps({"rule_based": rule_report, "decision_tree": tree_report}, indent=2))
    else:
        print(format_baseline_report(tree_report, rule_report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
