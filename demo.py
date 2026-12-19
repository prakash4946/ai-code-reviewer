"""Run: python3 demo.py -> per-rule precision/recall, writes results.json.

Scoring unit is a (snippet, rule) pair: a rule counts once per snippet no
matter how many findings of that rule fire, matching how the labels are
written.
"""
import json
from collections import defaultdict
from pathlib import Path

from src.dataset import SNIPPETS
from src.reviewer import CodeReviewer


def main() -> None:
    reviewer = CodeReviewer()
    tp, fp, fn = defaultdict(int), defaultdict(int), defaultdict(int)
    false_positives, false_negatives, example = [], [], None
    for snippet in SNIPPETS:
        findings = reviewer.review(snippet.code, filename=snippet.name + ".py")
        predicted = {f.rule for f in findings}
        for rule in predicted & snippet.expected:
            tp[rule] += 1
        for rule in predicted - snippet.expected:
            fp[rule] += 1
            false_positives.append({"snippet": snippet.name, "rule": rule})
        for rule in snippet.expected - predicted:
            fn[rule] += 1
            false_negatives.append({"snippet": snippet.name, "rule": rule})
        if snippet.name == "multiple_issues":
            example = [f.to_dict() for f in findings]

    rules = sorted(set(tp) | set(fp) | set(fn))
    per_rule = {}
    for rule in rules:
        precision = tp[rule] / (tp[rule] + fp[rule]) if tp[rule] + fp[rule] else 1.0
        recall = tp[rule] / (tp[rule] + fn[rule]) if tp[rule] + fn[rule] else 1.0
        per_rule[rule] = {"tp": tp[rule], "fp": fp[rule], "fn": fn[rule],
                          "precision": round(precision, 4), "recall": round(recall, 4)}
    TP, FP, FN = sum(tp.values()), sum(fp.values()), sum(fn.values())
    precision, recall = TP / (TP + FP), TP / (TP + FN)
    f1 = 2 * precision * recall / (precision + recall)

    results = {
        "data": "labelled synthetic snippets (labels by intent, see src/dataset.py)",
        "n_snippets": len(SNIPPETS), "scoring_unit": "(snippet, rule) pair",
        "overall": {"tp": TP, "fp": FP, "fn": FN,
                    "precision": round(precision, 4), "recall": round(recall, 4),
                    "f1": round(f1, 4)},
        "per_rule": per_rule,
        "false_positives": false_positives, "false_negatives": false_negatives,
        "example_findings_multiple_issues": example,
        "llm_layer": "defined in src/llm_interface.py, not used in this demo",
    }
    Path("results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"{len(SNIPPETS)} snippets | precision={precision:.4f} recall={recall:.4f} F1={f1:.4f} "
          f"(TP={TP} FP={FP} FN={FN})")
    for rule, m in per_rule.items():
        print(f"  {rule:22s} P={m['precision']:.2f} R={m['recall']:.2f} tp={m['tp']} fp={m['fp']} fn={m['fn']}")
    print("false positives:", false_positives)
    print("example findings:", json.dumps(example, indent=2))


if __name__ == "__main__":
    main()
