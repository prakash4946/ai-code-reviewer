import json
import unittest

from src.dataset import SNIPPETS
from src.llm_interface import LLMExplainer
from src.reviewer import CodeReviewer, ReviewConfig


def rules(code, **cfg):
    return {f.rule for f in CodeReviewer(ReviewConfig(**cfg)).review(code)}


class TestRules(unittest.TestCase):
    def test_clean_code_has_no_findings(self):
        self.assertEqual(rules('def add(a, b):\n    """Add."""\n    return a + b\n'), set())

    def test_unused_vs_used_import(self):
        self.assertIn("unused-import", rules("import os\n"))
        self.assertNotIn("unused-import",
                         rules('import os\n\n\ndef f():\n    """F."""\n    return os.getcwd()\n'))

    def test_mutable_default_and_bare_except_are_errors(self):
        findings = CodeReviewer().review(
            'def f(x=[]):\n    """F."""\n    try:\n        return x\n    except:\n        return []\n')
        by_rule = {f.rule: f.severity for f in findings}
        self.assertEqual(by_rule["mutable-default-arg"], "error")
        self.assertEqual(by_rule["bare-except"], "error")

    def test_thresholds_are_configurable(self):
        code = 'def f(a, b, c):\n    """F."""\n    return a\n'
        self.assertNotIn("too-many-args", rules(code))
        self.assertIn("too-many-args", rules(code, max_args=2))

    def test_syntax_error_is_a_finding_not_a_crash(self):
        findings = CodeReviewer().review("def broken(:\n")
        self.assertEqual([f.rule for f in findings], ["syntax-error"])

    def test_findings_are_json_serialisable_with_lines(self):
        dicts = CodeReviewer().review_dicts("import os\n\nx = eval('1')\n", "a.py")
        json.dumps(dicts)  # must not raise
        self.assertTrue(all(d["line"] >= 1 and d["filename"] == "a.py" for d in dicts))

    def test_dataset_snippets_all_parse(self):
        for snippet in SNIPPETS:
            found = rules(snippet.code)
            self.assertNotIn("syntax-error", found, snippet.name)

    def test_llm_explainer_refuses_without_client(self):
        finding = CodeReviewer().review("import os\n")[0]
        with self.assertRaises(RuntimeError):
            LLMExplainer().explain(finding, "import os\n")


if __name__ == "__main__":
    unittest.main()
