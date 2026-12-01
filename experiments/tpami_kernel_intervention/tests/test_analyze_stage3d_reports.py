import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import analyze_stage3d_reports as analysis


def row(**overrides):
    return dict(dict(parameter="scales", index=[0, 1], objective="rgb", status="fail",
                     primary=True, step=5e-5, analytical=2., numerical=2.2,
                     left_slope=2.2, right_slope=2.2, actual_minus=-5e-5, actual_plus=5e-5,
                     absolute_error=0.2, relative_error=0.1,
                     minus_boundary={}, plus_boundary={}), **overrides)


def report(name, *rows, beta=2):
    return {"status": "failed", "cases": [{"case": name, "beta": beta, "comparisons": rows}]}


class AnalysisTests(unittest.TestCase):
    def test_focus_alias_and_reference_scope(self):
        historical = report("nonunit_scale_modifier", row())
        corrected = report("nonunit_scale_modifier", row(), row(index=[0, 2]))
        focused = report("scale_modifier_1.12", row(reference=2., reference_comparison={"close": True}),
                         row(primary=False, step=2e-6, reference=2., reference_comparison={"close": True}))
        focused["cases"][0]["scale_modifier"] = 1.12
        result = analysis.audit(historical, corrected, focused)
        a, b = result["remaining_failures"]
        self.assertTrue(a["evidence"]["reference_agrees_and_reproduces_analytical"])
        self.assertFalse(b["evidence"]["reference_available_for_probe"])
        self.assertEqual(len(a["focused_convergence"]), 1)
        self.assertEqual(result["reference_coverage"][0]["primary_reference_rows"], 1)
        self.assertEqual(result["reference_coverage"][0]["rows_with_reference"], 2)
        self.assertEqual(result["recorded_verdicts"]["corrected"], "failed")

    def test_classification_is_conservative(self):
        key = (2, "fixture", "scales")
        for fixture_row, category in (
            (row(plus_boundary={"alpha_cutoff_flips": 1}), "rasterization boundary effects"),
            (row(actual_plus=0), "confirmed numerical precision limitations"),
            (row(actual_plus=None, plus_boundary=None), "unresolved discrepancies"),
            (row(reference=2.2, reference_comparison={"close": False}), "unresolved discrepancies"),
        ):
            self.assertEqual(analysis.classify(key, fixture_row)[0], category)
        cusp = row(parameter="screen_ndc", status="cusp_fail", analytical=0., left_slope=1., right_slope=-0.9)
        self.assertEqual(analysis.classify((1, "center", "screen_ndc"), cusp)[0], "expected nondifferentiability")

    def test_changed_primary_step_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            files = {"historical": report("center", row(parameter="screen_ndc"), beta=1),
                     "corrected": report("center", row(parameter="screen_ndc", step=1e-4, status="cusp_pass"), beta=1),
                     "focused": report("center", row(parameter="screen_ndc", primary=False), beta=1)}
            command = [sys.executable, analysis.__file__]
            for name, content in files.items():
                path = root / f"{name}.json"
                path.write_text(json.dumps(content), encoding="utf-8")
                command.extend((f"--{name}", str(path)))
            output = root / "audit.json"
            command.extend(("--output", str(output)))
            subprocess.run(command, check=True, capture_output=True)
            result = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(result["historical_failed_primary_transitions"][0]["corrected_counts"],
                             {"changed_primary_step": 1})
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), result)
