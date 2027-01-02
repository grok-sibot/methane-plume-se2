"""Report generation from Simon's methane JSON and HAB baseline rows."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

from report import hab_decision, methane_decision, write_report  # noqa: E402
import make_report  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "simon_results_methane.json"
PREREG = Path(ROOT) / "preregistered" / "reading.md"


class ReportTests(unittest.TestCase):
    def test_simon_methane_not_materially_better(self):
        data = json.loads(FIXTURE.read_text())
        dec = methane_decision(data)
        self.assertTrue(dec["measured"])
        self.assertFalse(dec["materially_better"])
        self.assertIn("NOT materially better", dec["text"])
        self.assertAlmostEqual(data["unseen_hit_5fa"], 0.3107569721115538)

    def test_report_fills_val_iou_and_decision(self):
        data = json.loads(FIXTURE.read_text())
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "report_methane.md"
            write_report(make_report.bundle(methane=data), path, PREREG.read_text())
            text = path.read_text()
        self.assertIn("## Pre-registered reading (fixed text, written before results)", text)
        self.assertIn("## Status", text)
        self.assertIn("methane foundation metrics: measured", text)
        self.assertIn("0.448", text)  # iou_all_val
        self.assertIn("0.311", text)  # unseen hit rounded
        self.assertIn("NOT materially better", text)
        self.assertNotIn("IoU all @val | unseen hit", text)  # header includes val columns separately
        # val IoU must not be reported as missing for the foundation row
        foundation_row = [ln for ln in text.splitlines() if ln.startswith("| foundation |")][0]
        self.assertNotIn("not measured", foundation_row)
        self.assertIn("311228674", text)

    def test_hab_baselines_are_filled(self):
        hab = {
            "threshold_from_val": 0.5,
            "test": {"accuracy": 0.8, "auroc": 0.9, "recall_hab": 0.7, "fpr_nonHAB": 0.1},
            "test_ci95": {"auroc": [0.85, 0.93]},
            "params": 10,
        }
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "report_hab.md"
            write_report(make_report.bundle(hab=hab), path, PREREG.read_text())
            text = path.read_text()
        r18 = [ln for ln in text.splitlines() if ln.startswith("| r18ben |")][0]
        small = [ln for ln in text.splitlines() if ln.startswith("| small |")][0]
        self.assertIn("0.874", r18)
        self.assertIn("0.938", r18)
        self.assertIn("0.863", small)
        self.assertIn("0.905", r18)  # published AUROC CI low end
        self.assertNotIn("not measured", r18.split("|")[1:5].__repr__())
        for cell in small.split("|")[2:6]:
            self.assertNotIn("not measured", cell)
        dec = hab_decision(hab)
        self.assertTrue(dec["measured"])
        self.assertFalse(dec["materially_better"])

    def test_cli_writes_reports(self):
        with tempfile.TemporaryDirectory() as d:
            rc = make_report.main(["--methane", str(FIXTURE), "--out-dir", d, "--prereg", str(PREREG)])
            self.assertEqual(rc, 0)
            text = Path(d, "report_methane.md").read_text()
            self.assertIn("NOT materially better", text)
            self.assertTrue(Path(d, "report.md").exists())


if __name__ == "__main__":
    unittest.main()
