#!/usr/bin/env python3
"""Regenerate markdown reports from results JSON files. Does not train or invent metrics.

    python foundation-check/make_report.py --methane results_methane.json --out-dir .
    python foundation-check/make_report.py --hab results_hab.json --adelaide results_hab_adelaide.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from report import (  # noqa: E402
    FR_NEG,
    R18BEN,
    SMALL,
    load_json,
    methane_decision,
    write_report,
)

PREREG = HERE / "preregistered" / "reading.md"


def bundle(methane=None, hab=None, adelaide=None):
    results = {"methane": {}, "hab": {}, "efficiency": {}}
    if methane:
        results["methane"] = {"foundation": methane, "fr_neg": dict(FR_NEG)}
        results["efficiency"]["methane_foundation"] = {
            "params": methane.get("params"),
            "trainable": methane.get("trainable"),
            "bytes": methane.get("bytes") or methane.get("checkpoint_bytes"),
            "cpu_ms": methane.get("cpu_ms"),
        }
    if hab:
        results["hab"] = {
            "foundation": hab,
            "r18ben": {"test": dict(R18BEN), "test_ci95": {"auroc": R18BEN["auroc_ci95"]}},
            "small": {"test": dict(SMALL)},
        }
        results["efficiency"]["hab_foundation"] = {
            "params": hab.get("params"),
            "trainable": hab.get("trainable"),
            "bytes": hab.get("bytes") or hab.get("checkpoint_bytes"),
            "cpu_ms": hab.get("cpu_ms"),
        }
    if adelaide:
        results.setdefault("hab", {})
        results["hab"]["adelaide"] = adelaide
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--methane", help="results_methane.json")
    p.add_argument("--hab", help="results_hab.json")
    p.add_argument("--adelaide", help="results_hab_adelaide.json")
    p.add_argument("--prereg", default=str(PREREG))
    p.add_argument("--out-dir", default=".")
    a = p.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prereg = Path(a.prereg).read_text()
    methane = load_json(a.methane)
    hab = load_json(a.hab)
    adelaide = load_json(a.adelaide)
    written = []
    if methane:
        path = write_report(bundle(methane=methane), out / "report_methane.md", prereg)
        written.append(path)
        dec = methane_decision(methane)
        print(dec["text"])
    if hab or adelaide:
        path = write_report(bundle(hab=hab, adelaide=adelaide), out / "report_hab.md", prereg)
        written.append(path)
    if methane or hab or adelaide:
        path = write_report(bundle(methane=methane, hab=hab, adelaide=adelaide), out / "report.md", prereg)
        written.append(path)
    if not written:
        raise SystemExit("provide --methane and/or --hab / --adelaide")
    for path in written:
        print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
