"""Write a go/no-go style markdown report from a results JSON. Does not invent metrics."""
from __future__ import annotations

import json
from pathlib import Path


def _fmt(x, nd=3):
    if x is None:
        return "not measured"
    try:
        if x != x:  # NaN
            return "not measured"
    except Exception:
        pass
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def write_report(results, path, prereg_text):
    r = results
    lines = [
        "# Foundation-model sanity check",
        "",
        "Pre-registered reading (fixed before results):",
        "",
        prereg_text.strip(),
        "",
        "## Status",
        "",
        f"- methane foundation metrics: {_status(r.get('methane', {}).get('foundation'))}",
        f"- HAB foundation metrics: {_status(r.get('hab', {}).get('foundation'))}",
        f"- Jetson / SE-2 latency: not measured",
        "",
        "## Methane",
        "",
    ]
    m = r.get("methane", {})
    lines += _methane_table(m)
    lines += ["", "## HAB", ""]
    lines += _hab_table(r.get("hab", {}))
    lines += ["", "## Size and CPU latency", ""]
    lines += _size_table(r.get("efficiency", {}))
    lines += ["", "## Decision", "", r.get("decision", "not measured: foundation models have not been trained on GPU yet."), ""]
    Path(path).write_text("\n".join(lines))
    return path


def _status(block):
    if not block:
        return "not measured"
    if block.get("smoke"):
        return "smoke only (numbers meaningless)"
    return "measured" if block.get("measured") else "not measured"


def _methane_table(m):
    rows = [
        "| model | IoU all @0.5 | IoU seen | IoU unseen | IoU all @val | unseen hit @5% real FA |",
        "|---|---|---|---|---|---|",
    ]
    for name in ("fr_neg", "foundation"):
        b = m.get(name) or {}
        rows.append(
            "| {name} | {a} | {s} | {u} | {v} | {h} |".format(
                name=name,
                a=_fmt(b.get("iou_all_05")),
                s=_fmt(b.get("iou_seen_05")),
                u=_fmt(b.get("iou_unseen_05")),
                v=_fmt(b.get("iou_all_valthr")),
                h=_fmt(b.get("unseen_hit_5fa")),
            )
        )
    return rows


def _hab_table(h):
    rows = [
        "| model | accuracy | AUROC | HAB recall | clear-water FPR |",
        "|---|---|---|---|---|",
    ]
    for name in ("r18ben", "small", "foundation"):
        b = h.get(name) or {}
        t = b.get("test") or b
        rows.append(
            "| {name} | {a} | {u} | {r} | {f} |".format(
                name=name,
                a=_fmt(t.get("accuracy")),
                u=_fmt(t.get("auroc")),
                r=_fmt(t.get("recall_hab")),
                f=_fmt(t.get("fpr_nonHAB")),
            )
        )
    ad = h.get("adelaide") or {}
    rows += ["", "Adelaide coastal / persistence: " + (_fmt(ad) if not ad else json.dumps(ad)[:500])]
    return rows


def _size_table(e):
    rows = ["| model | params | size | CPU latency |", "|---|---|---|---|"]
    if not e:
        rows.append("| foundation | not measured | not measured | not measured |")
        return rows
    for name, b in e.items():
        rows.append(f"| {name} | {_fmt(b.get('params'), 0)} | {_fmt(b.get('bytes'), 0)} | {_fmt(b.get('cpu_ms'))} ms |")
    return rows
