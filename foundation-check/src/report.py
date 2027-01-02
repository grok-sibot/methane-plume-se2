"""Write a go/no-go style markdown report from results JSON. Does not invent metrics.

The pre-registered reading is copied verbatim and kept separate from measured results.
Decision bars are applied mechanically. A value is 'not measured' only when it is absent.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

FR_NEG = {
    "iou_all_05": 0.521,
    "iou_seen_05": 0.543,
    "iou_unseen_05": 0.435,
    "unseen_hit_5fa": 0.402,
}
R18BEN = {
    "accuracy": 0.874,
    "auroc": 0.938,
    "recall_hab": 0.786,
    "fpr_nonHAB": 0.064,
    "auroc_ci95": [0.9051647409856908, 0.9623881712926702],
}
SMALL = {
    "accuracy": 0.863,
    "auroc": 0.924,
    "recall_hab": 0.821,
    "fpr_nonHAB": 0.113,
}
PUBLISHED_ADELAIDE = {
    "coastal_flag_fraction": "96.5-100% of flagged water tiles (published models)",
    "adelaide_jaccard_23jan_vs_21nov": {"r18ben": 0.695, "small": 0.74},
}

METHANE_HIT_BAR = 0.10
HAB_AUROC_BAR = 0.03
HAB_FPR_HALF = 0.032
FR_NEG_HIT = 0.402
R18_AUROC = 0.938


def _is_missing(x):
    if x is None:
        return True
    try:
        if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
            return True
    except Exception:
        pass
    return False


def _fmt(x, nd=3):
    if _is_missing(x):
        return "not measured"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    if isinstance(x, (list, tuple)) and len(x) == 2:
        return f"{_fmt(x[0], nd)}–{_fmt(x[1], nd)}"
    return str(x)


def _lookup(block, *keys):
    """Read a metric from a flat foundation JSON or a nested {test: ...} block."""
    if not isinstance(block, dict):
        return None
    for key in keys:
        if key in block and not _is_missing(block[key]):
            return block[key]
    test = block.get("test")
    if isinstance(test, dict):
        for key in keys:
            if key in test and not _is_missing(test[key]):
                return test[key]
    return None


def _as_ci(x):
    if isinstance(x, (list, tuple)) and len(x) == 2 and not any(_is_missing(v) for v in x):
        return [float(x[0]), float(x[1])]
    return None


def _ci(block, key):
    if not isinstance(block, dict):
        return None
    candidates = [
        block.get(f"{key}_ci"),
        block.get(f"{key}_ci95"),
        (block.get("ci95") or {}).get(key) if isinstance(block.get("ci95"), dict) else None,
        (block.get("test_ci95") or {}).get(key) if isinstance(block.get("test_ci95"), dict) else None,
        ((block.get("test") or {}).get("ci95") or {}).get(key) if isinstance(block.get("test"), dict) else None,
        (block.get("test") or {}).get(f"{key}_ci95") if isinstance(block.get("test"), dict) else None,
    ]
    for c in candidates:
        got = _as_ci(c)
        if got:
            return got
    return None


def _measured_block(block):
    if not isinstance(block, dict) or not block:
        return False
    if block.get("smoke"):
        return False
    keys = (
        "iou_all_05",
        "iou_all_val",
        "unseen_hit_5fa",
        "accuracy",
        "auroc",
        "params",
    )
    if any(_lookup(block, k) is not None for k in keys):
        return True
    test = block.get("test")
    return isinstance(test, dict) and any(not _is_missing(test.get(k)) for k in ("accuracy", "auroc"))


def _status(block):
    if not isinstance(block, dict) or not block:
        return "not measured"
    if block.get("smoke"):
        return "smoke only (numbers meaningless)"
    return "measured" if _measured_block(block) else "not measured"


def _cis_overlap(a, b):
    if not a or not b or len(a) != 2 or len(b) != 2:
        return None
    if any(_is_missing(x) for x in list(a) + list(b)):
        return None
    return not (a[1] < b[0] or b[1] < a[0])


def methane_decision(foundation):
    hit = _lookup(foundation or {}, "unseen_hit_5fa")
    if _is_missing(hit):
        return {
            "measured": False,
            "materially_better": None,
            "text": "not measured: unseen_hit_5fa is absent.",
        }
    delta = float(hit) - FR_NEG_HIT
    better = delta >= METHANE_HIT_BAR
    verdict = "materially better" if better else "NOT materially better"
    text = (
        f"Methane: {verdict}. unseen_hit_5fa {_fmt(hit)} vs fr_neg {FR_NEG_HIT:.3f} "
        f"(delta {_fmt(delta)}; bar is delta >= {METHANE_HIT_BAR:.2f})."
    )
    seen = _lookup(foundation, "iou_seen_05")
    unseen = _lookup(foundation, "iou_unseen_05")
    if not _is_missing(seen) and not _is_missing(unseen):
        gap = float(seen) - float(unseen)
        persists = float(unseen) < float(seen)
        text += (
            f" Unseen-site IoU gap at 0.5: {_fmt(gap)} "
            f"(seen {_fmt(seen)}, unseen {_fmt(unseen)}); "
            f"gap {'persists' if persists else 'does not persist'}."
        )
    return {"measured": True, "materially_better": better, "delta": delta, "text": text}


def hab_decision(foundation, baseline=None):
    baseline = baseline or R18BEN
    auroc = _lookup(foundation or {}, "auroc")
    fpr = _lookup(foundation or {}, "fpr_nonHAB")
    if _is_missing(auroc) and _is_missing(fpr):
        return {
            "measured": False,
            "materially_better": None,
            "text": "not measured: HAB AUROC and clear-water FPR are absent.",
        }
    reasons = []
    auroc_ok = False
    fpr_ok = False
    if not _is_missing(auroc):
        gain = float(auroc) - float(baseline.get("auroc", R18_AUROC))
        fm_ci = _ci(foundation, "auroc")
        base_ci = baseline.get("auroc_ci95") or _ci(baseline, "auroc")
        overlap = _cis_overlap(fm_ci, base_ci)
        if gain >= HAB_AUROC_BAR and overlap is False:
            auroc_ok = True
            reasons.append(
                f"AUROC gain {_fmt(gain)} >= {HAB_AUROC_BAR:.2f} with non-overlapping CIs"
            )
        elif gain >= HAB_AUROC_BAR and overlap is None:
            reasons.append(
                f"AUROC gain {_fmt(gain)} >= {HAB_AUROC_BAR:.2f} but CIs are not measured, so the AUROC bar is not met"
            )
        elif gain >= HAB_AUROC_BAR and overlap is True:
            reasons.append(
                f"AUROC gain {_fmt(gain)} >= {HAB_AUROC_BAR:.2f} but the 95% CIs overlap"
            )
        else:
            reasons.append(f"AUROC gain {_fmt(gain)} < {HAB_AUROC_BAR:.2f}")
    else:
        reasons.append("AUROC not measured")
    if not _is_missing(fpr):
        fpr_ok = float(fpr) <= HAB_FPR_HALF
        reasons.append(
            f"clear-water FPR {_fmt(fpr)} {'<=' if fpr_ok else '>'} {HAB_FPR_HALF:.3f}"
        )
    else:
        reasons.append("clear-water FPR not measured")
    better = bool(auroc_ok or fpr_ok)
    verdict = "materially better" if better else "NOT materially better"
    return {
        "measured": True,
        "materially_better": better,
        "text": f"HAB: {verdict}. " + "; ".join(reasons) + ".",
    }


def write_report(results, path, prereg_text):
    r = results or {}
    methane = r.get("methane") or {}
    hab = r.get("hab") or {}
    fm_m = methane.get("foundation") or {}
    fm_h = hab.get("foundation") or {}
    lines = [
        "# Foundation-model sanity check",
        "",
        "## Pre-registered reading (fixed text, written before results)",
        "",
        prereg_text.strip(),
        "",
        "## Status",
        "",
        f"- methane foundation metrics: {_status(fm_m)}",
        f"- HAB foundation metrics: {_status(fm_h)}",
        f"- Adelaide foundation-model flags: {_status(hab.get('adelaide') or {})}",
        "- Jetson / SE-2 latency: not measured",
        "",
        "## Methane",
        "",
    ]
    lines += _methane_table(methane)
    lines += ["", "## HAB", ""]
    lines += _hab_table(hab)
    lines += ["", "## Size and CPU latency", ""]
    lines += _size_table(r.get("efficiency") or {}, fm_m, fm_h)
    lines += ["", "## Decision", ""]
    decisions = []
    if fm_m:
        decisions.append(methane_decision(fm_m)["text"])
    if fm_h:
        decisions.append(hab_decision(fm_h, hab.get("r18ben") or R18BEN)["text"])
    if not decisions:
        decisions.append("not measured: no foundation-model results JSON was provided.")
    lines += decisions
    lines.append("")
    Path(path).write_text("\n".join(lines))
    return path


def _methane_table(m):
    rows = [
        "| model | IoU all @0.5 | IoU seen @0.5 | IoU unseen @0.5 | IoU all @val | IoU seen @val | IoU unseen @val | unseen hit @5% real FA | all hit @5% real FA |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    fr = dict(FR_NEG)
    fr.update(m.get("fr_neg") or {})
    blocks = [("fr_neg", fr), ("foundation", m.get("foundation") or {})]
    for name, b in blocks:
        rows.append(
            "| {name} | {a} | {s} | {u} | {av} | {sv} | {uv} | {h} | {ha} |".format(
                name=name,
                a=_fmt(_lookup(b, "iou_all_05")),
                s=_fmt(_lookup(b, "iou_seen_05")),
                u=_fmt(_lookup(b, "iou_unseen_05")),
                av=_fmt(_lookup(b, "iou_all_val", "iou_all_valthr")),
                sv=_fmt(_lookup(b, "iou_seen_val", "iou_seen_valthr")),
                uv=_fmt(_lookup(b, "iou_unseen_val", "iou_unseen_valthr")),
                h=_fmt(_lookup(b, "unseen_hit_5fa")),
                ha=_fmt(_lookup(b, "all_hit_5fa")),
            )
        )
    fm = m.get("foundation") or {}
    ci_bits = []
    for key in ("iou_all_05", "iou_seen_05", "iou_unseen_05", "unseen_hit_5fa", "all_hit_5fa"):
        ci = fm.get(f"{key}_ci") or (fm.get("ci95") or {}).get(key)
        if ci:
            ci_bits.append(f"{key} CI {_fmt(ci)}")
    if ci_bits:
        rows += ["", "Foundation site-grouped bootstrap CIs: " + "; ".join(ci_bits)]
    elif fm and not fm.get("smoke"):
        rows += ["", "Foundation bootstrap CIs: not measured"]
    return rows


def _hab_row(name, block, defaults=None):
    b = dict(defaults or {})
    if isinstance(block, dict):
        if isinstance(block.get("test"), dict):
            b.update(block["test"])
        b.update({k: v for k, v in block.items() if k != "test"})
    return "| {name} | {a} | {u} | {r} | {f} | {ci} |".format(
        name=name,
        a=_fmt(_lookup(b, "accuracy")),
        u=_fmt(_lookup(b, "auroc")),
        r=_fmt(_lookup(b, "recall_hab")),
        f=_fmt(_lookup(b, "fpr_nonHAB")),
        ci=_fmt(_ci(block if isinstance(block, dict) else b, "auroc") or b.get("auroc_ci95")),
    )


def _hab_table(h):
    rows = [
        "| model | accuracy | AUROC | HAB recall | clear-water FPR | AUROC 95% CI |",
        "|---|---|---|---|---|---|",
        _hab_row("r18ben", h.get("r18ben"), R18BEN),
        _hab_row("small", h.get("small"), SMALL),
        _hab_row("foundation", h.get("foundation") or {}),
    ]
    ad = h.get("adelaide") or {}
    rows += ["", "### Adelaide coastal fraction and persistence", ""]
    rows.append(
        "Published comparison: flagged water tiles were 96.5–100% coastal; "
        "Adelaide 23 Jan vs 21 Nov Jaccard 0.695 (ResNet-18) and 0.74 (small CNN)."
    )
    if not ad:
        rows.append("Foundation-model Adelaide metrics: not measured")
        return rows
    if ad.get("smoke"):
        rows.append("Adelaide foundation-model run: smoke only (scene download skipped; scoring path checked on a synthetic tile)")
    coastal = ad.get("coastal") or ad.get("frac_flagged_coastal")
    if isinstance(coastal, list) and coastal:
        rows += ["", "| scene | flagged | flagged coastal | fraction coastal |", "|---|---|---|---|"]
        fracs = []
        for row in coastal:
            frac = row.get("frac_flagged_coastal")
            if not _is_missing(frac):
                fracs.append(float(frac))
            rows.append(
                f"| {row.get('scene', '')} | {row.get('flagged', 'not measured')} | "
                f"{row.get('flagged_coastal', 'not measured')} | {_fmt(frac)} |"
            )
        if fracs:
            rows.append(
                f"Foundation coastal-flag fraction range: {_fmt(min(fracs))}–{_fmt(max(fracs))}."
            )
    jac = ad.get("jaccard") or ad.get("persistence")
    if isinstance(jac, list) and jac:
        rows += ["", "| date a | date b | Jaccard |", "|---|---|---|"]
        for row in jac:
            rows.append(f"| {row.get('a', '')} | {row.get('b', '')} | {_fmt(row.get('jaccard'))} |")
    skipped = ad.get("skipped_scenes") or []
    if skipped:
        rows.append("Skipped scenes: " + ", ".join(skipped))
    return rows


def _size_table(efficiency, fm_m, fm_h):
    rows = ["| model | params | trainable | size | CPU latency |", "|---|---|---|---|---|"]
    filled = dict(efficiency)
    if fm_m and "methane_foundation" not in filled:
        filled["methane_foundation"] = {
            "params": fm_m.get("params"),
            "trainable": fm_m.get("trainable"),
            "bytes": fm_m.get("bytes") or fm_m.get("checkpoint_bytes"),
            "cpu_ms": fm_m.get("cpu_ms"),
        }
    if fm_h and "hab_foundation" not in filled:
        filled["hab_foundation"] = {
            "params": fm_h.get("params"),
            "trainable": fm_h.get("trainable"),
            "bytes": fm_h.get("bytes") or fm_h.get("checkpoint_bytes"),
            "cpu_ms": fm_h.get("cpu_ms"),
        }
    if not filled:
        rows.append("| foundation | not measured | not measured | not measured | not measured |")
        return rows
    for name, b in filled.items():
        rows.append(
            f"| {name} | {_fmt(b.get('params'), 0)} | {_fmt(b.get('trainable'), 0)} | "
            f"{_fmt(b.get('bytes'), 0)} | {_fmt(b.get('cpu_ms'))} |"
        )
    rows.append("")
    rows.append("Jetson Orin NX latency: not measured.")
    return rows


def load_json(path):
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text())
