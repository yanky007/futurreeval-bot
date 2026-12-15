"""Replay the aggregation step on logged member forecasts, offline and free.

    uv run python scripts/replay.py "path/to/tournament logs"

For each log: rebuild the members' forecasts, aggregate them with the current code, and compare
with what was submitted. A change to aggregation should move only the questions it was meant to
move; everything else should reproduce. Logs from before Release 1 lack question_meta, so bounds,
open bounds and cdf_size are read off the submitted CDF (all linear-scale so far).
"""
import glob
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bot import config as cfg  # noqa: E402
from bot.postprocess import aggregate_binary, find_lumps, hybrid_quantile_average, parse_stated_probabilities  # noqa: E402

NUMERIC = {"NumericQuestion", "DiscreteQuestion", "DateQuestion"}


def numeric_question(rec: dict) -> SimpleNamespace:
    meta, f = rec.get("question_meta", {}), rec["forecast"]
    # Date member values and submitted grids are in epoch seconds. Metadata may be ISO dates.
    if rec["type"] == "DateQuestion":
        meta = {**meta, "lower_bound": f[0]["v"], "upper_bound": f[-1]["v"]}
    return SimpleNamespace(
        lower_bound=meta.get("lower_bound", f[0]["v"]), upper_bound=meta.get("upper_bound", f[-1]["v"]),
        open_lower_bound=meta.get("open_lower_bound", f[0]["p"] > 0),
        open_upper_bound=meta.get("open_upper_bound", f[-1]["p"] < 1),
        zero_point=meta.get("zero_point"), cdf_size=meta.get("cdf_size", len(f)),
        is_discrete=rec["type"] == "DiscreteQuestion")


def submitted_cdf(dist) -> np.ndarray:
    return np.array([x.percentile for x in dist.get_cdf()])


def replay(rec: dict) -> dict | None:
    ok = [m for m in rec.get("members", []) if m.get("ok")]
    if not ok or "forecast" not in rec:
        return None
    if rec["type"] == "BinaryQuestion":
        new = aggregate_binary([m["value"] for m in ok], len({m["model"] for m in ok}))
        return {"old": rec["forecast"], "new": new, "diff": abs(new - rec["forecast"]), "trigger": False}
    if rec["type"] == "MultipleChoiceQuestion":
        def options(value):
            return {o["option_name"]: o["probability"] for o in value["predicted_options"]}

        old = options(rec["forecast"])
        members = [options(m["value"]) for m in ok]
        if any(m.keys() != old.keys() for m in members):
            raise ValueError(f"Option mismatch on {rec['post_id']}")
        new = {name: sum(m[name] for m in members) / len(members) for name in old}
        return {"old": old, "new": new, "diff": max(abs(new[k] - old[k]) for k in old), "trigger": False}
    if rec["type"] in NUMERIC:
        from forecasting_tools import NumericDistribution, Percentile
        q = numeric_question(rec)
        dists = [NumericDistribution.from_question(
            [Percentile(percentile=x["p"], value=x["v"]) for x in m["value"]], q) for m in ok]
        lumps = find_lumps(dists, q)
        new = submitted_cdf(hybrid_quantile_average(dists, q, cfg.LOGODDS_CELL_BOUNDS))
        old = np.array([x["p"] for x in rec["forecast"]])
        k = int(np.argmax(np.abs(new - old)))
        return {"old": old, "new": new, "diff": float(np.abs(new - old).max()), "trigger": bool(lumps),
                "lumps": lumps, "at": rec["forecast"][k]["v"],
                "first_bin_old": float(old[1] - old[0]), "first_bin_new": float(new[1] - new[0])}
    return None


def boundary_audit(rec: dict, result: dict) -> list[str]:
    """Contrast explicit member probabilities with standardized tails or discrete edge bins.
    A continuous edge bin includes nearby values and cannot measure an exact atom.
    """
    if rec["type"] not in NUMERIC:
        return []
    members = [parse_stated_probabilities(m.get("reasoning") or "") for m in rec["members"] if m.get("ok")]
    q = numeric_question(rec)
    checks = []
    if q.open_lower_bound:
        checks.append(("below", lambda c: c[0]))
    elif q.is_discrete:
        checks.append(("at_lower", lambda c: c[1] - c[0]))
    if q.open_upper_bound:
        checks.append(("above", lambda c: 1 - c[-1]))
    elif q.is_discrete:
        checks.append(("at_upper", lambda c: c[-1] - c[-2]))
    lines = []
    for name, mass in checks:
        if any(name in m for m in members):
            values = ", ".join(f"{m[name]:.2%}" if name in m else "?" for m in members)
            lines.append(f"{name} stated [{values}]  logged {mass(result['old']):.2%}  replay {mass(result['new']):.2%}")
    return lines


def main(folder: str) -> None:
    for path in sorted(glob.glob(str(Path(folder) / "**" / "*.json"), recursive=True)):
        rec = json.loads(Path(path).read_text())
        r = replay(rec) if "type" in rec else None
        if r is None:
            continue
        flag = "CHANGED" if r["diff"] > 1e-9 else "same"
        line = f"{rec['post_id']:>6} {rec['type']:<17} max |delta| {r['diff']:.4f}  {flag}"
        if r.get("lumps"):
            line += (f"  lumps {[(round(a, 4), round(b, 4)) for a, b in r['lumps']]}"
                     f"  first bin {r['first_bin_old']:.3f} -> {r['first_bin_new']:.3f}")
        print(line)
        for detail in boundary_audit(rec, r):
            print("    " + detail)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "logs")
