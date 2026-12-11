"""Pure functions for cleaning model outputs. Unit-tested in tests/."""
import re

import numpy as np
from forecasting_tools import PredictedOption, PredictedOptionList


def clip(p: float, bounds: tuple[float, float]) -> float:
    lo, hi = bounds
    return float(min(hi, max(lo, p)))


def logodds_mean(ps: list[float], bounds: tuple[float, float]) -> float:
    """Geometric mean of odds: average the log-odds, map back to a probability.
    Each p is first bounded so 0 and 1 have finite log-odds."""
    if not ps:
        raise ValueError("No probabilities to aggregate")
    x = np.clip(np.asarray(ps, dtype=float), *bounds)
    z = np.mean(np.log(x) - np.log1p(-x))
    return float(1.0 / (1.0 + np.exp(-z)))


def aggregate_binary(ps: list[float], n_model_families: int) -> float:
    """The submitted binary forecast: mean of log-odds of the raw cells, then the final clip
    (wider when only one model family succeeded). Shared by the bot and scripts/replay.py."""
    from bot import config as cfg

    agg = logodds_mean(ps, cfg.LOGODDS_CELL_BOUNDS)
    bounds = cfg.FINAL_CLIP if n_model_families >= 2 else cfg.FINAL_CLIP_ONE_MODEL
    return clip(agg, bounds)


def geometric_mc(preds, options: list[str], floor: float):
    """Multiple choice pooled like binary (MC_GEOMETRIC): the normalized geometric mean of the
    members' probabilities. With two options this is exactly the binary rule."""
    logs = np.array([[np.log(max(o.probability, floor)) for o in p.predicted_options] for p in preds])
    w = np.exp(logs.mean(axis=0))
    w = w / w.sum()
    names = [o.option_name for o in preds[0].predicted_options]
    return PredictedOptionList(predicted_options=[
        PredictedOption(option_name=n, probability=float(x)) for n, x in zip(names, w)])


def _norm(s: str) -> str:
    # Case and whitespace only. Symbols like -, <, >, %, $ change meaning and are kept.
    return " ".join(s.casefold().split()).rstrip(".")


def canonicalize_options(
    pred: PredictedOptionList, options: list[str], floor: float
) -> PredictedOptionList:
    """Map parsed option names onto the question's exact names (exact match, then
    case/whitespace-insensitive match), add missing options, smooth with a small
    floor, renormalize. Raises on anything ambiguous instead of guessing."""
    lookup: dict[str, str] = {}
    for o in options:
        if _norm(o) in lookup:
            raise ValueError(f"Options collide after normalization: {o!r}")
        lookup[_norm(o)] = o
    probs = {o: 0.0 for o in options}
    for po in pred.predicted_options:
        name = po.option_name if po.option_name in probs else lookup.get(_norm(po.option_name))
        if name is None:
            raise ValueError(f"Can't match option {po.option_name!r} to {options}")
        probs[name] += po.probability
    vals = np.maximum(np.array([probs[o] for o in options], dtype=float), floor)
    vals = vals / vals.sum()  # smoothing: entries end up near (not exactly at) the floor
    return PredictedOptionList(
        predicted_options=[
            PredictedOption(option_name=o, probability=float(p)) for o, p in zip(options, vals)
        ]
    )


# ---- numeric/date: pin the CDF to the probabilities the model states in words ----
# The library builds the CDF by straight-line interpolation between declared percentiles and
# the question's bounds. That misplaces mass in two ways: before the first percentile it draws
# a line back to the lower bound (for dates often years in the past), and a coarse percentile
# grid can't say "12% before the upper bound". So the prompt asks the model for the cumulative
# probability at those points directly, and we add them as exact CDF points ("anchors").

_STATED_RE = re.compile(
    r"Probability\s+(below the lower bound|above the upper bound|before today|of exactly the lower bound|of exactly the upper bound)\s*:\s*([0-9]*\.?[0-9]+)\s*%",
    re.IGNORECASE,
)
_STATED_KEYS = {
    "below the lower bound": "below",
    "above the upper bound": "above",
    "before today": "past",
    "of exactly the lower bound": "at_lower",   # POINT_MASS_QUESTION (bot/features.py)
    "of exactly the upper bound": "at_upper",
}
ANCHOR_EPS = 1e-3  # keep anchors off exactly 0/1
MIN_GAP = 1e-4  # library requires adjacent percentiles >= 5e-05 apart


def parse_stated_probabilities(text: str) -> dict[str, float]:
    """Read 'Probability below the lower bound / above the upper bound / before today: X%'
    lines. The last occurrence wins (the final answer comes last). Values are fractions."""
    out: dict[str, float] = {}
    for m in _STATED_RE.finditer(text or ""):
        out[_STATED_KEYS[m.group(1).lower()]] = min(1.0, float(m.group(2)) / 100)
    return out


def pin_percentiles(
    points: list[tuple[float, float]],
    anchors: list[tuple[float, float]],
    *,
    lower: float,
    upper: float,
    open_lower: bool,
    open_upper: bool,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]], list[tuple[float, float]]]:
    """Merge model percentiles `points` [(p, value)] with `anchors` [(cumulative p, value)].
    Anchors win. Model points beyond an open bound that has an anchor are dropped (expected:
    the anchor already says how much mass lies beyond it), as are model points that contradict
    an anchor (a real inconsistency in the model's answer).
    Returns (kept, beyond, contradicting), each as (p, value) sorted by value."""
    anchors = sorted(anchors, key=lambda a: a[1])
    fixed: list[tuple[float, float]] = []
    for p, v in anchors:  # clamp, and force the anchors themselves to increase
        p = min(1 - ANCHOR_EPS, max(ANCHOR_EPS, p))
        if fixed and p < fixed[-1][0] + MIN_GAP:
            p = fixed[-1][0] + MIN_GAP
        fixed.append((p, v))
    anchor_values = {v for _, v in fixed}
    has_upper_anchor = open_upper and upper in anchor_values
    has_lower_anchor = open_lower and lower in anchor_values

    kept, beyond, contradicting = list(fixed), [], []
    for p, v in points:
        if (has_upper_anchor and v >= upper) or (has_lower_anchor and v <= lower):
            beyond.append((p, v))
        elif any(
            (av <= v and p < ap + MIN_GAP) or (av >= v and p > ap - MIN_GAP) for ap, av in fixed
        ):
            contradicting.append((p, v))
        else:
            kept.append((p, v))
    by_value = lambda x: (x[1], x[0])  # noqa: E731
    return sorted(kept, key=by_value), sorted(beyond, key=by_value), sorted(contradicting, key=by_value)


def to_jsonable(value):
    """Compact, JSON-safe view of any prediction type, for the logs."""
    if isinstance(value, (int, float)):
        return float(value)
    if hasattr(value, "declared_percentiles"):
        return [{"p": x.percentile, "v": x.value} for x in value.declared_percentiles]
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return str(value)


# ---- numeric/date aggregation: pooled tails + quantile averaging inside the range ----
LUMP_MIN_SPAN = 0.05      # a member stacking >= 5% of its declared percentiles at one value/bin
LUMP_CONT_WIDTH = 1e-3    # on a continuous question, "one value" = within this much cdf location
DISCRETE_MAX_CDF = 201    # cdf_size below this = discrete question with bins of width 1/(cdf_size-1)


def find_lumps(dists, question=None) -> list[tuple[float, float]]:
    """Windows in cdf location where at least one member declares a point mass: several
    declared percentiles in one bin (discrete) or within LUMP_CONT_WIDTH (continuous), spanning
    at least LUMP_MIN_SPAN of probability. Overlapping windows are merged."""
    ref = dists[0]
    cdf_size = getattr(question, "cdf_size", None) or getattr(ref, "cdf_size", None) or DISCRETE_MAX_CDF
    discrete = (type(question).__name__ == "DiscreteQuestion" or getattr(question, "is_discrete", False)
                or cdf_size < DISCRETE_MAX_CDF)
    width = 1.0 / (cdf_size - 1)
    windows = []
    for d in dists:
        pts = sorted((float(ref._nominal_location_to_cdf_location(x.value)), float(x.percentile))
                     for x in d.declared_percentiles)
        if discrete:
            groups: dict[int, list[float]] = {}
            for t, p in pts:
                k = min(int(np.floor(t / width + 1e-9)), cdf_size - 2)
                groups.setdefault(max(k, 0), []).append(p)
            windows += [(k * width, (k + 1) * width) for k, ps in groups.items()
                        if len(ps) >= 2 and max(ps) - min(ps) >= LUMP_MIN_SPAN]
        else:
            i = 0
            while i < len(pts):
                j = i
                while j + 1 < len(pts) and pts[j + 1][0] - pts[i][0] <= LUMP_CONT_WIDTH:
                    j += 1
                if j > i and pts[j][1] - pts[i][1] >= LUMP_MIN_SPAN:
                    mid = (pts[i][0] + pts[j][0]) / 2
                    windows.append((max(0.0, mid - LUMP_CONT_WIDTH), min(1.0, mid + LUMP_CONT_WIDTH)))
                i = j + 1
    merged: list[list[float]] = []
    for lo, hi in sorted(windows):
        if merged and lo <= merged[-1][1] + 1e-12:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return [(lo, hi) for lo, hi in merged]


def hybrid_quantile_average(dists, question, tail_bounds, n_grid: int = 2001):
    """Aggregate member NumericDistributions (see _hybrid_core).

    Point masses get the same treatment as the open-bound tails: when any member declares one
    (find_lumps), each member's mass in that window is pooled by mean of log-odds and the rest of
    the distribution is quantile-averaged. Quantile averaging alone shrinks a lump toward its
    smallest member (snow question 46275: 15% submitted, ~22% pooled). With no lump the result
    is exactly _hybrid_core's."""
    lumps = find_lumps(dists, question)
    if not lumps:
        return _hybrid_core(dists, question, tail_bounds, n_grid)
    return _hybrid_with_lumps(dists, question, tail_bounds, lumps, n_grid)


def _hybrid_with_lumps(dists, question, tail_bounds, lumps, n_grid: int = 2001):
    from forecasting_tools import NumericDistribution, Percentile

    ref = dists[0]
    edges = sorted({e for w in lumps for e in w})
    t = np.unique(np.concatenate([np.linspace(0.0, 1.0, n_grid), edges]))
    F = np.array([[d._get_cdf_at(x) for x in t] for d in dists], dtype=float)
    F = np.clip(np.maximum.accumulate(F, axis=1), 0.0, 1.0)

    a_bar = logodds_mean(list(F[:, 0]), tail_bounds) if ref.open_lower_bound else 0.0
    b_bar = logodds_mean(list(1.0 - F[:, -1]), tail_bounds) if ref.open_upper_bound else 0.0
    idx = [(int(np.searchsorted(t, lo)), int(np.searchsorted(t, hi))) for lo, hi in lumps]
    lump_mass = [logodds_mean(list(F[:, j] - F[:, i]), tail_bounds) for i, j in idx]
    total = a_bar + b_bar + sum(lump_mass)
    if total > 0.99:
        s = 0.99 / total
        a_bar, b_bar, lump_mass = a_bar * s, b_bar * s, [m * s for m in lump_mass]
    rest = 1.0 - a_bar - b_bar - sum(lump_mass)

    # Each member with its lump-window increments removed: flat across the windows.
    inside = np.zeros_like(t, dtype=bool)
    for i, j in idx:
        inside[i + 1: j + 1] = True
    dF = np.diff(F, axis=1)
    dF[:, inside[1:]] = 0.0
    R = np.concatenate([np.zeros((len(dists), 1)), np.cumsum(dF, axis=1)], axis=1)
    mass = R[:, -1]
    keep = mass > 1e-6
    if not keep.any():  # every member is all lump: the windows carry the whole range
        rest_cdf = np.zeros_like(t)
    else:
        G = R[keep] / mass[keep, None]
        G = (G + 1e-9 * t) / (1.0 + 1e-9)
        u = np.linspace(0.0, 1.0, 4001)
        q_bar = np.mean([np.interp(u, g, t) for g in G], axis=0)
        rest_cdf = np.interp(t, q_bar, u)

    H = a_bar + rest * rest_cdf
    for (lo, hi), m in zip(lumps, lump_mass):
        H = H + m * np.clip((t - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
    H = np.maximum.accumulate(H)

    lo_p, hi_p = float(H[0]), float(H[-1])
    n = int(min(99, (hi_p - lo_p) / 1e-4 - 1))
    if n < 2:
        raise ValueError(f"Too little in-range mass to aggregate ({hi_p - lo_p:.2e})")
    ps = lo_p + (hi_p - lo_p) * np.arange(1, n + 1) / (n + 1)
    Hs = H + 1e-12 * np.arange(len(H))  # strictly increasing for inversion
    ts = np.interp(ps, Hs, t)
    declared: list[tuple[float, float]] = []
    if ref.open_lower_bound and a_bar > 0:
        declared.append((a_bar, ref.lower_bound))
    declared += [(float(p), ref._cdf_location_to_nominal_location(float(x))) for p, x in zip(ps, ts)]
    if ref.open_upper_bound and b_bar > 0:
        declared.append((1.0 - b_bar, ref.upper_bound))
    declared = _collapse_at_closed_bounds(declared, ref)
    percentiles = [Percentile(percentile=float(p), value=float(v)) for p, v in declared]
    return NumericDistribution.from_question(percentiles, question)


def _collapse_at_closed_bounds(declared: list[tuple[float, float]], ref) -> list[tuple[float, float]]:
    """The library moves every declared value within 1% of the range of a CLOSED bound onto
    bound +/- that 1% and then reads the first such point, so many points packed there (a lump at
    the bound) collapse to the smallest percentile. Keep only the point that carries the mass:
    the last one near a closed lower bound, the first one near a closed upper bound."""
    lo, hi = float(ref.lower_bound), float(ref.upper_bound)
    rng = abs(hi - lo)
    buf = 1 if rng > 100 else 0.01 * rng
    out = list(declared)
    if not ref.open_lower_bound:
        near = [d for d in out if d[1] <= lo + buf]
        if len(near) > 1:
            keep = max(near, key=lambda d: d[0])
            out = [d for d in out if d not in near or d is keep]
    if not ref.open_upper_bound:
        near = [d for d in out if d[1] >= hi - buf]
        if len(near) > 1:
            keep = min(near, key=lambda d: d[0])
            out = [d for d in out if d not in near or d is keep]
    return out


def _hybrid_core(dists, question, tail_bounds, n_grid: int = 2001):
    """Aggregate member NumericDistributions.

    1. Mass beyond each OPEN bound (each forecaster's P(below lower), P(above upper)) is
       pooled like a binary forecast: mean of log-odds. Averaging quantiles there would
       instead return the most extreme member's tail.
    2. Inside the range, each member's conditional CDF is inverted and the quantiles are
       averaged (Vincentization; Lichtendahl, Grushka-Cockayne & Winkler 2013). Quantiles
       are averaged in the question's cdf-location coordinate, so log-scaled questions are
       averaged in log space.
    Members' RAW CDFs are used (no Metaculus standardization), so the minimum-slope
    adjustment is applied once, at submission, not once per member and again here.
    Returns the declared percentiles [(cumulative p, value)] of the aggregate."""
    from forecasting_tools import NumericDistribution, Percentile

    ref = dists[0]
    t = np.linspace(0.0, 1.0, n_grid)
    F = np.array([[d._get_cdf_at(x) for x in t] for d in dists], dtype=float)
    F = np.clip(np.maximum.accumulate(F, axis=1), 0.0, 1.0)

    a_bar = logodds_mean(list(F[:, 0]), tail_bounds) if ref.open_lower_bound else 0.0
    b_bar = logodds_mean(list(1.0 - F[:, -1]), tail_bounds) if ref.open_upper_bound else 0.0
    if a_bar + b_bar > 0.99:  # keep some mass in range (both tails pooled separately)
        s = 0.99 / (a_bar + b_bar)
        a_bar, b_bar = a_bar * s, b_bar * s
    inmass = 1.0 - a_bar - b_bar

    mass = F[:, -1] - F[:, 0]
    keep = mass > 1e-6
    if not keep.any():
        raise ValueError("No member puts probability inside the range")
    G = (F[keep] - F[keep, :1]) / mass[keep, None]
    G = (G + 1e-9 * t) / (1.0 + 1e-9)  # strictly increasing, so it can be inverted

    n = int(min(99, inmass / 1e-4 - 1))  # Metaculus needs >= 5e-5 between declared points
    if n < 2:
        raise ValueError(f"Too little in-range mass to aggregate ({inmass:.2e})")
    u = np.arange(1, n + 1) / (n + 1)
    q_bar = np.mean([np.interp(u, g, t) for g in G], axis=0)

    declared: list[tuple[float, float]] = []
    if ref.open_lower_bound and a_bar > 0:
        declared.append((a_bar, ref.lower_bound))
    declared += [
        (a_bar + inmass * uk, ref._cdf_location_to_nominal_location(float(q)))
        for uk, q in zip(u, q_bar)
    ]
    if ref.open_upper_bound and b_bar > 0:
        declared.append((1.0 - b_bar, ref.upper_bound))
    declared = _collapse_at_closed_bounds(declared, ref)
    percentiles = [Percentile(percentile=float(p), value=float(v)) for p, v in declared]
    return NumericDistribution.from_question(percentiles, question)
