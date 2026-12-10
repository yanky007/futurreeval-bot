import pytest
from forecasting_tools import PredictedOption, PredictedOptionList

from bot import config as cfg
from bot.cells import assign_cell, grid
from bot.postprocess import canonicalize_options, clip, logodds_mean


def test_all_nine_cells_covered():
    cells = {assign_cell(k, list(cfg.DOSSIERS)).label for k in range(9)}
    assert len(cells) == 9


def test_failed_dossier_drops_its_row():
    cells = grid(["A", "B"])  # C failed or disabled
    assert [c.label for c in cells] == ["Axsol", "Axopus", "Axgemini", "Bxsol", "Bxopus", "Bxgemini"]
    assert [c.label for c in grid(["C", "A"])][:3] == ["Axsol", "Axopus", "Axgemini"]  # row order fixed
    assert len(grid(["B"])) == 3
    with pytest.raises(IndexError):
        assign_cell(6, ["A", "B"])


def test_clip():
    assert clip(0.999, cfg.FINAL_CLIP) == 0.98
    assert clip(0.0, cfg.FINAL_CLIP) == 0.02
    assert clip(0.5, cfg.FINAL_CLIP) == 0.5


def test_logodds_mean():
    b = cfg.LOGODDS_CELL_BOUNDS
    assert logodds_mean([0.3, 0.3], b) == pytest.approx(0.3)
    assert logodds_mean([0.2, 0.8], b) == pytest.approx(0.5)  # symmetric in log-odds
    # Geometric mean of odds: odds 1/9 and 1 -> 1/3 -> p = 0.25 (the plain mean would be 0.3).
    assert logodds_mean([0.1, 0.5], b) == pytest.approx(0.25)
    assert 0 < logodds_mean([0.0, 0.5], b) < 0.1  # a raw 0% stays finite via the cell bounds


def _pol(pairs):
    return PredictedOptionList(
        predicted_options=[PredictedOption(option_name=n, probability=p) for n, p in pairs]
    )


def test_canonicalize_fixes_names_adds_missing_and_floors():
    options = ["In Phoenix not Las Vegas", "In both cities", "In neither city"]
    raw = _pol([("in phoenix  NOT las vegas", 0.5), ("In both cities.", 0.5)])
    out = canonicalize_options(raw, options, floor=0.005)
    names = [o.option_name for o in out.predicted_options]
    probs = [o.probability for o in out.predicted_options]
    assert names == options
    assert abs(sum(probs) - 1) < 1e-9
    assert min(probs) >= 0.004


def test_symbols_are_not_merged():
    out = canonicalize_options(_pol([("<5", 0.8), (">5", 0.2)]), ["<5", ">5"], 0.005)
    assert [round(o.probability, 2) for o in out.predicted_options] == [0.8, 0.2]
    with pytest.raises(ValueError):
        canonicalize_options(_pol([("5", 1.0)]), ["<5", ">5"], 0.005)


def test_canonicalize_rejects_unmatchable():
    with pytest.raises(ValueError):
        canonicalize_options(_pol([("Something else", 1.0)]), ["Yes option", "No option"], 0.005)


# ---- numeric/date pinning ----
from datetime import datetime, timezone

from forecasting_tools import NumericDistribution, Percentile

from bot.postprocess import parse_stated_probabilities, pin_percentiles

DAY = 86400.0


def _ts(s):
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp()


def test_parse_stated_probabilities_last_wins():
    text = (
        "draft: Probability above the upper bound: 70%\n"
        "Percentile 99: 2031-01-01\n"
        "probability before today: 0%\n"
        "Probability above the upper bound: 88.5 %\n"
    )
    assert parse_stated_probabilities(text) == {"past": 0.0, "above": 0.885}
    assert parse_stated_probabilities("Percentile 10: 5") == {}


def test_pin_drops_points_beyond_open_bound_and_adds_anchors():
    lo, hi, today = _ts("2022-05-29"), _ts("2027-05-28"), _ts("2026-11-25")
    pts = [(0.01, _ts("2027-01-29")), (0.05, _ts("2027-04-29")), (0.10, _ts("2027-05-20")),
           (0.20, _ts("2027-06-30")), (0.60, _ts("2028-06-01")), (0.99, _ts("2031-01-01"))]
    kept, beyond, contradicting = pin_percentiles(pts, [(0.0, today), (1 - 0.88, hi)],
                                                  lower=lo, upper=hi, open_lower=False, open_upper=True)
    assert [v for _, v in beyond] == [v for _, v in pts[3:]]  # everything past the cutoff
    assert contradicting == []
    assert kept[0] == (0.001, today) and kept[-1] == (0.12, hi)  # anchors, 0% clamped up
    assert [p for p, _ in kept] == sorted(p for p, _ in kept)


def test_pin_drops_points_that_contradict_an_anchor():
    # model says 50% above the bound but puts its 80th percentile inside the range
    kept, beyond, contradicting = pin_percentiles([(0.2, 10.0), (0.8, 40.0)], [(0.5, 50.0)],
                                                  lower=0.0, upper=50.0, open_lower=False, open_upper=True)
    assert contradicting == [(0.8, 40.0)] and beyond == [] and kept == [(0.2, 10.0), (0.5, 50.0)]


def test_pinned_cdf_matches_stated_probabilities():
    """The martial-law case: the posted CDF should put ~nothing before today and
    match the stated 12% at the cutoff (it was 9.9% and 20.8% before the fix)."""
    lo, hi, today = _ts("2022-05-29"), _ts("2027-05-28"), _ts("2026-11-25")
    pts = [(0.01, _ts("2027-01-29")), (0.04, _ts("2027-01-30")), (0.05, _ts("2027-04-29")),
           (0.10, _ts("2027-05-01")), (0.20, _ts("2027-06-30"))]
    kept, _, _ = pin_percentiles(pts, [(0.0, today), (0.12, hi)],
                              lower=lo, upper=hi, open_lower=False, open_upper=True)
    dist = NumericDistribution(
        declared_percentiles=[Percentile(percentile=p, value=v) for p, v in kept],
        open_upper_bound=True, open_lower_bound=False, upper_bound=hi, lower_bound=lo,
        zero_point=None, is_date=True,
    )
    cdf = dist.cdf
    def cdf_at(t):
        i = round((t - lo) / (hi - lo) * (len(cdf) - 1))
        return cdf[i].percentile
    assert cdf_at(today) < 0.015  # only Metaculus's minimum slope is left in the past
    assert abs(cdf[-1].percentile - 0.12) < 0.015


def test_asknews_switch(monkeypatch):
    import asyncio
    from bot import dossiers
    monkeypatch.setenv("USE_ASKNEWS", "false")
    with pytest.raises(dossiers.SourceDisabled):
        asyncio.run(dossiers.dossier_asknews(None))
    monkeypatch.setenv("USE_ASKNEWS", "true")
    assert cfg.use_asknews()  # (ASKNEWS_IN_TESTS may be flipped for the final pre-live test)


# ---- numeric aggregation: pooled tails + averaged quantiles ----
def _numq(open_upper=True):
    from forecasting_tools import NumericQuestion
    return NumericQuestion(question_text="How many?", id_of_post=9, id_of_question=9,
                           page_url="https://www.metaculus.com/questions/9", resolution_criteria="Count.",
                           lower_bound=0.0, upper_bound=100.0, open_lower_bound=False,
                           open_upper_bound=open_upper, unit_of_measure="units")


def _dist(q, pts):
    from forecasting_tools import NumericDistribution, Percentile
    return NumericDistribution.from_question([Percentile(percentile=p, value=v) for p, v in pts], q)


def _cdf_at(d, x):
    return d._get_cdf_at(d._nominal_location_to_cdf_location(x))


def test_hybrid_identical_members_reproduce_member():
    from bot.postprocess import hybrid_quantile_average
    q = _numq()
    m = _dist(q, [(0.1, 20), (0.5, 40), (0.9, 70), (0.95, 100)])  # 5% above the open upper bound
    agg = hybrid_quantile_average([m, m, m], q, cfg.LOGODDS_CELL_BOUNDS)
    for x in (20, 40, 70, 100):
        assert _cdf_at(agg, x) == pytest.approx(_cdf_at(m, x), abs=0.01)


def test_hybrid_pools_tail_mass_instead_of_taking_the_extreme():
    from bot.postprocess import hybrid_quantile_average
    q = _numq()
    above = [0.80, 0.88, 0.90]  # P(above upper bound): the martial-law shape
    ms = [_dist(q, [(0.01, 30), ((1 - a) / 2, 60), (1 - a, 100)]) for a in above]
    agg = hybrid_quantile_average(ms, q, cfg.LOGODDS_CELL_BOUNDS)
    in_range = _cdf_at(agg, 100)
    assert in_range == pytest.approx(1 - logodds_mean(above, cfg.LOGODDS_CELL_BOUNDS), abs=0.005)
    assert 0.10 < in_range < 0.20  # not 0.20 (the most in-range member), not 0.10


def test_hybrid_averages_locations():
    from bot.postprocess import hybrid_quantile_average
    q = _numq(open_upper=False)
    lo = _dist(q, [(0.1, 10), (0.5, 20), (0.9, 30)])
    hi = _dist(q, [(0.1, 50), (0.5, 60), (0.9, 70)])
    agg = hybrid_quantile_average([lo, hi], q, cfg.LOGODDS_CELL_BOUNDS)
    assert _cdf_at(agg, 40) == pytest.approx(0.5, abs=0.02)  # median of the average = 40
    # A mixture (mean CDF) would put ~0 mass between 30 and 50; quantile averaging keeps one peak.
    assert _cdf_at(agg, 45) - _cdf_at(agg, 35) > 0.3


# ---- point masses: pooled like tails, the rest quantile-averaged ----
def _discrete_q(cdf_size=82):
    from types import SimpleNamespace
    return SimpleNamespace(lower_bound=-0.05, upper_bound=8.05, open_lower_bound=False,
                           open_upper_bound=True, zero_point=None, cdf_size=cdf_size, is_discrete=True)


def test_no_lump_means_identical_output():
    from bot.postprocess import _hybrid_core, find_lumps, hybrid_quantile_average
    q = _numq()
    ms = [_dist(q, [(0.1, 10 + k), (0.5, 40 + k), (0.9, 70 + k)]) for k in (0, 5, 10)]
    assert find_lumps(ms, q) == []
    new = hybrid_quantile_average(ms, q, cfg.LOGODDS_CELL_BOUNDS)
    old = _hybrid_core(ms, q, cfg.LOGODDS_CELL_BOUNDS)
    assert [x.value for x in new.declared_percentiles] == [x.value for x in old.declared_percentiles]


def test_lump_mass_is_pooled_not_shrunk_to_the_smallest_member():
    from bot.postprocess import _hybrid_core, hybrid_quantile_average
    q = _discrete_q()
    zeros = [0.40, 0.20, 0.10]  # P(no snow) per member, declared as stacked percentiles at 0
    ms = [_dist(q, [(0.01, 0.0), (z - 0.01, 0.02), (0.6, 2.0), (0.85, 6.0)]) for z in zeros]

    def zero_bin(d):
        cdf = [x.percentile for x in d.get_cdf()]
        return cdf[1] - cdf[0]

    pooled = logodds_mean(zeros, cfg.LOGODDS_CELL_BOUNDS)
    assert zero_bin(hybrid_quantile_average(ms, q, cfg.LOGODDS_CELL_BOUNDS)) == pytest.approx(pooled, abs=0.02)
    assert zero_bin(_hybrid_core(ms, q, cfg.LOGODDS_CELL_BOUNDS)) < pooled - 0.03  # the old shrinkage
