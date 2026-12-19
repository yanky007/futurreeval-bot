"""v3 switches: 1x3, specialist briefs, fact sheet, checks, and the three judgment changes. No network."""
import asyncio
import os
import json
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
import test_pipeline_offline as T
from bot import checks as C
from bot import config as cfg
from bot import fact_sheet as F
from bot.cells import balanced_orders, grid
from bot.postprocess import geometric_mc, logodds_mean
from bot.prompt_rules import point_mass_anchors, status_quo_procedure
from forecasting_tools import (NumericDistribution, NumericQuestion,
                               Percentile, PredictedOption, PredictedOptionList)


# ---- 1x3 ---------------------------------------------------------------------------------
def test_balanced_orders_each_dossier_leads_once_and_seed_reproduces():
    for seed in ("1:a", "2:b", "3:c", "46825:999"):
        o = balanced_orders(["A", "B", "C"], ["sol", "opus", "gemini"], seed)
        assert sorted(v[0] for v in o.values()) == ["A", "B", "C"]
        assert all(sorted(v) == ["A", "B", "C"] for v in o.values())
        assert o == balanced_orders(["A", "B", "C"], ["sol", "opus", "gemini"], seed)
    two = balanced_orders(["A", "C"], ["sol", "opus", "gemini"], "x")
    assert {v for v in two.values()} == {("A", "C"), ("C", "A")}


def test_grid_switch():
    assert len(grid(["A", "B", "C"], one_by_three=False)) == 9
    cells = grid(["A", "B", "C"], seed="s", one_by_three=True)
    assert [c.model for c in cells] == list(cfg.MODELS) and all(c.dossier == "ALL" for c in cells)


class Recording(T.FakeLlm):
    def __init__(self, p):
        super().__init__(p)
        self.prompts = []

    async def invoke(self, prompt):
        self.prompts.append(prompt)
        return await super().invoke(prompt)


def test_one_by_three_runs_three_forecasts_each_reading_all_dossiers(monkeypatch, tmp_path):
    from bot.log_store import write_run_log
    monkeypatch.setenv("ONE_BY_THREE", "true")
    bot = T.make_bot(monkeypatch, {"sol": 30, "opus": 40, "gemini": 50})
    bot.forecasters = {m: Recording(p) for m, p in {"sol": 30, "opus": 40, "gemini": 50}.items()}
    reports = asyncio.run(bot.forecast_questions([T.question()], return_exceptions=True))
    members = bot.members[123]
    assert len(members) == 3 and all(m["ok"] and m["dossier"] == "ALL" for m in members)
    for m in members:
        prompt = bot.forecasters[m["model"]].prompts[0]
        heads = [prompt.index(f"## Dossier {d}:") for d in m["dossier_order"]]
        assert heads == sorted(heads)  # read in the logged order
    assert sorted(m["dossier_order"][0] for m in members) == ["A", "B", "C"]
    assert reports[0].prediction == pytest.approx(logodds_mean([.3, .4, .5], cfg.LOGODDS_CELL_BOUNDS))
    monkeypatch.chdir(tmp_path)
    write_run_log(bot, reports, "dry_run")
    rec = json.loads(next((tmp_path / "logs").rglob("*.json")).read_text())
    assert rec["features"]["ONE_BY_THREE"] is True and len(rec["members"]) == 3


# ---- fact sheet ------------------------------------------------------------------------------
def _csv(n_days=900, end=date(2026, 12, 9)):
    rows, v, d = ["observation_date,SERIES"], 3.0, end - timedelta(days=n_days)
    while d <= end:
        if d.weekday() < 5:
            v += 0.01
            rows.append(f"{d},{v:.2f}")
        d += timedelta(days=1)
    rows.insert(5, "2024-07-04,.")  # a holiday with no value doesn't end the table
    return "\n".join(rows)


def test_fact_sheet_from_a_daily_csv():
    q = SimpleNamespace(scheduled_resolution_time=datetime(2026, 12, 18, tzinfo=timezone.utc))
    sheet = F.sheet_from_text("https://x/data.csv", "direct", _csv(), q, date(2026, 12, 11))
    assert sheet["latest"][0] == "2026-12-09" and sheet["single_valued"]
    assert sheet["stats"]["windows"] > 100 and sheet["stats"]["change"][50] > 0
    assert "Raw rows as fetched" in sheet["text"] and "2026-12-09," in sheet["text"]


def test_fact_sheet_from_a_year_by_month_table_reads_the_latest_month():
    hdr = "| YEAR | JAN | FEB | MAR | APR | MAY | JUN | JUL | AUG | SEP | OCT | NOV | DEC |"
    rows = [hdr] + [f"| {y} | " + " | ".join(f"1,{40 + (y % 5)}.{m}0" for m in range(12)) + " |" for y in range(1990, 2026)]
    rows.append("| 2026 | " + " | ".join(f"1,041.{m}0" for m in range(11)) + " |  |")
    q = SimpleNamespace(scheduled_resolution_time=datetime(2027, 1, 10, tzinfo=timezone.utc))
    sheet = F.sheet_from_text("u", "jina", "\n".join(rows), q, date(2026, 12, 11))
    assert sheet["latest"] == ["2026-11-30", 1041.1]
    assert sheet["stats"]["steps"] == 1


def test_no_fact_sheet_from_prose_or_multi_column_rows():
    q = SimpleNamespace(scheduled_resolution_time=datetime(2026, 12, 18, tzinfo=timezone.utc))
    assert F.sheet_from_text("u", "jina", "Dec 9, 2026: 3 people hurt.\nMore text.", q, date(2026, 12, 11)) is None
    ohlc = "\n".join(f"| Dec {d}, 2026 | 100.{d} | 101.{d} | 99.{d} | 100.{d} |" for d in range(1, 10))
    ohlc += "\n" + "\n".join(f"| Nov {d}, 2026 | 90.{d} | 91.{d} | 89.{d} | 90.{d} |" for d in range(1, 29))
    sheet = F.sheet_from_text("u", "jina", ohlc, q, date(2026, 12, 11))
    assert sheet["text"] == "" and sheet["reason"] == "multi-column rows"


def test_citation_lists_are_not_tables():
    # Falcon (46824): Wikipedia's dated reference list read as a table
    refs = "\n".join(f"{n}. [↑](https://en.wikipedia.org/wiki/X#cite_ref-{n})[\"Launch {n}\"](https://news.example/{n}). "
                     f"December {1 + n % 9}, 2026. Retrieved December {1 + n % 9}, 2026." for n in range(380, 400))
    q = SimpleNamespace(scheduled_resolution_time=datetime(2026, 12, 31, tzinfo=timezone.utc))
    assert F.sheet_from_text("u", "jina", refs, q, date(2026, 12, 11)) is None


def _wide(years, last_months=12):
    hdr = "| YEAR | JAN | FEB | MAR | APR | MAY | JUN | JUL | AUG | SEP | OCT | NOV | DEC |"
    rows = [hdr]
    for y in years:
        n = last_months if y == years[-1] else 12
        vals = [f"1,{40 + y % 5}.{m}0" for m in range(n)] + [""] * (12 - n)
        rows.append(f"| {y} | " + " | ".join(vals) + " |")
    return rows


def test_split_tables_take_the_newest_and_stale_ones_are_refused():
    # Lake Mead (46826): the page splits its table; the first part ends in 2016
    q = SimpleNamespace(scheduled_resolution_time=datetime(2027, 1, 10, tzinfo=timezone.utc))
    page = "\n".join(_wide(range(1935, 2017)) + ["", "Notes about the data.", ""] + _wide(range(2017, 2027), 11))
    sheet = F.sheet_from_text("u", "jina", page, q, date(2026, 12, 11))
    assert sheet["latest"][0] == "2026-11-30"
    stale = F.sheet_from_text("u", "jina", "\n".join(_wide(range(1935, 2017))), q, date(2026, 12, 11))
    assert stale["text"] == "" and stale["reason"].startswith("stale")


def test_fact_sheet_follows_a_linked_csv(monkeypatch):
    page = "Series page. Download: [CSV](https://data.example.org/graph.csv?id=X)\n" + "words " * 100

    def fake_fetch(url, direct_first=False):
        return (_csv(), "direct") if "graph.csv" in url else (page, "jina")
    monkeypatch.setattr(F, "_fetch_raw", fake_fetch)
    q = SimpleNamespace(resolution_criteria="Per https://data.example.org/series/X", fine_print="",
                        scheduled_resolution_time=datetime(2026, 12, 18, tzinfo=timezone.utc))
    sheet = asyncio.run(F.build_fact_sheet(q))
    assert sheet["url"].startswith("https://data.example.org/graph.csv")


# ---- sanity checks ---------------------------------------------------------------------------
def test_code_flag_on_a_mismatched_binary_answer():
    q = T.question()
    rec = {"ok": True, "cell": "sol[ABC]", "value": 0.30, "reasoning": "... Probability: 45%"}
    assert "45%" in C.code_flag(None, q, rec)
    assert C.code_flag(None, q, {**rec, "reasoning": "Probability: 30%"}) is None


def _run_with_checks(monkeypatch, flags):
    monkeypatch.setenv("ONE_BY_THREE", "true")
    monkeypatch.setenv("SANITY_CHECKS", "true")
    seen = {"calls": 0}

    async def fake_model_flag(bot, q, record):
        seen["calls"] += 1
        return flags(record)

    monkeypatch.setattr(C, "model_flag", fake_model_flag)
    bot = T.make_bot(monkeypatch, {"sol": 30, "opus": 40, "gemini": 50})
    report = asyncio.run(bot.forecast_questions([T.question()]))[0]
    return bot, report, seen


@pytest.mark.parametrize("flag", [None, "already settled"])
def test_model_flags_are_logged_without_changing_any_forecast(monkeypatch, flag):
    bot, report, seen = _run_with_checks(monkeypatch, lambda r: flag)
    assert seen["calls"] == 3 and not any("history" in m for m in bot.members[123])
    assert all(e["flag"] == flag and "redo" not in e for e in bot.checks[123])
    assert report.prediction == pytest.approx(logodds_mean([.3, .4, .5], cfg.LOGODDS_CELL_BOUNDS))


@pytest.mark.parametrize("persistent", [False, True])
def test_simultaneous_code_flags_retry_once_and_keep_all_members(monkeypatch, persistent):
    def flag(bot, q, record):
        return "check" if persistent or not record.get("history") else None

    monkeypatch.setattr(C, "code_flag", flag)
    bot, report, seen = _run_with_checks(monkeypatch, lambda r: "model objection")
    assert all(m["ok"] and len(m["history"]) == 1 for m in bot.members[123])
    assert all(e["by"] == "code" and e["redo"] == "done" for e in bot.checks[123])
    assert {e["by_after_redo"] for e in bot.checks[123]} == ({"code"} if persistent else {"model"})
    assert report.prediction == pytest.approx(logodds_mean([.3, .4, .5], cfg.LOGODDS_CELL_BOUNDS))


# ---- disagreement check -------------------------------------------------------------------------
def test_spread_measures():
    q = T.question()
    assert C.spread(q, [{"value": .1}, {"value": .5}]) == pytest.approx(2.197, abs=.01)
    nq = SimpleNamespace()
    iv = lambda a, b: [{"p": .25, "v": a}, {"p": .75, "v": b}]  # noqa: E731
    assert C.spread(nq, [{"value": iv(0, 10)}, {"value": iv(5, 15)}]) == pytest.approx(1 - 5 / 15)


@pytest.mark.parametrize("label", ["FACTUAL", "JUDGMENT"])
def test_disagreement_factual_triggers_followup_and_redo(monkeypatch, label):
    monkeypatch.setenv("ONE_BY_THREE", "true")
    monkeypatch.setenv("DISAGREEMENT_CHECK", "true")

    async def fake_classify(bot, q, records):
        return label, "Was the vote held?", "luna"

    async def fake_followup(q, rq):
        return "Yes, on Dec 9. [1]"
    monkeypatch.setattr(C, "classify", fake_classify)
    monkeypatch.setattr(C, "followup_research", fake_followup)
    bot = T.make_bot(monkeypatch, {"sol": 5, "opus": 40, "gemini": 90})  # far apart: fires
    asyncio.run(bot.forecast_questions([T.question()]))
    entry = next(e for e in bot.checks[123] if e["check"] == "disagreement")
    assert entry["fired"] and entry["kind"] == label
    redone = [m for m in bot.members[123] if m.get("history")]
    assert len(redone) == (3 if label == "FACTUAL" else 0)
    if label == "FACTUAL":
        assert "Follow-up research" in redone[0]["notes"][-1]


# ---- judgment switches -------------------------------------------------------------------------
def test_status_quo_procedure_replaces_the_heuristic_in_real_prompts(monkeypatch):
    monkeypatch.setenv("STATUS_QUO_PROCEDURE", "true")
    bot = T.make_bot(monkeypatch, {"sol": 30, "opus": 40, "gemini": 50})
    bot.forecasters = {m: Recording(p) for m, p in {"sol": 30, "opus": 40, "gemini": 50}.items()}
    asyncio.run(bot.forecast_questions([T.question()]))
    prompt = bot.forecasters["sol"].prompts[0]
    assert "current state and time remaining" in prompt and "extra weight on the status quo" not in prompt
    mc_line = ("You write your rationale remembering that (1) good forecasters put extra weight on the status quo "
               "outcome since the world changes slowly most of the time, and (2) good forecasters leave")
    assert "extra weight" not in status_quo_procedure(mc_line)


@pytest.mark.parametrize("on", ["true", "false"])
def test_evidence_test_switch(monkeypatch, on):
    monkeypatch.setenv("EVIDENCE_TEST", on)
    bot = T.make_bot(monkeypatch, {"sol": 30, "opus": 40, "gemini": 50})
    bot.forecasters = {m: Recording(p) for m, p in {"sol": 30, "opus": 40, "gemini": 50}.items()}
    asyncio.run(bot.forecast_questions([T.question()]))
    for f in bot.forecasters.values():
        assert ("Evidence test" in f.prompts[0]) == (on == "true")


def test_compare_mode_changes_only_the_switch(monkeypatch, tmp_path):
    """Two questions at once: one round of research each, then every model twice per setting."""
    monkeypatch.setenv("EVIDENCE_TEST", "false")
    monkeypatch.setenv("ONE_BY_THREE", "true")
    monkeypatch.chdir(tmp_path)
    bot = T.make_bot(monkeypatch, {"sol": 30, "opus": 40, "gemini": 50})

    class Slow(Recording):
        async def invoke(self, prompt):
            await asyncio.sleep(0.01)  # lets the two questions overlap
            return await super().invoke(prompt)
    bot.forecasters = {m: Slow(p) for m, p in {"sol": 30, "opus": 40, "gemini": 50}.items()}
    bot.compare_switch, bot.log_mode = "EVIDENCE_TEST", "compare"
    qs = [T.question(), T.question().model_copy(update={"id_of_post": 456, "question_text": "Another one?"})]
    asyncio.run(bot.forecast_questions(qs))
    assert len(list((tmp_path / "logs").rglob("*.json"))) == 2
    for q in qs:
        rec = json.loads(next((tmp_path / "logs").rglob(f"{q.id_of_post}_*.json")).read_text())
        assert rec["compare_switch"] == "EVIDENCE_TEST"
        assert sorted((m["arm"], m["model"]) for m in rec["members"]) == sorted(
            (a, m) for a in ("off", "on") for m in ("sol", "opus", "gemini") for _ in range(2))
        for f in bot.forecasters.values():
            mine = [p for p in f.prompts if q.question_text in p]
            with_test = [p for p in mine if "Evidence test" in p]
            assert len(mine) == 4 and len(with_test) == 2
            assert {p.split("- Correct for how")[0] for p in with_test} <= {p.split("- Correct for how")[0] for p in mine}
    assert os.environ["EVIDENCE_TEST"] == "false"  # put back as it was


def _pol(*ps):
    return PredictedOptionList(predicted_options=[PredictedOption(option_name=f"o{i}", probability=p) for i, p in enumerate(ps)])


def test_geometric_mc_matches_the_binary_rule_on_two_options():
    preds = [_pol(.2, .8), _pol(.5, .5), _pol(.9, .1)]
    g = geometric_mc(preds, ["o0", "o1"], 0.005)
    assert g.predicted_options[0].probability == pytest.approx(logodds_mean([.2, .5, .9], (0.005, 0.995)))
    assert sum(o.probability for o in geometric_mc([_pol(.5, .3, .2), _pol(.2, .3, .5)], [], .005).predicted_options) == pytest.approx(1)


def test_point_mass_anchor_sets_the_first_bin():
    q = NumericQuestion(question_text="Inches of snow?", id_of_post=9, id_of_question=9, page_url="u",
                        resolution_criteria="Snow.", lower_bound=0.0, upper_bound=10.0, open_lower_bound=False,
                        open_upper_bound=True, unit_of_measure="in", cdf_size=101)
    anchors = point_mass_anchors(q, {"at_lower": 0.35})
    assert anchors == [(0.35, pytest.approx(0.0, abs=1e-4))]
    pts = [Percentile(percentile=.4, value=.5), Percentile(percentile=.6, value=2.0), Percentile(percentile=.9, value=6.0)]
    from bot.postprocess import pin_percentiles
    merged, _, _ = pin_percentiles([(p.percentile, p.value) for p in pts], anchors, lower=0, upper=10,
                                   open_lower=False, open_upper=True)
    d = NumericDistribution.from_question([Percentile(percentile=p, value=v) for p, v in merged], q)
    cdf = [x.percentile for x in d.get_cdf()]
    assert cdf[1] == pytest.approx(0.35, abs=0.02)  # mass at the end of the first bin


def test_checker_sees_the_displayed_range_not_bin_edges():
    from forecasting_tools import DiscreteQuestion
    q = DiscreteQuestion(question_text="Snow?", id_of_post=46275, id_of_question=1, page_url="u", resolution_criteria="S.",
                         lower_bound=-0.05, upper_bound=8.05, open_lower_bound=False, open_upper_bound=True,
                         nominal_lower_bound=0.0, nominal_upper_bound=8.0, cdf_size=82)
    value = [{"p": 0.5, "v": -0.0499919}, {"p": 0.7, "v": 1.0}, {"p": 0.95, "v": 5.0}]
    text = C.summarize_forecast(q, value)
    assert "-0.05" not in text and "5th: 0," in text and "from 0 to 8" in text
