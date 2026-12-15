"""Runs the full 3x3 pipeline on a fake binary question with fake models. No network."""
import asyncio

import main
import pytest
from bot import config as cfg
from bot.dossiers import finish_dossier
from bot.log_store import write_run_log
from bot.postprocess import logodds_mean
from forecasting_tools import BinaryPrediction, BinaryQuestion


@pytest.fixture(autouse=True)
def _no_planner(monkeypatch):
    """These tests are about forecasting; the planner has its own tests below and in test_planner.py."""
    monkeypatch.setenv("PLANNER", "false")


class FakeLlm:
    def __init__(self, p):
        self.p = p
        self.model = f"fake-{p}"

    async def invoke(self, prompt):
        assert "does NOT mean the event hasn" in prompt  # rules block made it into the prompt
        return f"reasoning...\nProbability: {self.p}%"


async def fake_structure_output(text, output_type, **kwargs):
    p = float(text.rsplit("Probability:", 1)[1].strip().rstrip("%")) / 100
    return BinaryPrediction(prediction_in_decimal=p)


def _d(text):
    return finish_dossier(text)


async def fake_dossiers(q, cruxes=None, target=""):
    return {"A": _d("dossier A"), "B": _d("dossier B"), "C": _d("dossier C")}, {}


def make_bot(monkeypatch, probs):
    monkeypatch.setattr(main, "structure_output", fake_structure_output)
    monkeypatch.setattr(main, "build_dossiers", fake_dossiers)
    bot = main.ThreeByThreeBot(
        research_reports_per_question=1, predictions_per_research_report=9,
        publish_reports_to_metaculus=False, required_successful_predictions=0.33,
        enable_summarize_research=False,
        llms={"default": "openrouter/openai/gpt-6-luna", "summarizer": "openrouter/openai/gpt-6-luna",
              "researcher": "x", "parser": "openrouter/openai/gpt-6-luna"},
    )
    bot.forecasters = {m: FakeLlm(p) for m, p in probs.items()}
    return bot


def question():
    return BinaryQuestion(question_text="Will X happen?", id_of_post=123, id_of_question=456,
                          page_url="https://www.metaculus.com/questions/123", resolution_criteria="X happens.")


def test_nine_cells_run_and_aggregate(monkeypatch):
    bot = make_bot(monkeypatch, {"sol": 30, "opus": 40, "gemini": 99.9})
    report = asyncio.run(bot.forecast_questions([question()]))[0]
    members = bot.members[123]
    assert len(members) == 9 and all(m["ok"] for m in members)
    assert {m["cell"] for m in members} == {f"{d}x{m}" for d in "ABC" for m in ("sol", "opus", "gemini")}
    assert max(m["value"] for m in members) == pytest.approx(0.999)  # cells are logged raw
    expected = logodds_mean([0.3] * 3 + [0.4] * 3 + [0.999] * 3, cfg.LOGODDS_CELL_BOUNDS)
    assert report.prediction == pytest.approx(expected)  # mean of log-odds, inside the final clip


def test_one_family_failing_still_submits(monkeypatch):
    class Broken:
        model = "broken"
        async def invoke(self, prompt):
            raise RuntimeError("provider down")
    bot = make_bot(monkeypatch, {"sol": 30, "opus": 40, "gemini": 50})
    bot.forecasters["opus"] = Broken()
    report = asyncio.run(bot.forecast_questions([question()]))[0]
    assert sum(m["ok"] for m in bot.members[123]) == 6
    assert report.prediction == pytest.approx(logodds_mean([0.3] * 3 + [0.5] * 3, cfg.LOGODDS_CELL_BOUNDS))


def test_log_written(monkeypatch, tmp_path):
    import json
    from bot.log_store import write_run_log
    monkeypatch.delenv("GITHUB_SHA", raising=False)  # CI sets it; the log should then say "local"
    bot = make_bot(monkeypatch, {"sol": 30, "opus": 40, "gemini": 50})
    reports = asyncio.run(bot.forecast_questions([question()], return_exceptions=True))
    monkeypatch.chdir(tmp_path)
    write_run_log(bot, reports, "dry_run")
    files = list((tmp_path / "logs").rglob("*.json"))
    rec = json.loads(files[0].read_text())
    assert rec["forecast"] == pytest.approx(logodds_mean([0.3] * 3 + [0.4] * 3 + [0.5] * 3, (0.005, 0.995)))
    assert len(rec["members"]) == 9 and set(rec["dossiers"]) == {"A", "B", "C"}
    assert rec["commit"] == "local" and rec["question_meta"]["resolution_criteria"] == "X happens."
    assert rec["dossiers_raw"]["A"] == "dossier A" and rec["dossier_prose_chars"]["A"] == len("dossier A")
    assert set(rec["dossier_sources"]) == {"A", "B", "C"}


def test_failed_dossier_c_runs_six_cells(monkeypatch, tmp_path):
    import json

    async def no_c(q, cruxes=None, target=""):
        return ({"A": _d("dossier A cites polymarket.com"), "B": _d("dossier B")},
                {"C": "SourceDisabled: AskNews disabled"})

    bot = make_bot(monkeypatch, {"sol": 30, "opus": 40, "gemini": 50})
    monkeypatch.setattr(main, "build_dossiers", no_c)
    bot.log_mode = "dry_run"
    monkeypatch.chdir(tmp_path)
    report = asyncio.run(bot.forecast_questions([question()]))[0]
    members = bot.members[123]
    assert [m["cell"] for m in members] == ["Axsol", "Axopus", "Axgemini", "Bxsol", "Bxopus", "Bxgemini"]
    assert not report.errors  # dropping a row is not an error
    rec = json.loads(next((tmp_path / "logs").rglob("123_*.json")).read_text())
    assert "C" in rec["dossier_errors"] and rec["dossier_flags"]["A"]["markets"] == ["polymarket.com"]


# ---- date question: prompt asks for the stated probabilities, and the CDF is pinned to them ----
import re
from datetime import datetime, timedelta, timezone

from forecasting_tools import DatePercentile, DateQuestion


class FakeDateLlm:
    model = "fake-date"

    def __init__(self, answer):
        self.answer = answer
        self.prompts = []

    async def invoke(self, prompt):
        self.prompts.append(prompt)
        return "reasoning...\n" + self.answer


async def fake_date_structure_output(text, output_type, **kwargs):
    return [
        DatePercentile(percentile=int(n) / 100, value=datetime.fromisoformat(d).replace(tzinfo=timezone.utc))
        for n, d in re.findall(r"Percentile (\d+): (\d{4}-\d{2}-\d{2})", text)
    ]


def test_date_question_pinned_to_stated_probabilities(monkeypatch, tmp_path):
    monkeypatch.setenv("STATUS_QUO_PROCEDURE", "true")
    now = datetime.now(timezone.utc)
    lo, hi = now - timedelta(days=1640), now + timedelta(days=184)  # range mostly in the past
    d = lambda days: (now + timedelta(days=days)).date().isoformat()
    # The martial-law pattern: ~12% inside the range, the rest beyond the open upper bound.
    answer = "\n".join(
        [f"Percentile {n}: {d(k)}" for n, k in
         [(1, 65), (5, 155), (10, 160), (20, 220), (40, 400), (60, 700), (80, 1000), (90, 1300), (95, 1500), (99, 1800)]]
        + ["Probability before today: 0%", "Probability above the upper bound: 88%"]
    )
    monkeypatch.setattr(main, "structure_output", fake_date_structure_output)
    monkeypatch.setattr(main, "build_dossiers", fake_dossiers)
    bot = make_bot(monkeypatch, {"sol": 1, "opus": 1, "gemini": 1})
    monkeypatch.setattr(main, "structure_output", fake_date_structure_output)
    fakes = {m: FakeDateLlm(answer) for m in ("sol", "opus", "gemini")}
    bot.forecasters = fakes
    q = DateQuestion(question_text="When will X end?", id_of_post=321, id_of_question=654,
                     page_url="https://www.metaculus.com/questions/321", resolution_criteria="X ends.",
                     lower_bound=lo, upper_bound=hi, open_lower_bound=False, open_upper_bound=True)
    monkeypatch.chdir(tmp_path)
    bot.log_mode = "test_questions"
    report = asyncio.run(bot.forecast_questions([q]))[0]

    prompt = fakes["opus"].prompts[0]
    assert "strongest evidence against" in prompt and "main assumption" in prompt
    assert "Percentile 1: YYYY-MM-DD" in prompt and "Percentile 99: YYYY-MM-DD" in prompt
    assert "Probability before today: XX%" in prompt and "Probability above the upper bound: XX%" in prompt
    assert "Probability below the lower bound" not in prompt  # lower bound is closed

    # Thresholds allow for the library's aggregator re-applying Metaculus's minimum slope to
    # already-standardized member CDFs (about +0.9 points here; a separate, pre-existing issue).
    cdf = report.prediction.cdf
    i_today = round((now.timestamp() - lo.timestamp()) / (hi.timestamp() - lo.timestamp()) * 200)
    assert cdf[i_today].percentile < 0.025  # was ~10% before the fix
    assert abs(cdf[-1].percentile - 0.12) < 0.025  # stated 12% inside the range
    assert all(m["ok"] for m in bot.members[321]) and len(bot.members[321]) == 9

    # The log records the CDF exactly as submitted (standardized), not the declared median.
    import json
    rec = json.loads(next((tmp_path / "logs").rglob("321_*.json")).read_text())
    submitted = [x.percentile for x in report.prediction.get_cdf()]
    assert [x["p"] for x in rec["forecast"]] == submitted and len(submitted) == 201
    from scripts.replay import replay
    assert replay(rec)["diff"] < 1e-9


# ---- each question is logged as soon as it finishes, including failures ----
def test_each_question_logged_when_it_finishes(monkeypatch, tmp_path):
    import json

    class FailsOnY(FakeLlm):
        async def invoke(self, prompt):
            if "Will Y happen?" in prompt:
                raise RuntimeError("provider down")
            return await super().invoke(prompt)

    bot = make_bot(monkeypatch, {"sol": 30, "opus": 40, "gemini": 50})
    bot.forecasters = {m: FailsOnY(p) for m, p in {"sol": 30, "opus": 40, "gemini": 50}.items()}
    bot.log_mode = "dry_run"
    monkeypatch.chdir(tmp_path)
    q_y = BinaryQuestion(question_text="Will Y happen?", id_of_post=124, id_of_question=457,
                         page_url="https://www.metaculus.com/questions/124", resolution_criteria="Y happens.")
    reports = asyncio.run(bot.forecast_questions([question(), q_y], return_exceptions=True))
    assert isinstance(reports[1], BaseException)

    # No end-of-run write_run_log call: both files must already exist.
    ok = json.loads(next((tmp_path / "logs").rglob("123_*.json")).read_text())
    failed = json.loads(next((tmp_path / "logs").rglob("124_*.json")).read_text())
    assert ok["forecast"] == pytest.approx(logodds_mean([0.3] * 3 + [0.4] * 3 + [0.5] * 3, (0.005, 0.995)))
    assert len(ok["members"]) == 9
    assert "error" in failed and "forecast" not in failed
    assert len(failed["members"]) == 9 and not any(m["ok"] for m in failed["members"])
    assert set(failed["dossiers"]) == {"A", "B", "C"}  # paid-for research kept

    # The end-of-run safety net doesn't duplicate them.
    write_run_log(bot, reports, "dry_run")
    assert len(list((tmp_path / "logs").rglob("*.json"))) == 2


class PlannerAwareLlm(FakeLlm):
    async def invoke(self, prompt):
        if "You are planning the research" in prompt:
            if "CRUX:" in prompt and "Other planners" not in prompt:
                return "CRUX: When is the next scheduled vote?\nCRUX: What did the last poll show?"
            return "ENDORSE: 1\nADD: Has the deadline moved?"
        return await super().invoke(prompt)


def test_planner_cruxes_reach_researchers_and_log(monkeypatch, tmp_path):
    import json
    from bot.log_store import write_run_log
    monkeypatch.setenv("PLANNER", "true")
    seen = {}

    async def dossiers_seeing_cruxes(q, cruxes=None, target=""):
        seen["cruxes"] = cruxes
        return await fake_dossiers(q)

    bot = make_bot(monkeypatch, {"sol": 30, "opus": 40, "gemini": 50})
    monkeypatch.setattr(main, "build_dossiers", dossiers_seeing_cruxes)
    bot.forecasters = {m: PlannerAwareLlm(p) for m, p in {"sol": 30, "opus": 40, "gemini": 50}.items()}
    reports = asyncio.run(bot.forecast_questions([question()], return_exceptions=True))
    texts = [c["text"] for c in seen["cruxes"]]
    assert texts[0] == "When is the next scheduled vote?"  # backed by all three planners
    assert set(texts) == {"When is the next scheduled vote?", "What did the last poll show?",
                          "Has the deadline moved?"}
    monkeypatch.chdir(tmp_path)
    write_run_log(bot, reports, "dry_run")
    rec = json.loads(next((tmp_path / "logs").rglob("*.json")).read_text())
    assert rec["plan"]["order"] == ["sol", "opus", "gemini"]  # post 123: 123 % 3 == 0, Sol plans first
    assert rec["plan"]["cruxes"][0]["backed_by"] == ["sol", "opus", "gemini"]
