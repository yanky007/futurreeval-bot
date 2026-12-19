"""Every switch on at once, through the whole pipeline, for binary, multiple-choice and numeric
questions. Research and the check models are faked; this checks the pieces fit together."""
import asyncio
import json

import main
import pytest
import test_pipeline_offline as T
from bot import checks as C
from bot.features import DEFAULTS
from forecasting_tools import (MultipleChoiceQuestion, NumericQuestion, Percentile, PredictedOption,
                               PredictedOptionList)


@pytest.fixture
def all_on(monkeypatch):
    for k in DEFAULTS:
        monkeypatch.setenv(k, "true")

    async def sheet(q):
        return {"text": "Latest value: 3.65 on 2026-12-09.", "url": "u"}

    async def no_flag(bot, q, record):
        return None

    async def judgment(bot, q, records):
        return "JUDGMENT", "weighing", "luna"
    monkeypatch.setattr(main, "build_fact_sheet", sheet)
    monkeypatch.setattr(C, "model_flag", no_flag)
    monkeypatch.setattr(C, "classify", judgment)


class AnyLlm:
    def __init__(self, answer):
        self.answer, self.prompts = answer, []

    async def invoke(self, prompt):
        self.prompts.append(prompt)
        if "You are planning the research" in prompt:
            return "CRUX: When is the next data release?" if "Other planners" not in prompt else "ENDORSE: 1"
        return "reasoning...\n" + self.answer


def _run(monkeypatch, tmp_path, q, answer, structure):
    bot = T.make_bot(monkeypatch, {"sol": 30, "opus": 40, "gemini": 50})
    monkeypatch.setattr(main, "structure_output", structure)
    bot.forecasters = {m: AnyLlm(answer) for m in ("sol", "opus", "gemini")}
    seen = {}

    async def target(qq, llm):
        return {"text": "Provisional definition for this question"}

    monkeypatch.setattr(main, "build_target", target)

    async def dossiers(qq, cruxes=None, target=""):
        seen["target"] = target
        seen["cruxes"] = cruxes
        return await T.fake_dossiers(qq)
    monkeypatch.setattr(main, "build_dossiers", dossiers)
    monkeypatch.chdir(tmp_path)
    bot.log_mode = "dry_run"
    report = asyncio.run(bot.forecast_questions([q]))[0]
    rec = json.loads(next((tmp_path / "logs").rglob("*.json")).read_text())
    assert seen["target"] == rec["target_spec"]["text"] == "Provisional definition for this question"
    for forecaster in bot.forecasters.values():
        planning = [p for p in forecaster.prompts if "You are planning the research" in p]
        assert len(planning) == 1 and seen["target"] in planning[0]  # the target is ready before the planners run
        prompt = forecaster.prompts[-1]
        assert prompt.count(seen["target"]) == 1
        assert "strongest evidence against" in prompt and "main assumption" in prompt
        # every question type is told how the evidence was gathered, before the final answer
        assert prompt.count('headed "Evidence test"') == 1 and "moderate probability on most options" not in prompt
        assert prompt.index("Your research assistant says") < prompt.index('headed "Evidence test"')
        assert "no defensible reference class" in prompt and "extra weight on the status quo" not in prompt
    return bot, report, rec, seen


def test_binary_all_on(monkeypatch, tmp_path, all_on):
    bot, report, rec, seen = _run(monkeypatch, tmp_path, T.question(), "Probability: 40%", T.fake_structure_output)
    assert [c["text"] for c in seen["cruxes"]] == ["When is the next data release?"]
    prompt = bot.forecasters["opus"].prompts[-1]
    assert prompt.index("Fact sheet") < prompt.index("## Dossier") and "current state and time remaining" in prompt
    assert len(rec["members"]) == 3 and all(rec["features"].values()) and rec["fact_sheet"]["text"]
    assert {e["check"] for e in rec["checks"]} == {"sanity", "disagreement"}
    assert report.prediction == pytest.approx(0.40)


def test_multiple_choice_all_on(monkeypatch, tmp_path, all_on):
    q = MultipleChoiceQuestion(question_text="Which?", id_of_post=77, id_of_question=77, page_url="https://m/77",
                               resolution_criteria="One wins.", options=["A", "B", "C"])

    async def structure(*a, **kw):
        return PredictedOptionList(predicted_options=[PredictedOption(option_name=n, probability=p)
                                                      for n, p in (("A", .5), ("B", .3), ("C", .2))])
    bot, report, rec, _ = _run(monkeypatch, tmp_path, q, "A: 50%\nB: 30%\nC: 20%", structure)
    assert [round(o.probability, 3) for o in report.prediction.predicted_options] == [0.5, 0.3, 0.2]


def test_numeric_all_on_with_point_mass(monkeypatch, tmp_path, all_on):
    q = NumericQuestion(question_text="Inches of snow?", id_of_post=78, id_of_question=78, page_url="https://m/78",
                        resolution_criteria="Snow.", lower_bound=0.0, upper_bound=10.0, open_lower_bound=False,
                        open_upper_bound=True, unit_of_measure="in", cdf_size=101)

    async def structure(text, output_type, **kw):
        return [Percentile(percentile=p, value=v) for p, v in
                ((.1, 0.0), (.2, 0.0), (.4, .5), (.6, 2.0), (.8, 4.0), (.9, 6.0))]
    answer = "Percentile 10: 0\n...\nProbability above the upper bound: 3%\nProbability of exactly the lower bound: 35%"
    bot, report, rec, _ = _run(monkeypatch, tmp_path, q, answer, structure)
    assert "Probability of exactly the lower bound: XX%" in bot.forecasters["sol"].prompts[-1]
    cdf = [x.percentile for x in report.prediction.get_cdf()]
    assert cdf[1] == pytest.approx(0.35, abs=0.03)  # mass at the end of the first bin
