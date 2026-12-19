"""MiniBench defaults, actual research brief, fallback and replay. No paid calls."""
import asyncio
import json
from unittest.mock import AsyncMock

import pytest
import main
import test_pipeline_offline as T
from bot import dossiers, features
from bot.target import build_target
from scripts.replay import replay


@pytest.mark.parametrize("failed", [False, True])
def test_minibench_research_through_forecast(monkeypatch, tmp_path, failed):
    for name in features.DEFAULTS:
        monkeypatch.delenv(name)
    assert {name for name, enabled in features.snapshot().items() if enabled} == {
        "TARGET_SPEC", "ONE_BY_THREE", "SANITY_CHECKS", "DISAGREEMENT_CHECK",
        "STATUS_QUO_PROCEDURE", "EVIDENCE_TEST", "POINT_MASS_QUESTION"
    }
    monkeypatch.chdir(tmp_path)
    q = T.question()
    bot = T.make_bot(monkeypatch, {"sol": 40, "opus": 40, "gemini": 40})
    bot.log_mode = "rerun"
    support = AsyncMock()
    support.invoke = AsyncMock(side_effect=TimeoutError if failed else None, return_value="Read X literally.")
    original_get = bot.get_llm
    monkeypatch.setattr(bot, "get_llm", lambda purpose="default", guarantee_type=None:
                        support if purpose == "parser" else original_get(purpose, guarantee_type))
    monkeypatch.setattr("bot.checks.model_flag", AsyncMock(return_value=None))
    monkeypatch.setattr(main, "build_dossiers", dossiers.build_dossiers)
    prompts = []

    async def research(q, cruxes, target):
        prompts.append(dossiers.research_prompt(q, cruxes, target))
        return "DIRECT observation"

    for key in dossiers.SOURCES:
        monkeypatch.setitem(dossiers.SOURCES, key, (key, research))
    models = list(bot.forecasters.values())
    for llm in models:
        monkeypatch.setattr(llm, "invoke", AsyncMock(wraps=llm.invoke))

    report = asyncio.run(bot.forecast_questions([q]))[0]
    assert report.prediction == pytest.approx(.4)
    support.invoke.assert_awaited_once()
    assert q.resolution_criteria in support.invoke.await_args.args[0]
    assert len(prompts) == 3
    for prompt in prompts:
        assert all(x in prompt for x in ("DIRECT", "PROXY", "STALE", "UNAVAILABLE", "observation date"))
    for prompt in prompts + [llm.invoke.await_args.args[0] for llm in models]:
        assert q.resolution_criteria in prompt
        assert ("Read X literally." in prompt) == (not failed)
    rec = json.loads(next((tmp_path / "logs").rglob("*.json")).read_text())
    assert rec["target_spec"] == ({"error": "TimeoutError"} if failed else {"text": "Read X literally."})
    assert rec["plan"] is None and rec["fact_sheet"] is None
    assert len(rec["members"]) == 3 and replay(rec)["diff"] < 1e-9


def test_empty_target_falls_back_to_original_criteria():
    support = AsyncMock()
    support.invoke.return_value = " "
    assert "error" in asyncio.run(build_target(T.question(), support))


def test_replay_multiple_choice_matches_by_name():
    def options(*pairs):
        return {"predicted_options": [{"option_name": name, "probability": p} for name, p in pairs]}

    rec = {"type": "MultipleChoiceQuestion", "forecast": options(("Y", .6), ("N", .4)),
           "members": [{"ok": True, "value": options(("N", .3), ("Y", .7))},
                       {"ok": True, "value": options(("Y", .5), ("N", .5))}, {"ok": False}]}
    assert replay(rec)["diff"] < 1e-9
    rec["forecast"] = options(("N", .6), ("Y", .4))
    assert replay(rec)["diff"] == pytest.approx(.2)


def test_replay_distinguishes_stated_mass_from_standardized_bins():
    from scripts.replay import boundary_audit

    rec = {"type": "DiscreteQuestion", "members": [
        {"ok": True, "reasoning": "Probability of exactly the lower bound: 55%"},
        {"ok": True, "reasoning": "Probability of exactly the lower bound: 50%"}],
        "forecast": [{"p": 0., "v": -.5}, {"p": .4, "v": .5}, {"p": 1., "v": 1.5}]}
    result = {"old": [0., .4, 1.], "new": [0., .45, 1.]}
    assert boundary_audit(rec, result) == ["at_lower stated [55.00%, 50.00%]  logged 40.00%  replay 45.00%"]
    rec["type"] = "NumericQuestion"
    assert boundary_audit(rec, result) == []
