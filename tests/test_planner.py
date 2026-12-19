"""Crux planner: parsing, pooling, rotation, failure fallback, and the research prompt. No network."""
import asyncio

from bot import planner as P
from bot.dossiers import research_prompt
from forecasting_tools import BinaryQuestion


def q(pid=7):
    return BinaryQuestion(question_text="Will X happen?", id_of_post=pid, id_of_question=pid,
                          page_url=f"https://www.metaculus.com/questions/{pid}", resolution_criteria="X happens.")


class Llm:
    def __init__(self, reply=None, fail=False):
        self.reply, self.fail, self.prompts = reply, fail, []

    async def invoke(self, prompt):
        self.prompts.append(prompt)
        if self.fail:
            raise RuntimeError("down")
        return self.reply


def test_rotation_gives_each_model_the_lead():
    assert {P.planner_order(p)[0] for p in (3, 4, 5)} == {"sol", "opus", "gemini"}


def test_parse_caps_and_tolerates_markdown():
    text = "**CRUX:** a b c d e f g h\n- CRUX: second question here?\nCRUX: third question here?\nCRUX: fourth one here?"
    new, _ = P.parse_reply(text, "CRUX", 0)
    assert len(new) == 3 and new[0] == "a b c d e f g h"
    new, endorsed = P.parse_reply("ENDORSE: 2, 9\nADD: one more question?\nADD: two?? long enough\nADD: three?? too many", "ADD", 3)
    assert endorsed == [2] and len(new) == 2


def test_pooling_orders_by_backing_and_drops_rewordings():
    llms = {"sol": Llm("CRUX: Is the vote scheduled?\nCRUX: What do polls show?"),
            "opus": Llm("ENDORSE: 2\nADD: What do polls show!"),          # a rewording: dropped
            "gemini": Llm("ENDORSE: 2\nADD: Has the deadline moved?")}
    plan = asyncio.run(P.plan_cruxes(q(3), llms))  # 3 % 3 == 0: sol, opus, gemini
    assert [c["text"] for c in plan["cruxes"]] == ["What do polls show?", "Is the vote scheduled?",
                                                    "Has the deadline moved?"]
    assert plan["cruxes"][0]["backed_by"] == ["sol", "opus", "gemini"]
    assert "Is the vote scheduled?" in llms["opus"].prompts[0]  # later planners see the list


def test_failed_planner_is_skipped_and_next_one_leads():
    llms = {"sol": Llm(fail=True), "opus": Llm("CRUX: Is the vote scheduled?"), "gemini": Llm("NONE")}
    plan = asyncio.run(P.plan_cruxes(q(3), llms))
    assert "sol" in plan["errors"] and [c["text"] for c in plan["cruxes"]] == ["Is the vote scheduled?"]
    assert "CRUX:" in llms["opus"].prompts[0] and "Other planners" not in llms["opus"].prompts[0]


def test_research_prompt_unchanged_without_cruxes_and_extended_with_them():
    base = research_prompt(q())
    assert research_prompt(q(), []) == base and "8. Sources" not in base
    cr = [{"text": "Is the vote scheduled?"}, {"text": "What do polls show?"}]
    ext = research_prompt(q(), cr)
    assert "7. Question-specific research questions" in ext and "   a. Is the vote scheduled?" in ext
    assert "8. Sources: a list of URLs" in ext and "7. Sources" not in ext


def test_every_planner_sees_the_target_beside_the_original_criteria():
    replies = {"sol": "CRUX: Is the vote scheduled?", "opus": "ENDORSE: 1", "gemini": "ENDORSE: 1"}
    llms = {m: Llm(r) for m, r in replies.items()}
    asyncio.run(P.plan_cruxes(q(3), llms, "X, as certified by the state"))
    for llm in llms.values():
        assert "X, as certified by the state" in llm.prompts[0] and "Provisional target" in llm.prompts[0]
        assert "X happens." in llm.prompts[0]  # the original criteria stay
    assert "Provisional target" not in P.first_prompt(q(3)) + P.later_prompt(q(3), [])  # no target, no trace
