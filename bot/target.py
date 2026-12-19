"""One provisional reading of the resolution criteria per question."""
import asyncio

from forecasting_tools import clean_indents


def target_prompt(q) -> str:
    return clean_indents(f"""
        Extract the resolution target from the question below. Do not forecast or research.
        In at most 120 words give the exact measure or event, units, comparison (including
        equality), observation window and time zone, and resolution source. Preserve any
        exception that could change the answer. Mark missing or ambiguous details explicitly.
        The criteria and fine print govern. Keep the observation window distinct from the
        forecast close and the scheduled resolution date.

        Question: {q.question_text}
        Options: {getattr(q, 'options', None)}
        Units: {getattr(q, 'unit_of_measure', None)}
        Resolution criteria: {q.resolution_criteria}
        Fine print: {q.fine_print}
        Background: {q.background_info}
        Forecast close: {q.close_time}
        Scheduled resolution: {q.scheduled_resolution_time}
        """)


async def build_target(q, llm) -> dict:
    """Use the same paced support model as the parser. Failure leaves the original criteria."""
    try:
        text = (await asyncio.wait_for(llm.invoke(target_prompt(q)), timeout=90)).strip()
        if not text or len(text) > 2000:
            return {"error": "empty or oversized target"}
        return {"text": text}
    except Exception as exc:
        return {"error": type(exc).__name__}


def target_block(text: str) -> str:
    if not text:
        return ""
    return ("Provisional target. Check it against the original criteria and fine print, "
            "which take precedence.\n" + text)
