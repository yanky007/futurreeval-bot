# FutureEval forecasting bot

[![CI](https://github.com/yanky007/futurreeval-bot/actions/workflows/ci.yaml/badge.svg?branch=main)](https://github.com/yanky007/futurreeval-bot/actions/workflows/ci.yaml)

An LLM ensemble that forecasts real-world questions before they resolve. It runs unattended in two [Metaculus](https://www.metaculus.com/) bot competitions: the Fall 2026 [FutureEval tournament](https://www.metaculus.com/futureeval/) and MiniBench.

For each question, three frontier models decide what needs to be found out, and three researchers gather the evidence independently. The same three models then each read all of it and make their own forecast, and code checks, combines and posts the result.

```mermaid
flowchart TB
    Q([Open question]) --> T[Pin down the target]
    T --> N[Three models propose research questions]
    N --> R1[GPT web search]
    N --> R2[Gemini + Google Search]
    N --> R3[News + resolution page]
    R1 & R2 & R3 --> E[Three evidence dossiers]
    E --> F1[GPT forecast]
    E --> F2[Claude forecast]
    E --> F3[Gemini forecast]
    F1 & F2 & F3 --> D{Factual dispute?}
    D -- Yes --> S[Search again, redo forecasts]
    D -- No --> P[Combine]
    S --> P
    P --> M([Post to Metaculus])
```

## How it works

1. **Pin down the target.** A light model restates what exactly resolves the question: measure, units, time window, source, exceptions. Later stages treat this as provisional, and the original criteria take precedence.
2. **Plan the research.** With the target and the original criteria in hand, the three forecasting models propose the questions whose answers would most change the forecast. They take turns, in an order that rotates between questions: the first proposes up to three, and each later one endorses those it agrees with and adds up to two. Code pools the list, so no model edits another's questions. Every researcher answers them on top of a standard brief.
3. **Research.** Three dossiers are written independently: GPT with web search, Gemini with Google Search, and AskNews articles plus the resolution source's own page. Researchers may not forecast, and are told not to use Metaculus pages, which can show the community forecast. They label key claims as direct, proxy, stale or unavailable evidence.
4. **Forecast.** GPT-6.2 Sol, Claude Opus 5.5 and Gemini 4 Hydrogen each read every dossier. The reading order is a balanced shuffle, so each dossier comes first for exactly one model. Researchers are asked for evidence pointing each way, so they find some for every outcome, however unlikely. Each model therefore runs an evidence test before answering: it describes what today should look like if each outcome were coming, and counts only evidence that tells those worlds apart.
5. **Check.** A forecast that fails a consistency check in code, such as a stated probability that doesn't match the parsed one, gets one retry. If the three forecasts are unusually far apart, a classifier asks why. A factual dispute triggers one targeted search and a fresh round of forecasts. A difference in judgment is left alone, because averaging is the right response to it.
6. **Combine and post.** The forecast goes to Metaculus with the dossiers and each model's reasoning in a private comment. A full JSON log is saved for later analysis.

A failed source or model shrinks the ensemble instead of losing the question. A daily job reports any question that closed without a forecast.

## Combining the forecasts

| Question type | Method |
|---|---|
| Binary | Mean of the log-odds, $\hat p = \sigma\big(\tfrac1n\sum_i \log\tfrac{p_i}{1-p_i}\big)$, clipped to [0.02, 0.98], or [0.05, 0.95] if only one model succeeded |
| Multiple choice | Mean of the probabilities, with a small floor on every option |
| Numeric and date | Quantile averaging ([Lichtendahl, Grushka-Cockayne & Winkler 2013](https://doi.org/10.1287/mnsc.1120.1667)) inside the range, log-odds pooling for the mass beyond open bounds |

Numeric questions needed the most care:

- **Tails.** Averaging quantiles past an open bound returns the most extreme model's tail. Each model's probability beyond the bound is pooled like a binary forecast instead, and quantiles are averaged only inside the range.
- **Scale.** Quantiles are averaged in the question's own coordinate, so log-scaled questions are averaged in log space.
- **Point masses.** Percentiles can't express "40% chance of exactly zero". Models state such probabilities directly, and the code pins the distribution to them.

The code is in [`bot/postprocess.py`](bot/postprocess.py).

## Testing without tuning on open questions

Tournament rules bar looking at a forecast on an open question and then changing the bot to improve it. Changes are tested in other ways:

- **Offline tests** cover parsing, aggregation, retries and failure handling, with no API calls. They run on every push.
- **Replay.** [`scripts/replay.py`](scripts/replay.py) re-aggregates logged forecasts with the current code. A change to aggregation should move only the questions it was meant to move.
- **Reruns** forecast chosen unresolved questions again without posting, to compare two versions of the bot side by side.
- **Switches.** Each optional stage can be turned on or off without a code change ([`bot/features.py`](bot/features.py)). The original design, in which every model forecast from each dossier separately for nine forecasts per question, is still available this way.

## Status

Live for the Fall 2026 season. Too few questions have resolved to say how accurate the bot is, so there are no performance claims here yet. The design questions I'm still working through are in [`docs/OPEN_QUESTIONS.md`](docs/OPEN_QUESTIONS.md).

The live bot runs from `main`, so what you see here is what is forecasting. Changes are made on a branch and go live when they are merged.

## Code map

| Path | Contents |
|---|---|
| [`main.py`](main.py) | Entry point. `ThreeByThreeBot` runs the pipeline; the class above it is adapted from the Metaculus template |
| [`bot/target.py`](bot/target.py), [`bot/planner.py`](bot/planner.py) | The target, and the research questions |
| [`bot/dossiers.py`](bot/dossiers.py), [`bot/sources.py`](bot/sources.py) | Research and source handling |
| [`bot/cells.py`](bot/cells.py), [`bot/prompt_rules.py`](bot/prompt_rules.py) | Which model reads what, and the shared forecasting rules |
| [`bot/checks.py`](bot/checks.py) | Consistency and disagreement checks |
| [`bot/postprocess.py`](bot/postprocess.py) | Aggregation |
| [`bot/fact_sheet.py`](bot/fact_sheet.py) | Optional stage, currently off: statistics computed from the resolution source's data |
| [`bot/config.py`](bot/config.py), [`bot/features.py`](bot/features.py) | Models, limits and switches |
| [`scripts/`](scripts), [`tests/`](tests), [`docs/`](docs) | Operations, offline tests, notes |

## Run it

The offline tests need [uv](https://docs.astral.sh/uv/) but no API keys:

```bash
uv sync --locked
METACULUS_TOKEN=dummy uv run pytest -q -m "not network"
```

Forecasting makes paid API calls. [`docs/SETUP.md`](docs/SETUP.md) covers accounts, secrets, spending limits and going live.

## Credits

Designed and run by Yanky Landau, with Claude as a coding assistant. Built on Metaculus's [metac-bot-template](https://github.com/Metaculus/metac-bot-template) and [forecasting-tools](https://github.com/Metaculus/forecasting-tools). The template code (`bot_helpers.py` and parts of `main.py`) is theirs; everything else is under the [MIT License](LICENSE).
