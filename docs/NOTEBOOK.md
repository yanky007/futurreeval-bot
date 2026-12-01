# Notebook

Dated observations about the bot's behaviour: things noticed, not yet acted on. Newest first.
Each entry says what was seen, what might explain it, and its status. Tournament rule: only
operational fixes while a question is open; content observations wait until it resolves.

---

## 2026-12-01: Net-worth ≥4× question (43325, testing area): Opus and Gemini didn't move

**Observation (Yanky).** Compared with the Nov 25 run, the Opus and Gemini forecasts barely
changed, even though:
- about 20% less time remains before the deadline, and
- (Yanky's read, not yet checked) Trump Media (DJT) went somewhat haywire over the past week,
  which should make the most plausible (though still implausible) route, a DJT spike, even less
  plausible.

| Cell | Nov 25 (A / B / C) | Dec 1 (A / B; C off) |
|---|---|---|
| Sol | 5 / 3 / 6 | 3 / 1 |
| Opus | 2 / 1 / 1 | 2 / 2 |
| Gemini | 4 / 2 / 3 | 4 / 2 |

Combined: ~3% on Nov 25 (median of 9) → 2.14% on Dec 1 (log-odds mean of 6).
Run logs: Nov 25 `45545023361`, Dec 1 `46610152842`.

**Possible contributors (to check, not conclusions):**
- **Whole-percent outputs.** The binary prompt asks for `Probability: ZZ%`, and every cell
  answered in whole percents. At 1–4% that grid is coarse (1% → 2% doubles the odds), so a
  real update could be smaller than one step.
- **What the dossiers saw.** Both Dec 1 dossiers discuss DJT and the Dec 14 DJT–TAE merger vote;
  whether they reflect last week's DJT moves hasn't been checked.
- **Confounds.** Sol changed model (6.1 → 6.2) and row C was off, so the Sol drop and the
  combined change aren't clean comparisons.

**Status:** no process change. Revisit when the question resolves.
