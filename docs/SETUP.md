# Setup and operation

How to run your own copy on GitHub Actions. Nothing needs to be installed locally.

**Every forecast makes paid API calls.** The workflows limit how many questions and requests run, but they are not a spending cap. Set limits with each provider first.

## 1. Accounts

| Account | Used for | Repository secret |
|---|---|---|
| [Metaculus bot](https://www.metaculus.com/futureeval/participate/) | Reading questions and posting forecasts. Complete the participation form too | `METACULUS_TOKEN` |
| [OpenRouter](https://openrouter.ai/keys) | GPT, Claude and the light parser model. Set a credit limit on the key | `OPENROUTER_API_KEY` |
| [Google AI Studio](https://aistudio.google.com) | Gemini. Use a key from a project with billing, and set a monthly spend cap | `GEMINI_API_KEY` |
| [AskNews](https://my.asknews.app) (optional) | News search for the third dossier. Without it, the bot uses the other two | `ASKNEWS_CLIENT_ID` and `ASKNEWS_SECRET`, or `ASKNEWS_API_KEY` |

## 2. Repository

1. Under **Settings → Secrets and variables → Actions**, add the secrets above.
2. On the **Variables** tab, add `LIVE` with the value `false`. The tournament workflows and the daily check skip themselves until it is `true`.
3. Push the code. **CI** should pass: it runs offline, with no keys.
4. In your GitHub notification settings, turn on email for failed workflows. A failed run is the bot's alarm.

The live workflows run the code on `main`, so anything merged there goes live at the next run.

## 3. Test

Run **Actions → Test Bot**, with **Allow paid API calls** ticked:

1. **`probe`** calls every model and research source once. Each line should start with `OK`, or `SKIP` for AskNews, which is off in tests by default. If a model isn't found, correct its ID in `bot/config.py`.
2. **`test_questions`** forecasts one question in Metaculus's unscored testing area. Check that the forecast and its private comment appeared on Metaculus, and look at the actual charges with each provider.

`rerun` forecasts the listed questions again without posting, to compare versions. `compare` researches each listed question once and forecasts it with one switch off and then on (the evidence test by default), also without posting.

## 4. Go live

Set `LIVE` to `true`, then start both tournament workflows once by hand. From then on they run on a schedule, and skip questions the bot has already forecast.

## Operating it

- **Changes.** Work on a separate branch, and try it there with **Test Bot** before merging it into `main`.
- **Tournament rules.** While a question is open, fix only operational faults such as crashes. Don't read an open question's forecast and then change the bot to improve it.
- **Missed questions.** The daily check fails, and so sends an email, if a question closed in the last 36 hours without a forecast.
- **Logs.** Each run saves one JSON file per question as an artifact, kept for 90 days. On a public repository any signed-in GitHub user can download them.
- **Queueing.** The paid workflows share one concurrency group, because they share the parser model's rate limit. GitHub keeps only one pending run per group, so a queued run can be replaced by a newer one. Its questions are picked up by the next run.

### Phone alerts

The live workflows end with `scripts/alerts.py`. It opens an issue assigned to the repository owner, and the GitHub app pushes it to their phone, when:

- a question fails, or a run fails before reaching one
- a forecast posts without one of its models, dossiers or planning steps
- OpenRouter or Gemini is within $5 of stopping

Each problem is reported once. Failures and low budgets close by themselves when fixed. On a public repository anyone can see the issues, so they never contain forecasts or balances. Run **Actions → Test phone alert** to check that they arrive.

- **OpenRouter:** the check reads what is left on the key, so the key needs a limit. Raise it by the same amount whenever you add credits. To have the account balance checked too, add a management key as the secret `OPENROUTER_MANAGEMENT_KEY`.
- **Gemini:** add the repository variable `GEMINI_CAP` with the monthly cap from AI Studio, such as `50`, and change it whenever you change the cap. Google doesn't share the spend, so it is estimated from the number of questions this month. Test Bot runs aren't counted.

### Backup trigger

GitHub's scheduler sometimes drops runs. An outside scheduler such as [cron-job.org](https://cron-job.org) can start them too:

- **Token:** a fine-grained GitHub token for this repository only, with **Actions: Read and write** and nothing else.
- **Request:** `POST https://api.github.com/repos/<owner>/<repo>/actions/workflows/run_bot_on_tournament.yaml/dispatches`, with the body `{"ref":"main"}`. Use a second job for `run_bot_on_minibench.yaml`.
- **Headers:** `Authorization: Bearer <token>`, `Accept: application/vnd.github+json`, `X-GitHub-Api-Version: 2022-11-28`.

A working request returns HTTP 204. The URL contains the repository's name, so update it if you rename the repository.

### Season changeover

The Fall 2026 season ends on January 6, 2027. Set `LIVE` to `false`, then update `forecasting-tools` to the new season's version. `tests/test_season_ids.py` fails in CI when the season IDs change, as a reminder to check them. Run both tests from step 3 again before going live.
