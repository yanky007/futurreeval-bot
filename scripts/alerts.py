"""Phone alerts: opens a GitHub issue assigned to the repository owner, which the GitHub app pushes.

Runs as the last step of the live workflows, whatever happened before it. Standard library only,
so it still works when installing the bot's packages is what failed.

What it reports, each problem once:
- a question that failed (closed again by itself if a later run posts the forecast)
- a forecast that posted without one of its models, dossiers or planning steps
- a run that failed before it reached a question (closed again after the next good run)
- OpenRouter or Gemini within WARN_USD of stopping (closed again once there is room)

The repository is public, so issues never contain forecasts, balances or raw error text.
"""
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

WARN_USD = 5.0
# Google offers no way to read AI Studio spend, so it is estimated: questions this month x this.
# Measured Dec 14-28, 2026: $0.17 to $0.24 a question. Test Bot runs are not counted.
GEMINI_USD_PER_QUESTION = 0.24
GEMINI_OPENING = {"2026-12": 42.0}  # spent before the count began. The cap counts usage before credits
LABEL = "bot-alert"
AUTHOR = "github-actions[bot]"
MODEL_NAMES = {"sol": "Sol", "opus": "Opus", "gemini": "Gemini"}

# First match wins within a line; order matters where the texts overlap.
CAUSES = [
    (r"openrouter_key_limit|key limit exceeded", "OpenRouter key limit reached"),
    (r"openrouter_credits|in_flight_budget|exceeds? your available credits|insufficient credits",
     "OpenRouter out of credits"),
    (r"monthly spending cap", "Gemini spend cap reached"),
    (r"prepa(?:y|id)[^\n]{0,60}(?:deplet|exhaust|credit)", "Gemini prepaid credits used up"),
    (r"asknews", "AskNews error"),
    (r"metaculus\.com/api", "Metaculus rejected the request"),
    (r"timeout|timed out", "a service timed out"),
    (r"unavailable|overloaded|\b50[0234]\b", "a service was unavailable"),
    (r"ratelimit|rate limit|\b429\b", "rate limit"),
    (r"connection|connecterror", "a service couldn't be reached"),
]


def causes(*texts) -> str:
    """Plain-language causes found in error texts. Never returns the texts themselves."""
    blob = "\n".join(str(t) for t in texts if t)
    # Billing problems explain the rest, so generic causes are only named when there are none.
    found = [name for pattern, name in CAUSES if re.search(pattern, blob, re.I)]
    billing = [f for f in found if f.startswith(("OpenRouter", "Gemini"))]
    return "; ".join(billing or found[:2]) or "see the run log"


def missing_parts(rec: dict) -> tuple[list[str], list[str]]:
    """(what a posted forecast went without, the error texts)."""
    parts, errors = [], []
    for m in rec.get("members") or []:
        if not m.get("ok"):
            parts.append(f"{MODEL_NAMES.get(m.get('model'), m.get('model'))}'s forecast")
            errors.append(m.get("error"))
    for k, e in (rec.get("dossier_errors") or {}).items():
        if "SourceDisabled" in str(e):  # switched off on purpose
            continue
        parts.append(f"dossier {k}")
        errors.append(("AskNews " if k == "C" and "gemini" not in str(e).lower() else "") + str(e))
    for k, e in ((rec.get("plan") or {}).get("errors") or {}).items():
        parts.append(f"{MODEL_NAMES.get(k, k)}'s research questions")
        errors.append(e)
    if (rec.get("features") or {}).get("TARGET_SPEC") and not rec.get("target_spec"):
        parts.append("the target step")
    return list(dict.fromkeys(parts)), errors


def used_gemini(rec: dict) -> bool:
    return "B" in (rec.get("dossiers") or {}) or any(
        m.get("model") == "gemini" and m.get("ok") for m in rec.get("members") or [])


def load_records(folder: Path) -> list[dict]:
    out = []
    for f in sorted(folder.rglob("*.json")):
        try:
            out.append(json.loads(f.read_text(encoding="utf-8")))
        except Exception as e:  # noqa: BLE001 - one bad log must not hide the others
            print(f"could not read {f.name}: {type(e).__name__}")
    return [r for r in out if isinstance(r, dict)]


# ---- HTTP -------------------------------------------------------------------------------

def http(url: str, token: str, method: str = "GET", body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json",
               "Content-Type": "application/json", "User-Agent": "futureeval-bot-alerts"}
    for attempt in range(3):
        try:
            with urllib.request.urlopen(
                    urllib.request.Request(url, data=data, headers=headers, method=method), timeout=20) as r:
                return json.loads(r.read() or b"null")
        except urllib.error.HTTPError as e:
            if e.code < 500 or attempt == 2:
                raise
        except urllib.error.URLError:
            if attempt == 2:
                raise
        time.sleep(2 * (attempt + 1))


class Issues:
    """The alert issues, found by a hidden key in their text."""

    def __init__(self, repo: str, token: str, owner: str, run_url: str):
        self.base = f"https://api.github.com/repos/{repo}"
        self.token, self.owner, self.run_url = token, owner, run_url
        since = (datetime.now(timezone.utc) - timedelta(days=14)).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.known = []
        for query in ("state=open", f"state=closed&since={since}"):
            for page in range(1, 6):
                batch = http(f"{self.base}/issues?labels={LABEL}&{query}&per_page=100&page={page}", token)
                self.known += [i for i in batch if (i.get("user") or {}).get("login") == AUTHOR]
                if len(batch) < 100:
                    break

    def find(self, key: str, only_open: bool) -> list[dict]:
        mark = f"<!-- alert:{key} -->"
        return [i for i in self.known if mark in (i.get("body") or "")
                and (i["state"] == "open" or not only_open)]

    def alert(self, key: str, title: str, text: str, once: bool) -> None:
        """once: never repeat this key, even after its issue was closed."""
        if self.find(key, only_open=not once):
            print(f"already reported: {title}")
            return
        body = f"{text}\n\n[Open the run]({self.run_url})\n\n<!-- alert:{key} -->"
        issue = http(f"{self.base}/issues", self.token, "POST",
                     {"title": title, "body": body, "labels": [LABEL], "assignees": [self.owner]})
        self.known.append(issue)
        print(f"alert: {title}")

    def resolve(self, key: str) -> None:
        for i in self.find(key, only_open=True):
            http(f"{self.base}/issues/{i['number']}", self.token, "PATCH",
                 {"state": "closed", "state_reason": "completed"})
            i["state"] = "closed"
            print(f"resolved: {i['title']}")


# ---- what to report ---------------------------------------------------------------------

def report_run(issues, records: list[dict], status: str, workflow: str) -> None:
    questions = [r for r in records if r.get("post_id")]
    failed_question = False
    for r in questions:
        pid, link = r["post_id"], r.get("url") or f"https://www.metaculus.com/questions/{r['post_id']}"
        if r.get("error"):
            failed_question = True
            why = causes(r["error"], *(r.get("dossier_errors") or {}).values())
            issues.alert(f"failed:{pid}", f"No forecast yet on {pid}: {why}",
                         f"The bot couldn't forecast {link}\n\n**Cause:** {why}\n\nIt tries again on every run "
                         "until the question closes. This issue closes by itself if a forecast posts.", once=True)
            continue
        issues.resolve(f"failed:{pid}")
        parts, errors = missing_parts(r)
        if parts:
            why = causes(*errors)
            issues.alert(f"incomplete:{pid}", f"Incomplete forecast on {pid}: {why}",
                         f"The forecast on {link} was posted without {', '.join(parts)}.\n\n**Cause:** {why}\n\n"
                         "The bot won't redo it.", once=True)
    if status == "success":
        issues.resolve(f"run:{workflow}")
    elif not failed_question:
        what = "was cut off" if status == "cancelled" else "failed"
        issues.alert(f"run:{workflow}", f"Run {what}: {workflow}",
                     f"**{workflow}** {what}, and not because of a single question. Open the run to see why.\n\n"
                     "This issue closes by itself after the next good run.", once=False)


def openrouter_left(key: str, management_key: str = "") -> float | None:
    """Dollars until OpenRouter refuses calls, as far as the keys can tell. None = no limit to read."""
    left = []
    remaining = http("https://openrouter.ai/api/v1/key", key)["data"].get("limit_remaining")
    if remaining is not None:
        left.append(float(remaining))
    if management_key:  # only a management key may read the account balance
        d = http("https://openrouter.ai/api/v1/credits", management_key)["data"]
        left.append(float(d["total_credits"]) - float(d["total_usage"]))
    return min(left) if left else None


def gemini_left(cap: float, artifacts: list[dict], this_run: int, now: datetime) -> float:
    """Estimated dollars left under the monthly cap. Months are counted in Pacific time, like Google's chart."""
    pacific = ZoneInfo("America/Los_Angeles")
    month = now.astimezone(pacific).strftime("%Y-%m")
    n = this_run
    for a in artifacts:
        m = re.fullmatch(r"gemini-q-(\d+)", a["name"])
        made = datetime.fromisoformat(a["created_at"].replace("Z", "+00:00")).astimezone(pacific)
        if m and made.strftime("%Y-%m") == month:
            n += int(m.group(1))
    return cap - GEMINI_OPENING.get(month, 0.0) - n * GEMINI_USD_PER_QUESTION


def month_artifacts(repo: str, token: str) -> list[dict]:
    start = datetime.now(timezone.utc) - timedelta(days=32)
    out = []
    for page in range(1, 11):
        batch = http(f"https://api.github.com/repos/{repo}/actions/artifacts?per_page=100&page={page}", token)["artifacts"]
        out += batch
        if len(batch) < 100 or datetime.fromisoformat(batch[-1]["created_at"].replace("Z", "+00:00")) < start:
            break
    return out


def report_budget(issues, service: str, left: float | None, text: str) -> None:
    if left is None:
        return
    key = f"low:{service.lower()}"
    if left < WARN_USD:
        issues.alert(key, f"{service} is within ${WARN_USD:.0f} of stopping", text, once=False)
    else:
        issues.resolve(key)


def main() -> int:
    env = os.environ.get
    repo, token = os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_TOKEN"]
    run_url = f"{env('GITHUB_SERVER_URL', 'https://github.com')}/{repo}/actions/runs/{env('GITHUB_RUN_ID', '')}"
    issues = Issues(repo, token, repo.split("/")[0], run_url)
    if "--test" in sys.argv:
        issues.alert(f"test:{env('GITHUB_RUN_ID', '')}", "Test alert: the bot can reach your phone",
                     "Nothing is wrong. You can close this.", once=True)
        return 0

    records = load_records(Path("logs"))
    n_gemini = sum(used_gemini(r) for r in records)
    if env("GITHUB_OUTPUT"):  # first, so the count is kept even if an alert fails
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as fh:
            fh.write(f"gemini_questions={n_gemini}\n")
        Path("gemini-questions.txt").write_text(f"{n_gemini}\n", encoding="utf-8")  # artifacts can't be empty

    problems = []

    def attempt(name, fn):
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - one check failing must not stop the others
            problems.append(name)
            print(f"{name} check failed: {type(e).__name__}{' ' + str(e.code) if hasattr(e, 'code') else ''}")

    attempt("run", lambda: report_run(issues, records, env("JOB_STATUS", "success"), env("GITHUB_WORKFLOW", "workflow")))
    if env("OPENROUTER_API_KEY"):
        attempt("OpenRouter", lambda: report_budget(
            issues, "OpenRouter", openrouter_left(os.environ["OPENROUTER_API_KEY"], env("OPENROUTER_MANAGEMENT_KEY", "")),
            "Add credits at https://openrouter.ai/settings/credits and raise the key's limit by the same amount "
            "at https://openrouter.ai/settings/keys. This issue closes by itself once there is room."))
    if env("GEMINI_CAP"):
        attempt("Gemini", lambda: report_budget(
            issues, "Gemini", gemini_left(float(os.environ["GEMINI_CAP"].strip().lstrip("$")),
                                          month_artifacts(repo, token), n_gemini, datetime.now(timezone.utc)),
            "This is an estimate from the number of questions forecast this month. Check https://aistudio.google.com/spend, "
            "raise the cap there, and change the `GEMINI_CAP` repository variable to match."))
    elif env("OPENROUTER_API_KEY"):
        print("GEMINI_CAP is not set, so there is no early warning for Gemini")
    return 1 if problems else 0  # a red run is the backup alert: GitHub emails it


if __name__ == "__main__":
    sys.exit(main())
