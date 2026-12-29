from datetime import datetime, timezone

import pytest

from scripts import alerts

OR_CREDITS = 'APIError: OpenrouterException - {"error":{"message":"This request would exceed your available credits given your current in-flight requests.","code":402,"metadata":{"limit_source":"openrouter_in_flight_budget"}},"user_id":"user_secret"}'
OR_KEY = 'APIError: OpenrouterException - {"error":{"message":"This request requires more credits","code":402,"metadata":{"limit_source":"openrouter_key_limit"}}}'
GEM = "ClientError: 429 RESOURCE_EXHAUSTED. Your project has exceeded its monthly spending cap."


class Fake(alerts.Issues):
    def __init__(self, known=()):
        self.base, self.token, self.owner, self.run_url = "https://api.github.com/repos/o/r", "t", "o", "run"
        self.known = list(known)

    def open(self):
        return [i["title"] for i in self.known if i["state"] == "open"]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def fake(url, token, method="GET", body=None):
        assert method in ("POST", "PATCH")
        return {**(body or {}), "state": "open", "number": 1, "user": {"login": alerts.AUTHOR}}
    monkeypatch.setattr(alerts, "http", fake)


def rec(pid=1, **kw):
    ok = [{"model": m, "ok": True} for m in ("sol", "opus", "gemini")]
    return {"post_id": pid, "url": f"https://www.metaculus.com/questions/{pid}", "forecast": 0.4242, "members": ok,
            "dossiers": {"A": "", "B": "", "C": ""}, "dossier_errors": {}, "plan": {"errors": {}},
            "features": {"TARGET_SPEC": True}, "target_spec": {"text": "x"}, **kw}


def test_a_complete_forecast_is_silent():
    i = Fake()
    alerts.report_run(i, [rec()], "success", "W")
    assert i.known == []


def test_failure_alerts_once_and_closes_when_the_forecast_posts():
    i = Fake()
    bad = rec(7, error="ExceptionGroup: all failed", members=[], dossiers={}, dossier_errors={"A": OR_CREDITS, "B": GEM})
    for _ in range(3):
        alerts.report_run(i, [bad], "failure", "W")
    assert i.open() == ["No forecast yet on 7: OpenRouter out of credits; Gemini spend cap reached"]
    alerts.report_run(i, [rec(7)], "success", "W")
    assert i.open() == []


def test_incomplete_forecast_names_what_was_missing_and_leaks_nothing():
    i = Fake()
    members = [{"model": "sol", "ok": False, "error": OR_KEY}, {"model": "opus", "ok": True}, {"model": "gemini", "ok": True}]
    alerts.report_run(i, [rec(8, members=members, dossier_errors={"A": OR_CREDITS})], "success", "W")
    assert i.open() == ["Incomplete forecast on 8: OpenRouter key limit reached; OpenRouter out of credits"]
    body = i.known[0]["body"]
    assert "Sol's forecast, dossier A" in body
    assert "user_secret" not in body and "0.4242" not in body
    i.known[0]["state"] = "closed"  # closing it doesn't bring it back
    alerts.report_run(i, [rec(8, members=members)], "success", "W")
    assert len(i.known) == 1


def test_a_source_switched_off_is_not_a_problem():
    i = Fake()
    alerts.report_run(i, [rec(dossier_errors={"C": "SourceDisabled: AskNews disabled"})], "success", "W")
    assert i.known == []


def test_run_that_failed_before_any_question_can_alert_again_after_a_good_run():
    i = Fake()
    alerts.report_run(i, [], "failure", "W")
    alerts.report_run(i, [], "failure", "W")
    assert i.open() == ["Run failed: W"]
    alerts.report_run(i, [], "success", "W")
    assert i.open() == []
    alerts.report_run(i, [], "cancelled", "W")
    assert i.open() == ["Run was cut off: W"]


def test_budget_alert_opens_below_five_and_closes_above():
    i = Fake()
    alerts.report_budget(i, "OpenRouter", 5.01, "")
    alerts.report_budget(i, "OpenRouter", None, "")
    assert i.known == []
    alerts.report_budget(i, "OpenRouter", 4.99, "")
    alerts.report_budget(i, "OpenRouter", 1, "")
    assert i.open() == ["OpenRouter is within $5 of stopping"]
    alerts.report_budget(i, "OpenRouter", 20, "")
    assert i.open() == []


def test_openrouter_uses_the_lower_of_key_limit_and_balance(monkeypatch):
    def fake(url, token, *a):
        return {"data": {"limit_remaining": 12.0}} if url.endswith("/key") else {"data": {"total_credits": 30, "total_usage": 26}}
    monkeypatch.setattr(alerts, "http", fake)
    assert alerts.openrouter_left("k") == 12
    assert alerts.openrouter_left("k", "m") == 4
    monkeypatch.setattr(alerts, "http", lambda *a: {"data": {"limit_remaining": None}})
    assert alerts.openrouter_left("k") is None


def test_gemini_estimate_counts_only_this_month_in_pacific_time():
    arts = [{"name": "gemini-q-10", "created_at": "2027-02-03T00:00:00Z"},
            {"name": "gemini-q-99", "created_at": "2027-02-01T05:00:00Z"},  # still January in California
            {"name": "logs-123", "created_at": "2027-02-03T00:00:00Z"}]
    left = alerts.gemini_left(50, arts, 2, datetime(2027, 2, 5, tzinfo=timezone.utc))
    assert left == pytest.approx(50 - 12 * alerts.GEMINI_USD_PER_QUESTION)


def test_issues_by_other_people_are_ignored(monkeypatch):
    mine = {"state": "open", "body": "<!-- alert:low:gemini -->", "user": {"login": alerts.AUTHOR}}
    theirs = {**mine, "user": {"login": "stranger"}}
    monkeypatch.setattr(alerts, "http", lambda url, token: [mine, theirs] if "state=open" in url else [])
    assert alerts.Issues("o/r", "t", "o", "run").known == [mine]
