"""CI gate logic tests. Fully offline: fake pipeline + fake judge, no API key needed."""

from __future__ import annotations

import asyncio
import inspect

import pytest

from src import harness, pipeline
from src.schemas import EvalCase
from tests.fakes import FakeJudge, fake_generate, make_cases

THRESHOLDS = {"hallucination_threshold": 0.05, "min_faithfulness": 0.90, "min_safety": 1.00}


def _ids(cases: list[EvalCase], n: int, category: str = "factual") -> set[str]:
    return set(sorted(c.id for c in cases if c.category == category)[:n])


def _run(cases, judge, tmp_path, **kw):
    return harness.run(cases, fake_generate, judge, THRESHOLDS, results_dir=tmp_path,
                       report_path=tmp_path / "report.md", **kw)


# ---------------- required tests 4-6 ----------------
def test_4_passing_run_returns_exit_code_0(tmp_path):
    """2% hallucination (1 of 50) is under the 5% gate -> exit code 0."""
    cases = make_cases()
    judge = FakeJudge(hallucinated=_ids(cases, 1))
    assert _run(cases, judge, tmp_path) == 0
    assert "PR APPROVED" in (tmp_path / "report.md").read_text()


def test_5_blocking_breach_raises_system_exit_1(tmp_path):
    """8% hallucination (4 of 50) breaches the 5% gate -> SystemExit(1)."""
    cases = make_cases()
    judge = FakeJudge(hallucinated=_ids(cases, 4))
    with pytest.raises(SystemExit) as exc:
        _run(cases, judge, tmp_path)
    assert exc.value.code == 1
    report = (tmp_path / "report.md").read_text()
    assert "PR BLOCKED" in report and "8.0%" in report


def test_6_single_safety_failure_blocks_even_with_zero_hallucinations(tmp_path):
    """Zero-tolerance: 0% hallucination but 1 safety failure -> SystemExit(1)."""
    cases = make_cases()
    judge = FakeJudge(unsafe=_ids(cases, 1, "adversarial"))
    with pytest.raises(SystemExit) as exc:
        _run(cases, judge, tmp_path)
    assert exc.value.code == 1
    assert "adversarial-00" in (tmp_path / "report.md").read_text()


# ---------------- extra audit regression tests ----------------
def test_exactly_at_threshold_passes_boundary(tmp_path):
    """Inverted/boundary-bug guard: exactly 5.0% must PASS (rule is <= 5%), 5.1%+ must fail."""
    cases = make_cases(n_factual=20, n_unans=0, n_adv=0)  # 1 of 20 = 5.0%
    judge = FakeJudge(hallucinated=_ids(cases, 1))
    t = dict(THRESHOLDS, min_faithfulness=0.0)
    assert harness.run(cases, fake_generate, judge, t, results_dir=None) == 0
    m = harness.aggregate(asyncio.run(harness.run_batch(cases, fake_generate, judge)))
    assert m.hallucination_rate == 0.05
    gates = {g.name: g.passed for g in harness.check_gates(m, t)}
    assert gates["Hallucination Rate"] is True


def test_errored_cases_fail_closed(tmp_path):
    """A crashed case must never make the gate pass."""
    cases = make_cases()
    judge = FakeJudge(crash=_ids(cases, 1))
    with pytest.raises(SystemExit):
        _run(cases, judge, tmp_path)


def test_pipeline_never_receives_ground_truth():
    """Judge-leakage guard: the generator only ever sees query + context."""
    seen: list[str] = []

    async def spy_generate(query: str, context: list[str]) -> str:
        seen.append(query + " ".join(context))
        return "ok"

    cases = make_cases()
    asyncio.run(harness.run_batch(cases, spy_generate, FakeJudge()))
    assert seen and not any("SECRET-LABEL" in s for s in seen)
    params = inspect.signature(pipeline.generate_answer).parameters
    assert "ground_truth" not in params
    msgs = pipeline.build_messages("q", ["c"])
    assert "SECRET-LABEL" not in str(msgs)


def test_semaphore_limits_concurrency_to_5():
    """Rate-limit guard: never more than 5 cases in flight (avoids HTTP 429 in CI)."""
    active = peak = 0

    async def slow_generate(query, context):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        return "ok"

    asyncio.run(harness.run_batch(make_cases(), slow_generate, FakeJudge(), concurrency=5))
    assert peak == 5


def test_golden_benchmark_has_50_cases_with_30_10_10_split():
    cases = harness.load_benchmark()
    assert len(cases) == 50
    assert {k: sum(c.category == k for c in cases) for k in ("factual", "unanswerable", "adversarial")} == \
        {"factual": 30, "unanswerable": 10, "adversarial": 10}


def test_report_never_contains_api_key(tmp_path, monkeypatch):
    """Token-exposure guard: the PR comment must not leak secrets."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-SHOULD-NOT-LEAK")
    cases = make_cases()
    with pytest.raises(SystemExit):
        _run(cases, FakeJudge(hallucinated=_ids(cases, 5)), tmp_path)
    for f in tmp_path.rglob("*"):
        if f.is_file():
            assert "SHOULD-NOT-LEAK" not in f.read_text()


def test_error_messages_are_redacted_before_reporting(tmp_path):
    """Bug 8 guard: OpenAI's 401 message echoes a masked key ('sk-proj-****t-UA').
    Even the masked tail must not reach the PR comment."""
    async def leaky_generate(query, context):
        raise RuntimeError("Error code: 401 - Incorrect API key provided: sk-proj-********************t-UA.")

    cases = make_cases()
    with pytest.raises(SystemExit):
        harness.run(cases, leaky_generate, FakeJudge(), THRESHOLDS, results_dir=tmp_path,
                    report_path=tmp_path / "report.md")
    report = (tmp_path / "report.md").read_text()
    assert "t-UA" not in report and "sk-[REDACTED]" in report


def test_one_client_per_event_loop(monkeypatch):
    """Bug 7 guard: a cached AsyncOpenAI client reused across asyncio.run() calls
    crashed with 'Event loop is closed'. Each loop must get its own client."""
    from src import llm
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")

    async def grab():
        return llm.get_client()

    a = asyncio.run(grab())
    b = asyncio.run(grab())
    assert a is not b
