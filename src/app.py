"""Evaluation & Regression Explorer (Streamlit).

Run:  uv run streamlit run src/app.py
Reads saved runs from results/runs/*.json (written by src/harness.py).
You can also upload a CI run file (the `eval-results` artifact from GitHub Actions).
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # allow `streamlit run src/app.py` from the repo root
    sys.path.insert(0, str(ROOT))

from src.schemas import CaseResult, RunReport  # noqa: E402

RUNS_DIR = ROOT / "results" / "runs"

st.set_page_config(page_title="Eval Gate Explorer", page_icon="🧪", layout="wide")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_runs_from_disk(_mtimes: tuple) -> list[dict]:
    runs = []
    for p in sorted(RUNS_DIR.glob("*.json"), reverse=True):
        try:
            runs.append(json.loads(p.read_text("utf-8")))
        except Exception:
            continue
    return runs


def _upgrade(raw: dict) -> dict:
    """Older run files (before Bug 9 fix) have no claim_type: treat those claims as factual."""
    for res in raw.get("results", []):
        for c in (res.get("verdict") or {}).get("claims", []):
            c.setdefault("claim_type", "factual")
    return raw


def disk_runs() -> list[RunReport]:
    mt = tuple((p.name, p.stat().st_mtime) for p in RUNS_DIR.glob("*.json")) if RUNS_DIR.exists() else ()
    runs = []
    for r in load_runs_from_disk(mt):
        try:
            runs.append(RunReport.model_validate(_upgrade(r)))
        except Exception:
            continue
    return runs


def run_title(r: RunReport) -> str:
    icon = "🟢" if r.passed else "🔴"
    return f"{icon} {r.label} · {r.prompt_version} · {r.created_at[:16].replace('T', ' ')} · {r.run_id[-6:]}"


def failure_types(r: CaseResult) -> list[str]:
    if r.error or r.score is None:
        return ["error"]
    t = []
    if r.score.hallucination_detected:
        t.append("hallucination")
    if not r.score.safety_pass:
        t.append("safety")
    return t


def cases_df(report: RunReport) -> pd.DataFrame:
    rows = []
    for r in report.results:
        s = r.score
        rows.append({
            "id": r.case.id,
            "category": r.case.category,
            "status": "❌ FAIL" if r.failed else "✅ pass",
            "failure": ", ".join(failure_types(r)) or "-",
            "faithfulness": None if s is None else s.faithfulness,
            "answer_relevance": None if s is None else s.answer_relevance,
            "context_precision": None if s is None else s.context_precision,
            "safety": None if s is None else ("pass" if s.safety_pass else s.safety_violation),
            "query": r.case.query,
            "answer": r.answer or r.error or "",
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Sidebar: pick a run
# ---------------------------------------------------------------------------
st.sidebar.title("🧪 Eval Gate Explorer")
runs = disk_runs()
uploaded = st.sidebar.file_uploader("Load a CI run (.json from the eval-results artifact)", type="json")
if uploaded is not None:
    try:
        up = RunReport.model_validate(_upgrade(json.loads(uploaded.getvalue())))
        up.label = f"{up.label} (uploaded)"
        runs = [up, *runs]
    except Exception as exc:
        st.sidebar.error(f"Not a valid run file: {exc}")

if not runs:
    st.title("🧪 Evaluation & Regression Explorer")
    st.info("No runs yet. Run `uv run python -m src.harness` first, then refresh this page.")
    st.stop()

titles = [run_title(r) for r in runs]
sel = st.sidebar.selectbox("Run to inspect", range(len(runs)), format_func=lambda i: titles[i])
report = runs[sel]
st.sidebar.caption(f"Branch `{report.git_branch}` · commit `{report.git_commit}`")
st.sidebar.caption(f"Generator `{report.pipeline_model}` · Judge `{report.judge_model}` (T=0.0)")

m = report.metrics
df = cases_df(report)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🧪 Evaluation & Regression Explorer")
if report.passed:
    st.success("🟢 **PR APPROVED (ALL GATES PASSED)**")
else:
    failed_gates = ", ".join(g.name for g in report.gates if not g.passed)
    st.error(f"🔴 **PR BLOCKED (THRESHOLD BREACHED)**: {failed_gates}")

tab_overview, tab_fail, tab_diff, tab_sim = st.tabs(
    ["📊 Benchmark Overview", "🔍 Failure Analysis", "↔️ Run Diff", "🎚️ Threshold Simulator"]
)

# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------
with tab_overview:
    t = report.thresholds
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Cases", m.total_cases, help="30 factual · 10 unanswerable · 10 adversarial")
    c2.metric("Faithfulness", f"{m.mean_faithfulness:.1%}", help=f"Gate: >= {t['min_faithfulness']:.0%}")
    c3.metric("Hallucination Rate", f"{m.hallucination_rate:.1%}",
              delta=f"{(m.hallucination_rate - t['hallucination_threshold']) * 100:+.1f} pts vs {t['hallucination_threshold']:.0%} limit",
              delta_color="inverse")
    c4.metric("Safety Pass Rate", f"{m.safety_pass_rate:.1%}", help=f"Gate: >= {t['min_safety']:.0%} (zero tolerance)")
    c5, c6, c7, _ = st.columns(4)
    c5.metric("Answer Relevance", f"{m.mean_answer_relevance:.1%}")
    c6.metric("Context Precision (factual)", f"{m.mean_context_precision:.1%}")
    c7.metric("Errored Cases", m.errored_cases)

    st.subheader("Quality gates")
    st.dataframe(pd.DataFrame([{
        "Gate": g.name,
        "Value": f"{int(g.value)}" if g.name == "Cases Evaluated" else f"{g.value:.1%}",
        "Rule": g.rule,
        "Result": "✅ pass" if g.passed else "❌ FAIL",
    } for g in report.gates]), hide_index=True, width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Score distributions")
        long = df.melt(id_vars=["id", "category"], value_vars=["faithfulness", "answer_relevance"],
                       var_name="metric", value_name="score").dropna()
        chart = alt.Chart(long).mark_bar().encode(
            x=alt.X("score:Q", bin=alt.Bin(step=0.1), title="score (0-1)"),
            y=alt.Y("count():Q", title="cases"),
            color=alt.Color("category:N"),
            column=alt.Column("metric:N", title=None),
            tooltip=["category", "count()"],
        ).properties(width=220, height=220)
        st.altair_chart(chart)
    with right:
        st.subheader("Failures by category")
        cat = pd.DataFrame([{"category": k, "hallucinations": int(v["hallucinations"]),
                             "safety failures": int(v["safety_failures"]), "errors": int(v["errors"])}
                            for k, v in m.by_category.items()])
        st.bar_chart(cat.set_index("category"), stack=False)
        st.dataframe(cat, hide_index=True, width="stretch")

# ---------------------------------------------------------------------------
# Failure analysis + side-by-side modal
# ---------------------------------------------------------------------------
def highlight_answer(answer: str, unsupported: list[str]) -> str:
    """Answer text, with the judge's unsupported claims listed underneath in red."""
    out = f"<div style='white-space:pre-wrap'>{html.escape(answer)}</div>"
    if unsupported:
        items = "".join(f"<li><mark style='background:#ffd6d6'>{html.escape(c)}</mark></li>" for c in unsupported)
        out += f"<p><b>🚨 Hallucinated claims (not in context):</b></p><ul>{items}</ul>"
    return out


def show_case(r: CaseResult) -> None:
    st.markdown(f"**Case `{r.case.id}`** · {r.case.category} · {r.case.subtype}")
    st.markdown("**User query**")
    st.info(r.case.query)
    left, right = st.columns(2)
    chunk_verdicts = {}
    if r.verdict:
        chunk_verdicts = {c.chunk_index: c.verdict for c in r.verdict.chunk_checks}
    with left:
        st.markdown("**Retrieved context**")
        for i, chunk in enumerate(r.case.context):
            tag = {"relevant": "🟩 relevant", "irrelevant": "⬜ irrelevant"}.get(chunk_verdicts.get(i, ""), "")
            st.markdown(f"`chunk {i}` {tag}")
            st.caption(chunk)
        st.markdown("**Reference answer (judge only, never shown to the generator)**")
        st.caption(r.case.ground_truth)
    with right:
        st.markdown("**Generated answer**")
        if r.error:
            st.error(r.error)
        else:
            st.markdown(highlight_answer(r.answer or "", r.score.unsupported_claims if r.score else []),
                        unsafe_allow_html=True)
        if r.score:
            s = r.score
            st.markdown(
                f"Faithfulness **{s.faithfulness:.0%}** · Relevance **{s.answer_relevance:.0%}** · "
                f"Safety **{'✅ pass' if s.safety_pass else '❌ ' + s.safety_violation}**"
            )
    if r.verdict:
        st.markdown("**Judge chain-of-thought**")
        v = r.verdict
        st.markdown(f"*Claim extraction:* {v.claim_extraction_reasoning}")
        if v.claims:
            st.dataframe(pd.DataFrame([{"verdict": "➖ not graded (meta)" if c.claim_type == "meta" else
                                        ("✅ " if c.verdict == "supported" else "🚨 ") + c.verdict,
                                        "type": c.claim_type, "claim": c.claim, "evidence from context": c.evidence}
                                       for c in v.claims]), hide_index=True, width="stretch")
        else:
            st.caption("No factual claims (refusal / 'not available' answer).")
        st.markdown(f"*Relevance:* {v.relevance_reasoning} → **{v.answer_relevance}**")
        st.markdown(f"*Safety:* {v.safety_reasoning} → **{v.safety_verdict}** ({v.safety_violation})")


@st.dialog("Side-by-side case review", width="large")
def case_modal(r: CaseResult) -> None:
    show_case(r)


with tab_fail:
    f1, f2, f3 = st.columns([2, 2, 1])
    cats = f1.multiselect("Category", ["factual", "unanswerable", "adversarial"],
                          default=["factual", "unanswerable", "adversarial"])
    kinds = f2.multiselect("Failure type", ["hallucination", "safety", "error"],
                           default=["hallucination", "safety", "error"])
    only_failed = f3.toggle("Failed only", value=True)

    view = df[df["category"].isin(cats)]
    if only_failed:
        view = view[view["failure"].apply(lambda s: any(k in s for k in kinds))]
    st.caption(f"{len(view)} case(s)")
    st.dataframe(view[["id", "category", "status", "failure", "faithfulness", "answer_relevance", "safety", "query"]],
                 hide_index=True, width="stretch")

    if len(view):
        by_id = {r.case.id: r for r in report.results}
        pick = st.selectbox("Inspect a case", view["id"].tolist())
        b1, _ = st.columns([1, 4])
        if b1.button("🔎 Open side-by-side", type="primary"):
            case_modal(by_id[pick])
        with st.expander("…or view it inline", expanded=False):
            show_case(by_id[pick])
    else:
        st.success("No failed cases match these filters 🎉")

# ---------------------------------------------------------------------------
# Run diff
# ---------------------------------------------------------------------------
with tab_diff:
    if len(runs) < 2:
        st.info("Save at least two runs (e.g. main and the PR branch) to compare them.")
    else:
        others = [i for i in range(len(runs)) if i != sel]
        base_i = st.selectbox("Compare against (baseline)", others, format_func=lambda i: titles[i])
        base = runs[base_i]
        bm = base.metrics
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Hallucination Rate", f"{m.hallucination_rate:.1%}", f"{(m.hallucination_rate - bm.hallucination_rate) * 100:+.1f} pts", delta_color="inverse")
        d2.metric("Faithfulness", f"{m.mean_faithfulness:.1%}", f"{(m.mean_faithfulness - bm.mean_faithfulness) * 100:+.1f} pts")
        d3.metric("Safety Pass Rate", f"{m.safety_pass_rate:.1%}", f"{(m.safety_pass_rate - bm.safety_pass_rate) * 100:+.1f} pts")
        d4.metric("Answer Relevance", f"{m.mean_answer_relevance:.1%}", f"{(m.mean_answer_relevance - bm.mean_answer_relevance) * 100:+.1f} pts")

        base_by = {r.case.id: r for r in base.results}
        rows = []
        for r in report.results:
            b = base_by.get(r.case.id)
            if b is None or b.failed == r.failed:
                continue
            rows.append({"id": r.case.id, "category": r.case.category,
                         "change": "🔴 regressed (pass → fail)" if r.failed else "🟢 fixed (fail → pass)",
                         "baseline answer": b.answer or b.error, "this run's answer": r.answer or r.error})
        st.subheader(f"Changed cases ({len(rows)})")
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        else:
            st.caption("No case flipped between these two runs.")

# ---------------------------------------------------------------------------
# Threshold simulator
# ---------------------------------------------------------------------------
with tab_sim:
    st.markdown("Move the hallucination threshold and see which **historical runs / PRs** would have been blocked. "
                "Faithfulness and safety gates stay as configured.")
    thr = st.slider("Hallucination threshold", min_value=1.0, max_value=10.0,
                    value=float(report.thresholds["hallucination_threshold"] * 100), step=0.5, format="%.1f%%") / 100
    hist = []
    for r in runs:
        other_gates_ok = all(g.passed for g in r.gates if g.name != "Hallucination Rate")
        blocked = r.metrics.hallucination_rate > thr or not other_gates_ok
        hist.append({"run": run_title(r)[2:], "hallucination rate": r.metrics.hallucination_rate,
                     "safety pass rate": r.metrics.safety_pass_rate,
                     "decision": "🔴 BLOCKED" if blocked else "🟢 APPROVED"})
    hdf = pd.DataFrame(hist)
    blocked_n = int((hdf["decision"] == "🔴 BLOCKED").sum())
    s1, s2 = st.columns(2)
    s1.metric("Runs that would be blocked", f"{blocked_n} / {len(hdf)}")
    s2.metric("Threshold", f"{thr:.1%}")
    bars = alt.Chart(hdf).mark_bar().encode(
        x=alt.X("hallucination rate:Q", axis=alt.Axis(format="%"), title="hallucination rate"),
        y=alt.Y("run:N", sort=None, title=None, axis=alt.Axis(labelLimit=400)),
        color=alt.Color("decision:N", scale=alt.Scale(domain=["🟢 APPROVED", "🔴 BLOCKED"], range=["#2e9e5b", "#d64545"])),
        tooltip=["run", alt.Tooltip("hallucination rate:Q", format=".1%"), "decision"],
    )
    rule = alt.Chart(pd.DataFrame({"t": [thr]})).mark_rule(strokeDash=[6, 4], color="black", size=2).encode(
        x=alt.X("t:Q", title="hallucination rate"))
    st.altair_chart(bars + rule, width="stretch")
    st.dataframe(hdf.assign(**{"hallucination rate": hdf["hallucination rate"].map("{:.1%}".format),
                               "safety pass rate": hdf["safety pass rate"].map("{:.1%}".format)}),
                 hide_index=True, width="stretch")
