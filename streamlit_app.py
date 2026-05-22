"""
CricketLens — Streamlit app.

Ask any cricket question and watch the agent's actions stream live, exactly like
the command-prompt trace: each tool call (entity lookup, arithmetic, comparison,
match lookup, scorecard, fallback, verifier) appears as it happens.

Two task types are auto-routed:
  - "compare" : player form comparison  (e.g. "Kohli or Babar for ODIs?")
  - "match"   : IPL turning points      (e.g. "turning points in CSK vs MI 2025")

Run:
    pip install streamlit openai          # plus the project deps (pydantic)
    streamlit run streamlit_app.py
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import streamlit as st

from cricketlens.agent import (
    OfflineBrain,
    OfflineMatchBrain,
    classify_question,
    run,
)
from cricketlens.models import ToolCall, AgentTrace


# --------------------------- env / key loading ----------------------------- #
def _load_dotenv() -> None:
    env = Path(__file__).with_name(".env")
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and v and k not in os.environ:
            os.environ[k] = v


_load_dotenv()
HAS_OPENAI = bool(os.environ.get("OPENAI_API_KEY"))
HAS_CRICAPI = bool(os.environ.get("CRICAPI_KEY"))


# ------------------------------ formatting --------------------------------- #
_RTYPE_EMOJI = {
    "entity_lookup": "🔎", "arithmetic": "🧮", "logical": "⚖️",
    "planning": "🗺️", "fallback": "🛟", "verification": "✅",
}


def _format_step(i: int, s: ToolCall) -> str:
    icon = _RTYPE_EMOJI.get(s.reasoning_type.value, "•")
    status = "ok" if s.ok else "FAIL"
    line = f"{icon} **[{i}] {s.name}** _({s.reasoning_type.value})_ — `{status}`"
    detail = ""
    if not s.ok:
        detail = f"↳ {s.result.get('error', s.result)}"
    elif s.name == "get_player_stats":
        r = s.result
        detail = (f"↳ {r['name']} [{r.get('source')}] {r['fmt'].upper()}: "
                  f"{r['runs']} runs @ {r['average']} (SR {r['strike_rate']})")
    elif s.name == "compute_form_score":
        detail = f"↳ {s.result['name']}: form index {s.result['form_score']}"
    elif s.name == "compare_players":
        detail = f"↳ winner {s.result['winner']} | ranking {s.result['ranking']}"
    elif s.name == "find_ipl_match":
        detail = f"↳ {s.result.get('name')}"
    elif s.name == "get_match_scorecard":
        detail = f"↳ {s.result.get('result') or s.result.get('winner')}"
    elif s.name == "fallback_reasoning":
        detail = f"↳ {s.args.get('detail', '')}"
    elif s.name == "verifier":
        v = s.result
        detail = f"↳ correct={v['correct']} — {v['reason']}"
    return line + (f"<br/><span style='color:#888'>{detail}</span>" if detail else "")


# ------------------------------- the run ----------------------------------- #
def _make_brain(task: str):
    if HAS_OPENAI:
        try:
            from cricketlens.llm import OpenAIBrain
            b = OpenAIBrain(task=task)
            return b, f"GPT ({b.model})"
        except Exception:
            pass
    offline = OfflineMatchBrain() if task == "match" else OfflineBrain()
    return offline, "deterministic offline brain"


def run_agent(question: str, step_box) -> AgentTrace:
    task = classify_question(question)
    brain, brain_label = _make_brain(task)
    st.session_state["brain_label"] = brain_label
    st.session_state["task"] = task

    lines: list[str] = []

    def on_step(s: ToolCall, trace: AgentTrace) -> None:
        lines.append(_format_step(len(trace.steps), s))
        step_box.markdown("\n\n".join(lines), unsafe_allow_html=True)

    return asyncio.run(run(question, brain=brain, task=task, on_step=on_step))


# --------------------------------- UI -------------------------------------- #
st.set_page_config(page_title="CricketLens", page_icon="🏏", layout="centered")
st.title("🏏 CricketLens")
st.caption("A multi-step cricket agent — watch it reason, call tools, and verify, live.")

with st.sidebar:
    st.subheader("Status")
    st.write("LLM brain:", "✅ GPT-4o-mini" if HAS_OPENAI else "⚠️ offline (no OPENAI_API_KEY)")
    st.write("Cricket data:", "✅ live cricketdata.org" if HAS_CRICAPI else "⚠️ sample data")
    st.subheader("Try")
    st.markdown(
        "- *Should I pick Virat Kohli or Babar Azam for ODIs?*\n"
        "- *Rohit Sharma or Kane Williamson for T20?*\n"
        "- *Turning points in the last IPL match between CSK and KKR in 2025*\n"
        "- *What were the turning points in MI vs RCB 2024?*"
    )
    if not HAS_CRICAPI:
        st.info("Match (turning-points) questions need a CRICAPI_KEY in .env.")

question = st.text_input(
    "Ask a cricket question",
    value="Turning points in the last IPL match between CSK and KKR in 2025",
)
go = st.button("Run", type="primary")

if go and question.strip():
    route = classify_question(question)
    st.markdown(f"**Routed to:** `{route}` task")
    with st.status("Agent working…", expanded=True) as status:
        step_box = st.empty()
        try:
            trace = run_agent(question, step_box)
            status.update(label="Done", state="complete")
        except Exception as e:  # pragma: no cover
            status.update(label="Error", state="error")
            st.error(f"Run failed: {e}")
            trace = None

    if trace is not None:
        st.markdown("### Answer")
        if trace.answer_md:
            st.markdown(trace.answer_md)
        else:
            st.warning("No answer produced.")
        if trace.verdict:
            (st.success if trace.verdict.correct else st.warning)(
                f"Verifier: {'✅ passed' if trace.verdict.correct else '⚠️ flagged'} — "
                f"{trace.verdict.reason}"
            )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Task", trace.task)
        c2.metric("Turns", trace.turns)
        c3.metric("Wall clock", f"{trace.wall_clock_ms/1000:.1f}s")
        c4.metric("Halted", trace.halted_reason)
        st.caption(f"Brain: {st.session_state.get('brain_label','?')} · "
                   f"prompt {trace.prompt_version}")
        with st.expander("Raw AgentTrace (JSON)"):
            st.code(trace.model_dump_json(indent=2), language="json")
