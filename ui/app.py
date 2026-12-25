"""Plain Streamlit web interface for the WhyDown fault diagnosis expert system."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is importable when launched via `streamlit run ui/app.py`.
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st

from engine.explain import explain_how, explain_why, format_full_trace
from engine.inference import NeedQuestion, Result
from engine.questions import format_question
from ui.helpers import (
    DiagnosisFlowState,
    available_branches,
    current_step,
    format_fault_rows,
    format_suggested_checks,
    gathered_facts_summary,
    is_low_confidence,
    start_branch_flow,
    step_back,
    submit_answer,
)

STATE_KEY = "whydown_flow"


def _reset_flow() -> None:
    st.session_state[STATE_KEY] = None


def _render_start_screen() -> None:
    branches = available_branches()
    if not branches:
        st.error("No rule files were found in the rules/ directory.")
        return

    labels = {branch_id: label for branch_id, label in branches}
    selected_branch = st.radio(
        "What problem are you experiencing?",
        options=[branch_id for branch_id, _ in branches],
        format_func=lambda b: labels[b],
    )

    if st.button("Start diagnosis", type="primary"):
        st.session_state[STATE_KEY] = start_branch_flow(selected_branch)
        st.rerun()


def _render_question_screen(state: DiagnosisFlowState, question: NeedQuestion) -> None:
    branch_label = dict(available_branches()).get(state.branch, state.branch)
    st.caption(f"Topic: {branch_label} | Questions answered so far: {len(state.history)}")

    prompt = format_question(question.fact, state.question_map)
    st.subheader(prompt)

    col_yes, col_no, col_unsure = st.columns(3)
    with col_yes:
        if st.button("Yes", use_container_width=True, type="primary"):
            submit_answer(state, question.fact, "yes")
            st.rerun()
    with col_no:
        if st.button("No", use_container_width=True):
            submit_answer(state, question.fact, "no")
            st.rerun()
    with col_unsure:
        if st.button("Not sure", use_container_width=True):
            submit_answer(state, question.fact, "not sure")
            st.rerun()

    with st.expander("Why are you asking?"):
        st.text(explain_why(question))

    st.divider()
    nav_back, nav_restart = st.columns(2)
    with nav_back:
        back_label = "Back" if state.history else "Back to topics"
        if st.button(back_label, use_container_width=True):
            st.session_state[STATE_KEY] = step_back(state)
            st.rerun()
    with nav_restart:
        if st.button("Restart", use_container_width=True):
            _reset_flow()
            st.rerun()


def _render_result_screen(state: DiagnosisFlowState, result: Result) -> None:
    branch_label = dict(available_branches()).get(state.branch, state.branch)
    st.caption(f"Topic: {branch_label} | Questions answered: {len(state.history)}")

    if not result.faults:
        st.info("Result inconclusive: no rule reached a diagnosis from your current answers.")
        suggestions = format_suggested_checks(result, state.question_map)
        if suggestions:
            st.subheader("Suggested fact to check")
            st.write(f"Next recommended check: **{suggestions[0]['question']}**")
            if len(suggestions) > 1:
                st.write("Other unresolved facts you could check:")
                for item in suggestions[1:]:
                    st.write(f"- {item['question']}")
        else:
            st.write("Try restarting and choosing a different symptom topic if the issue persists.")

        gathered = gathered_facts_summary(result.memory, state.question_map)
        if gathered:
            st.subheader("Facts gathered")
            for item in gathered:
                st.write(f"- {item['question']} **{item['answer']}** (CF {item['cf']:.2f})")
    else:
        st.subheader("Diagnosis results")
        if is_low_confidence(result):
            st.warning(
                "Low confidence: the top match is below 50% certainty, often because "
                "one or more answers were 'Not sure'. Review the steps below carefully."
            )

        for row in format_fault_rows(result):
            st.markdown(f"**{row['title']}** — {row['percent']}%")
            st.progress(min(max(float(row["cf"]), 0.0), 1.0))

            if row["fix"]:
                st.write("Suggested steps:")
                for step in row["fix"]:
                    st.write(f"- {step}")

            with st.expander(f"How did you conclude {row['title']}?"):
                st.text(explain_how(row["fault"], result.memory))

    with st.expander("Full reasoning trace"):
        st.text(format_full_trace(result.memory))

    st.divider()
    nav_back, nav_restart = st.columns(2)
    with nav_back:
        if state.history and st.button("Back to last question", use_container_width=True):
            st.session_state[STATE_KEY] = step_back(state)
            st.rerun()
    with nav_restart:
        if st.button("Restart", use_container_width=True, type="primary"):
            _reset_flow()
            st.rerun()


def main() -> None:
    st.set_page_config(page_title="WhyDown Fault Diagnosis", layout="centered")
    st.title("WhyDown Troubleshooter")
    st.write("Answer a few yes/no questions to narrow down the cause.")

    if STATE_KEY not in st.session_state:
        st.session_state[STATE_KEY] = None

    state: DiagnosisFlowState | None = st.session_state[STATE_KEY]
    if state is None:
        _render_start_screen()
        return

    outcome = current_step(state)
    if isinstance(outcome, NeedQuestion):
        _render_question_screen(state, outcome)
    else:
        _render_result_screen(state, outcome)


if __name__ == "__main__":
    main()
