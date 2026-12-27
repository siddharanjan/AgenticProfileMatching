"""Run with python -m streamlit run app.py."""

import streamlit as st

from web.dashboard import Dashboard, comparison_rows, ranking_rows
from core.screening import join
from core.reporting import depth_lines


def reset():
    for key in (
        "desk",
        "jd",
        "candidate",
        "comparison",
        "llm",
        "hybrid",
        "deep",
    ):
        st.session_state.pop(key, None)


def submit(desk, query):
    with st.spinner("Updating screening…"):
        desk.send(query)
    st.rerun()


def setup():
    st.caption("100 synthetic profiles · advisory screening")
    st.subheader("Job requirements")
    with st.form("job"):
        jd = st.text_area(
            "Job description",
            key="jd",
            height=160,
            placeholder="Find React developers with 3+ years of experience. AWS preferred.",
        )
        with st.expander("Optional Cohere features"):
            st.caption("Requires a server API key. These options can incur API charges.")
            llm = st.checkbox("Parse recruiter messages with Cohere", key="llm")
            hybrid = st.checkbox("Embed synthetic resumes and search terms", key="hybrid")
            deep = st.checkbox("Analyze up to ten full synthetic resumes", key="deep")
        start = st.form_submit_button(
            "Screen candidates", type="primary", width="stretch"
        )
    if start:
        if not jd.strip() or jd.lstrip().startswith("/"):
            st.warning("Enter a job description to start.")
            return
        try:
            desk = Dashboard(llm=llm, hybrid=hybrid, deep=deep)
        except Exception:  # noqa: BLE001 - avoid exposing provider details to browser users
            st.error(
                "Could not initialize screening. Check the server configuration or disable the optional features."
            )
            return
        st.session_state.desk = desk
        submit(desk, "JD: " + jd.strip())


def sidebar(desk):
    st.caption("RECRUITMENT WORKSPACE")
    st.title("Profile matching")
    if desk is None:
        setup()
        return
    st.caption("100 synthetic profiles · advisory screening")
    st.button("Reset session", on_click=reset, width="stretch")
    with st.expander("Original job description"):
        st.text(desk.state.get("jd", st.session_state.get("jd", "")))
    report = desk.state.get("report_data")
    if not report:
        return
    req = report["requirements"]
    st.subheader("Current requirements")
    st.caption("Mandatory skills")
    st.text(join(req["must"]))
    st.caption("Preferred skills")
    st.text(join(req["nice"]))
    st.metric("Minimum relevant years", f"{req['years']:g}")
    if report["manual_checks"]:
        st.caption("Manual checks")
        st.text(join(report["manual_checks"]))
    st.divider()
    st.subheader("Download report")
    markdown, data = desk.downloads()
    st.download_button(
        "Markdown", markdown, "shortlist.md", "text/markdown", width="stretch"
    )
    st.download_button(
        "JSON", data, "shortlist.json", "application/json", width="stretch"
    )
    st.caption(
        "Reports contain resume excerpts. Approval is recorded separately in this session."
    )


def candidate_view(by_id):
    if st.session_state.get("candidate") not in by_id:
        st.session_state.pop("candidate", None)
    cid = st.selectbox("Candidate", list(by_id), key="candidate")
    row = by_id[cid]
    st.subheader(f"#{row['rank']} · {cid} · {row['score']:g}/100")
    st.text(row["recommendation"])
    left, right = st.columns(2)
    with left:
        st.markdown("**Score breakdown**")
        for key, points in row["breakdown"].items():
            st.progress(
                min(float(points) / 100, 1.0), text=f"{key.title()} · {points:g} points"
            )
    with right:
        for label, key in (
            ("Strengths", "strengths"),
            ("Project evidence", "examples"),
            ("Unverified", "unverified"),
            ("Contradicted or below minimum", "contradicted"),
            ("Preferred gaps", "missing_bonus"),
        ):
            st.caption(label)
            st.text(join(row[key]))
    st.markdown("**Skill depth and recency**")
    for line in depth_lines(row):
        st.text(line)
    st.markdown("**Resume evidence**")
    if not row["evidence"]:
        st.caption("No supporting excerpts found.")
    for skill, excerpt in row["evidence"].items():
        st.caption(f"{skill} · {row['source']} · sentence {row['references'][skill]}")
        st.text(excerpt)
    if row["suggestions"]:
        st.markdown("**Follow-up**")
        for tip in row["suggestions"]:
            st.text(tip)
    st.markdown("**Interview questions**")
    for i, question in enumerate(row["questions"], 1):
        st.text(f"{i}. {question}")


def results(report):
    rows = report["candidates"]
    by_id = {row["id"]: row for row in rows}
    ready = sum(row["ready_for_review"] for row in rows)
    for col, label, value in zip(
        st.columns(3),
        ("Screened", "Finalists", "Passed scored checks"),
        (report["screened"], len(rows), ready),
    ):
        col.metric(label, value)
    if not ready:
        st.warning(
            "No finalist has evidence for every required check. Review the gaps or refine the requirements."
        )
    ranking, detail, compare, changes = st.tabs(
        ["Rankings", "Candidate details", "Compare", "Changes"]
    )
    with ranking:
        st.dataframe(
            ranking_rows(report),
            hide_index=True,
            width="stretch",
            column_config={
                "Score": st.column_config.ProgressColumn(
                    "Score", min_value=0, max_value=100, format="%.2f"
                )
            },
        )
        st.caption(
            "Required checks take precedence over score. Rank reflects the saved screening order."
        )
    with detail:
        candidate_view(by_id)
    with compare:
        if any(cid not in by_id for cid in st.session_state.get("comparison", [])):
            st.session_state.pop("comparison", None)
        selected = st.multiselect(
            "Compare up to four finalists",
            list(by_id),
            default=list(by_id)[:3],
            max_selections=4,
            key="comparison",
        )
        if len(selected) < 2:
            st.info("Select at least two candidates.")
        else:
            st.dataframe(
                comparison_rows([by_id[cid] for cid in selected]),
                hide_index=True,
                width="stretch",
            )
    with changes:
        if not report["changes"]:
            st.info("Refine the requirements to see changes from the previous ranking.")
        for change in report["changes"]:
            st.text(change)


def chat(desk):
    st.subheader("Recruiter chat")
    with st.container(height=360):
        for role, text in desk.messages:
            with st.chat_message(role):
                if role == "assistant" and text.startswith("Candidate | "):
                    st.code(text, language=None)
                else:
                    st.text(text)
    if desk.failed:
        st.error("Reset the session to continue.")
    elif desk.complete:
        if desk.state.get("approved"):
            st.success(
                "Approved for further screening: " + join(desk.state["approved_ids"])
            )
        else:
            st.info("Session ended without approval.")
    else:
        if desk.state.get("status") == "confirming_approval":
            st.warning("Confirm the pending shortlist before the session ends.")
            st.text(desk.state["approval_prompt"])
            yes, no = st.columns(2)
            if yes.button("Confirm approval", type="primary"):
                submit(desk, "yes")
            if no.button("Cancel approval"):
                submit(desk, "no")
        elif any(
            row["ready_for_review"] for row in desk.state.get("shortlist", [])
        ) and st.button("Review shortlist for approval", width="stretch"):
            submit(desk, "approve")
        query = st.chat_input("Ask a question or change a requirement")
        if query:
            submit(desk, query)


def main():
    st.set_page_config(page_title="Profile matching", page_icon="🔎", layout="wide")
    desk = st.session_state.get("desk")
    with st.sidebar:
        sidebar(desk)
    if desk is None:
        st.title("Screen a candidate pool")
        st.write(
            "Enter a job description in the sidebar to review 100 synthetic profiles. Local screening needs no API key."
        )
        with st.container(border=True):
            st.caption("EXAMPLE SEARCH")
            st.subheader("React developers with 3+ years of experience")
            st.write("Required · React   /   Preferred · AWS")
            if st.button("Run example search"):
                st.session_state.desk = Dashboard()
                submit(
                    st.session_state.desk,
                    "Find React developers with 3+ years of experience. Preferred AWS",
                )
        return
    st.title("Shortlist review")
    left, right = st.columns([3, 2], gap="large")
    with left:
        if desk.state.get("report_data"):
            results(desk.state["report_data"])
        else:
            st.info(
                "Try a supported skill and minimum experience in chat, such as React and 3 years."
            )
    with right:
        chat(desk)


if __name__ == "__main__":
    main()
