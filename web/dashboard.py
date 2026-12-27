"""Session and display data shared by the Streamlit views."""

import json

from core.llm import RecruiterParser
from matching_agent import MatchingAgent, demo
from rag.rag_pipeline import enable_openai
from core.reporting import years
from core.screening import join


class Dashboard:
    """One independent graph and chat transcript per browser session."""

    def __init__(self, *, llm=False, hybrid=False, deep=False):
        model = RecruiterParser.from_env() if llm or deep else None
        self.agent = MatchingAgent(
            demo(),
            parser=model if llm else None,
            analyzer=model.analyze_resume if deep else None,
            allow_file_changes=False,
        )
        if hybrid:
            enable_openai(self.agent.index)
        self.messages = []
        self.state = {}
        self.failed = False

    @property
    def complete(self):
        return self.state.get("status") in ("approved", "ended")

    def send(self, message):
        """Only explicit submissions can advance the graph."""
        query = message.strip()
        if not query or self.complete or self.failed:
            return
        self.messages.append(("user", query))
        if query.startswith("/"):
            # Browser users must never get access to the server's local tools.
            self.messages.append(
                (
                    "assistant",
                    "Use the dashboard controls for reports, downloads and reset.",
                )
            )
            return
        try:
            answer = self.agent.chat(query)
            self.state = self.agent.graph.get_state(self.agent.config).values
        except Exception:  # noqa: BLE001 - avoid exposing provider details to browser users
            # Never display provider tracebacks, API keys or resume text from errors.
            self.failed = True
            self.messages.append(
                (
                    "assistant",
                    "Screening stopped. Check the provider configuration and reset the session.",
                )
            )
            return
        if answer is None:
            answer = "Session ended without approval."
        elif answer == self.state.get("report"):
            report = self.state["report_data"]
            answer = f"Screened {report['screened']} resumes. Reviewed {len(report['candidates'])} finalists. See the rankings and candidate details."
            if report["changes"]:
                answer += " See Changes for the latest ranking differences."
        self.messages.append(("assistant", answer))

    def downloads(self):
        return self.state["report"], json.dumps(
            self.state["report_data"], ensure_ascii=False, indent=2
        )


def ranking_rows(report):
    rows = []
    for row in report["candidates"]:
        rows.append(
            {
                "Rank": row["rank"],
                "Candidate": row["id"],
                "Score": float(row["score"]),
                "Years": years(row),
                "Decision": row["decision"],
                "Required gaps": join(row["gaps"]),
            }
        )
    return rows


def comparison_rows(rows):
    """Build a transposed table from the saved evaluations, preserving selection order."""
    fields = {
        "Match score": lambda r: f"{r['score']:g}/100",
        "Relevant years": years,
        "Strengths": lambda r: join(r["strengths"]),
        "Required gaps": lambda r: join(r["gaps"]),
        "Preferred gaps": lambda r: join(r["missing_bonus"]),
        "Project skills": lambda r: join(r["examples"]),
        "Points": lambda r: join([f"{k} {v:g}" for k, v in r["breakdown"].items()]),
        "Evidence": lambda r: join(
            [f"{k} (sentence {v})" for k, v in r["references"].items()]
        ),
        "Recommendation": lambda r: r["recommendation"],
    }
    return [
        {"Criteria": label, **{row["id"]: value(row) for row in rows}}
        for label, value in fields.items()
    ]
