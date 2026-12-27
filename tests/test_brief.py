"""End to end checks of the behaviour asked for."""

from io import StringIO
from unittest.mock import patch

import pytest
from rich.console import Console

from cli import run
from matching_agent import MatchingAgent, demo


def values(agent):
    return agent.graph.get_state(agent.config).values


def start(query="React and AWS, 3 years"):
    agent = MatchingAgent(demo())
    agent.chat(query)
    return agent


@pytest.mark.parametrize(
    "question", ["Which of them knows AWS?", "Does anyone have Docker?"]
)
def test_questions_change_neither_requirements_nor_ranking(question):
    agent = start()
    before = values(agent)
    answer = agent.chat(question)
    after = values(agent)
    assert " of 10" in answer
    for key in ("requirements", "shortlist", "report"):
        assert after[key] == before[key]


def test_new_search_drops_the_old_skills():
    agent = start()
    agent.chat("Can you find people with more than 4 years of Python?")
    assert values(agent)["requirements"] == {"must": ["python"], "nice": [], "years": 4}


def test_compare_top_three():
    agent = start()
    ids = [row["id"] for row in agent.shortlist[:3]]
    header = agent.chat("Compare the top three matches").splitlines()[0]
    assert header.split(" | ") == ["Candidate", *ids]


def test_dated_role_counts_as_experience():
    agent = MatchingAgent(
        {"A": "Developer, Acme (Jan 2018 - Dec 2024)\nBuilt React apps."}
    )
    agent.chat("React and 5 years")
    assert agent.shortlist[0]["years"] == 7
    assert agent.shortlist[0]["decision"] == "Hire"


def test_general_experience_needs_manual_review():
    agent = MatchingAgent(
        {"A": "5 years of experience as a software engineer.\nSkills: React"}
    )
    agent.chat("React and 3 years")
    assert "manual review needed" in agent.shortlist[0]["recommendation"]
    assert agent.shortlist[0]["years"] is None


def test_retrieval_changes_which_partial_matches_reach_the_top_ten():
    docs = {f"C{i:02}": "React." for i in range(40)}
    reached = []
    for order in (sorted(docs), sorted(docs, reverse=True)):
        agent = MatchingAgent(docs)
        hits = {cid: [f"{cid}#0000"] for cid in order}
        with patch.object(agent, "rag_search", return_value=hits):
            agent.chat("React and 3 years")
        reached.append({row["id"] for row in agent.shortlist})
        assert not any(row["ready_for_review"] for row in agent.shortlist)
    assert not reached[0] & reached[1]


REQUESTS = ["show me John's resume", "search Jane's resume for React"]


def test_resume_requests_in_the_cli():
    stream = StringIO()
    console = Console(file=stream, width=200, force_terminal=False)
    with patch.object(console, "input", side_effect=[*REQUESTS, "done"]):
        run(MatchingAgent(demo()), console)
    assert demo()["John"] in stream.getvalue()
    assert "Delivered React apps" in stream.getvalue()


def test_resume_requests_in_the_web_app():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file("../app.py", default_timeout=30).run()
    next(b for b in app.button if b.label == "Run example search").click().run()
    for request in REQUESTS:
        app.chat_input[0].set_value(request).run()
        assert not app.exception
    shown = [text.value for text in app.text]
    assert demo()["John"] in shown
    assert any("Delivered React apps" in text for text in shown)
