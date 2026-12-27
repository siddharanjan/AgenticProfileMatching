"""Retrieval, second round analysis, sample data and project files."""

from pathlib import Path
from unittest.mock import patch

from matching_agent import MatchingAgent, demo

ROOT = Path(__file__).resolve().parent.parent


def finalists(agent):
    return agent.graph.get_state(agent.config).values["finalists"]


def retrieval(docs, order):
    hits = {cid: [f"{cid}#0000"] for cid in order}
    return hits | {cid: [] for cid in docs if cid not in hits}


def test_retrieval_changes_who_is_screened():
    docs = {f"C{i:02}": "React." for i in range(40)}
    for order in (sorted(docs), sorted(docs, reverse=True)):
        agent = MatchingAgent(docs)
        with patch.object(agent, "rag_search", return_value=retrieval(docs, order)):
            agent.chat("React and 3 years")
        assert finalists(agent) == order[:10]


def test_screen_size_is_configurable_and_fills_when_retrieval_is_short():
    docs = {f"C{i:02}": "React." for i in range(40)}
    agent = MatchingAgent(docs, screen_size=12)
    with patch.object(agent, "rag_search", return_value=retrieval(docs, ["C39", "C38"])):
        agent.chat("React")
    assert finalists(agent)[:2] == ["C39", "C38"]
    assert len(finalists(agent)) == 10


def test_qualified_resume_outside_the_top_results_is_kept():
    docs = {f"C{i:02}": "React." for i in range(40)}
    docs["Zoe"] = "6 years of React experience. Built React apps."
    agent = MatchingAgent(docs)
    order = sorted(docs)
    with patch.object(agent, "rag_search", return_value=retrieval(docs, order)):
        agent.chat("React and 3 years")
    assert agent.shortlist[0]["id"] == "Zoe"


def test_second_round_reports_depth_and_recency():
    agent = MatchingAgent(
        {
            "A": "Developer (Jan 2020 - Dec 2023)\nBuilt React apps. Led React upgrade.",
            "B": "Skills: React",
        }
    )
    report = agent.chat("React")
    rows = {row["id"]: row for row in agent.shortlist}
    deep = rows["A"]["depth"]["react"]
    assert (deep["level"], deep["projects"], deep["years"], deep["last_used"]) == (
        "strong",
        2,
        4,
        "2023",
    )
    assert rows["B"]["depth"]["react"]["level"] == "listed only"
    assert "Skill depth and recency" in report
    assert "last used 2023" in report


def test_samples_are_varied_and_reproducible():
    docs = demo()
    assert docs == demo()
    assert len(docs) == 100
    others = [text for cid, text in docs.items() if cid.startswith("Profile")]
    assert len(set(others)) == 97
    assert all(len(text.splitlines()) > 3 for text in others)


def test_env_example_lists_settings_without_a_key():
    lines = (ROOT / ".env.example").read_text().splitlines()
    values = dict(line.split("=", 1) for line in lines if "=" in line)
    assert set(values) == {
        "LLM_PROVIDER",
        "COHERE_API_KEY",
        "COHERE_MODEL",
        "CHROMA_DIRECTORY",
        "CHROMA_COLLECTION",
    }
    assert values["COHERE_API_KEY"] == ""
    assert values["LLM_PROVIDER"] == "cohere"


def test_readme_diagram_matches_the_compiled_graph():
    diagram = MatchingAgent(demo()).build_graph().get_graph().draw_mermaid()
    assert diagram.strip() in (ROOT / "README.md").read_text()


def test_partial_match_outside_the_top_results_is_not_screened():
    docs = {f"C{i:02}": "React." for i in range(40)}
    docs["C35"] = "React and AWS."
    agent = MatchingAgent(docs)
    order = sorted(docs)
    with patch.object(agent, "rag_search", return_value=retrieval(docs, order)):
        agent.chat("React required, AWS preferred, 3 years")
    assert "C35" not in finalists(agent)
