"""Follow-up conversations taken from the assignment brief."""

import pytest

from matching_agent import MatchingAgent, demo

START = "Find me candidates with React and 3+ years experience"


def start():
    agent = MatchingAgent(demo())
    agent.chat(START)
    return agent


def requirements(agent):
    return agent.graph.get_state(agent.config).values["requirements"]


@pytest.mark.parametrize(
    "message",
    [
        "Replace React with Python",
        "Use Python instead of React",
        "We don't need React anymore, we need Python",
        "Drop React and add Python",
    ],
)
def test_replace_a_skill(message):
    agent = start()
    agent.chat(message)
    assert requirements(agent) == {"must": ["python"], "nice": [], "years": 3}


def test_questions_about_candidates():
    agent = start()
    assert "Strengths: react" in agent.chat("Tell me about John")
    assert "Gaps:" in agent.chat("What are Jane's weaknesses?")
    assert "Hire." in agent.chat("Should we hire John?")
    assert "No hire" in agent.chat("Who should we hire?")
    assert agent.chat("Show me John").startswith("John: 100/100")
    assert agent.chat("Who is the best candidate?").startswith("John")
    assert "trade-off" in agent.chat("What should I ask Jane?")
    assert requirements(agent)["must"] == ["react"]


def test_experience_breaks_a_tie():
    agent = start()
    answer = agent.chat("Why did John rank higher than Jane?")
    assert "John ranks above Jane" in answer
    assert "5 vs 3 years" in answer
