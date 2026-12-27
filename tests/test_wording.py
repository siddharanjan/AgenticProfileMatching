"""Job description wording: preferred, not required and years written as words."""

import pytest

from core.screening import extract_requirements
from matching_agent import MatchingAgent, demo


@pytest.mark.parametrize(
    "jd",
    [
        "React required. AWS is an advantage.",
        "React developer. AWS would be a strong advantage",
        "We need React. Ideally some AWS.",
        "We need React, ideally some AWS",
        "React required. AWS is not required but is a plus.",
    ],
)
def test_advantage_and_ideally_mean_preferred(jd):
    req = extract_requirements(jd)
    assert (req["must"], req["nice"]) == (["react"], ["aws"])


@pytest.mark.parametrize(
    "jd",
    [
        "React required. AWS not required.",
        "React developer, AWS is not required",
        "We need React. No AWS required.",
        "We need React. AWS experience isn't necessary.",
        "Need React. AWS is not mandatory.",
        "React required. Not required: AWS",
    ],
)
def test_not_required_is_not_mandatory(jd):
    req = extract_requirements(jd)
    assert (req["must"], req["nice"]) == (["react"], [])


@pytest.mark.parametrize(
    "jd, years",
    [
        ("Minimum three years of React", 3),
        ("At least five years React", 5),
        ("three to five years of React", 3),
        ("Fifteen years of React", 15),
    ],
)
def test_years_written_as_words(jd, years):
    assert extract_requirements(jd)["years"] == years


def requirements(agent):
    return agent.graph.get_state(agent.config).values["requirements"]


@pytest.mark.parametrize(
    "message, expected",
    [
        ("AWS is not required", {"must": ["react"], "nice": [], "years": 0}),
        ("No AWS required", {"must": ["react"], "nice": [], "years": 0}),
        ("No AWS", {"must": ["react"], "nice": [], "years": 0}),
        ("AWS is not mandatory", {"must": ["react"], "nice": [], "years": 0}),
        ("AWS is an advantage", {"must": ["react"], "nice": ["aws"], "years": 0}),
        ("Minimum three years", {"must": ["aws", "react"], "nice": [], "years": 3}),
    ],
)
def test_the_same_wording_works_as_a_follow_up(message, expected):
    agent = MatchingAgent(demo())
    agent.chat("React and AWS")
    agent.chat(message)
    assert requirements(agent) == expected
