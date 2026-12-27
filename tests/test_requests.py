"""How chat messages are understood: questions, new searches, edits and file requests."""

from unittest.mock import Mock

import pytest

from core.llm import RecruiterParser
from matching_agent import MatchingAgent, demo
from tools.agent_tools import tool_message
from web.dashboard import Dashboard


def start(query="Find me candidates with React and 3+ years experience", **kwargs):
    agent = MatchingAgent(demo(), **kwargs)
    agent.chat(query)
    return agent


def state(agent):
    return agent.graph.get_state(agent.config).values


@pytest.mark.parametrize(
    "question",
    [
        "Which of them knows AWS?",
        "Does anyone have Docker?",
        "Is there anybody with Python",
        "Has Jane used AWS?",
        "What if we require AWS?",
    ],
)
def test_questions_never_change_requirements(question):
    agent = start()
    before = state(agent)["requirements"]
    agent.chat(question)
    assert state(agent)["requirements"] == before


def test_skill_questions_answer_from_the_shortlist():
    agent = start()
    assert "Jane" in agent.chat("Which of them knows AWS?")
    assert "Sam" in agent.chat("Does anyone have Docker?")
    assert "None of the top 10" in agent.chat("Does anyone know Terraform?")


@pytest.mark.parametrize(
    "message, skill",
    [
        ("Make AWS mandatory", "aws"),
        ("I also want Docker experience", "docker"),
        ("Can you also require TypeScript?", "typescript"),
    ],
)
def test_commands_still_edit(message, skill):
    agent = start()
    agent.chat(message)
    assert state(agent)["requirements"]["must"] == sorted(["react", skill])


def test_polite_find_starts_a_new_search():
    agent = start()
    agent.chat("Can you find people with more than 4 years of Python?")
    assert state(agent)["requirements"] == {"must": ["python"], "nice": [], "years": 4}


@pytest.mark.parametrize("word, count", [("two", 2), ("three", 3), ("ten", 10)])
def test_number_words(word, count):
    agent = start()
    answer = agent.chat(f"Compare the top {word}")
    assert answer.splitlines()[0].count("|") == count


def test_plain_resume_requests():
    agent = start()
    assert agent.chat("show me John's resume") == demo()["John"]
    assert "Delivered React apps" in agent.chat("search Jane's resume for React")
    assert "No loaded resume" in agent.chat("show me Zed's resume")
    assert "Profile00" in agent.chat("list the resumes")
    assert state(agent)["requirements"]["must"] == ["react"]


def test_plain_resume_request_needs_no_search():
    assert MatchingAgent(demo()).chat("show me Jane's resume") == demo()["Jane"]


def test_web_app_reads_only_loaded_profiles():
    desk = Dashboard()
    desk.send("React 3 years")
    desk.send("show me John's resume")
    assert desk.messages[-1][1] == demo()["John"]
    desk.send("show me ../.env's resume")
    assert "No loaded resume" in desk.messages[-1][1]


def llm_agent(**kwargs):
    agent = start("React", **kwargs)
    model = Mock()
    agent.parser = RecruiterParser(model)
    return agent, model


def choose(model, intent, name=None, args=None):
    model.with_structured_output.return_value.invoke.return_value = {"intent": intent}
    if name:
        model.bind_tools.return_value.invoke.return_value = tool_message(name, args)


@pytest.mark.parametrize(
    "message, name, args, expected",
    [
        ("who is on file", "list_files", {}, "Profile00"),
        ("open John's CV", "read_file", {"candidate_id": "john"}, "React dashboards"),
        (
            "does Jane's CV say AWS anywhere",
            "search_in_file",
            {"candidate_id": "Jane", "keyword": "AWS"},
            "Delivered React apps on AWS",
        ),
    ],
)
def test_model_chooses_a_tool(message, name, args, expected):
    agent, model = llm_agent()
    choose(model, "tool", name, args)
    assert expected in agent.chat(message)
    offered = {t.name for t in model.bind_tools.call_args.args[0]}
    assert {"list_files", "read_file", "search_in_file", "write_file"} <= offered
    assert "React dashboards" not in str(model.mock_calls)


@pytest.mark.parametrize("name", ["write_file", "delete_file"])
def test_model_file_changes_need_confirmation(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    agent, model = llm_agent()
    target = tmp_path / "summaries" / "result.md"
    if name == "delete_file":
        target.parent.mkdir()
        target.write_text("old")
    before = target.exists()
    choose(model, "tool", name, {"filename": "result.md"})
    assert "Type yes to confirm" in agent.chat("handle result.md")
    assert target.exists() == before
    agent.chat("yes")
    assert target.exists() != before


def test_model_cannot_change_files_from_the_web_app(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    agent, model = llm_agent(allow_file_changes=False)
    choose(model, "tool", "write_file", {"filename": "result.md"})
    assert "not available" in agent.chat("save it")
    agent.chat("yes")
    assert not (tmp_path / "summaries").exists()
    assert Dashboard().agent.allow_file_changes is False


def test_model_question_is_not_treated_as_an_edit():
    agent, model = llm_agent()
    choose(model, "edit")
    agent.chat("Which of them knows AWS?")
    assert state(agent)["requirements"]["must"] == ["react"]
