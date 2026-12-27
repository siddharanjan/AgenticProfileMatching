import json
from io import StringIO
from unittest.mock import patch

import pytest
from rich.console import Console

from cli import run
from matching_agent import MatchingAgent, demo


def test_json_and_markdown_use_the_same_snapshot(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    agent = MatchingAgent(demo())
    original = agent.chat("React 3 years, preferred AWS")
    with patch.object(agent, "rag_search") as search:
        agent.chat("compare top 3")
        detail = agent.chat("/candidate Jane")
        assert detail in original
        assert "Interview questions" in detail
        for extension in ("md", "json"):
            agent.chat(f"/export shortlist.{extension}")
            assert "saved" in agent.chat("yes")
        search.assert_not_called()
    directory = tmp_path / "summaries"
    assert (directory / "shortlist.md").read_text() == original
    snapshot = json.loads((directory / "shortlist.json").read_text())
    assert set(snapshot) == {
        "screened",
        "requirements",
        "manual_checks",
        "changes",
        "candidates",
    }
    assert len(snapshot["candidates"]) == 10
    jane = snapshot["candidates"][0]
    assert jane["id"] == "Jane"
    assert jane["breakdown"]["preferred"] == 10
    assert jane["references"]["react"] == 2
    assert jane["questions"][0] in detail


def test_json_export_requires_confirmation_and_rejects_overwrite(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    agent = MatchingAgent(demo())
    agent.chat("React")
    target = tmp_path / "summaries" / "result.json"
    assert "Check" in agent.chat("/export ../result.json")
    agent.chat("/export result.json")
    agent.chat("no")
    assert not target.exists()
    agent.chat("/export result.json")
    agent.chat("yes")
    contents = target.read_text()
    agent.chat("Find Python developers")
    agent.chat("/export result.json")
    assert "new filename" in agent.chat("yes")
    assert target.read_text() == contents
    agent.chat("/delete result.json")
    assert "deleted" in agent.chat("yes")
    assert not target.exists()


@pytest.mark.parametrize("width", [48, 100])
def test_cli_views(width):
    stream = StringIO()
    console = Console(file=stream, width=width, force_terminal=False)
    queries = [
        "/help",
        "React 3 years, preferred AWS",
        "/candidate Jane",
        "compare top 3",
        "/rankings",
        "done",
    ]
    with patch.object(console, "input", side_effect=queries):
        run(MatchingAgent(demo()), console)
    text = stream.getvalue()
    assert text.count("Screening summary") == 2
    assert "Interview questions" in text
    assert "Resume evidence" in text
    assert "Jane" in text and "John" in text
    assert "Points" in text


def test_untrusted_markdown_and_unknown_candidates():
    agent = MatchingAgent(
        {"A": "Built React dashboards.\nPython <script> [sample](https://example.org)"}
    )
    report = agent.chat("Python and AWS")
    assert "<script>" not in report
    assert "[sample](" not in report
    assert "work sample" in report
    assert "Specify one" in agent.chat("/candidate unknown")
