from unittest.mock import Mock, patch

import pytest

from matching_agent import MatchingAgent, demo
from core.models import ResumeAnalysis


def snapshot(agent):
    return agent.graph.get_state(agent.config)


def test_only_explicit_confirmation_completes_the_checkpoint():
    agent = MatchingAgent(demo())
    agent.chat("React and 5 years")
    assert "John?" in agent.chat("Approve the final shortlist.")
    pending = snapshot(agent)
    assert pending.next == ("confirm_approval",)
    assert pending.values["approved"] is False
    restored = MatchingAgent(demo(), checkpointer=agent.checkpointer)
    with patch.object(restored, "rag_search") as search:
        assert "approved" in restored.chat("yes")
        search.assert_not_called()
    saved = snapshot(restored)
    assert saved.next == ()
    assert saved.values["status"] == "approved"
    assert saved.values["approved_ids"] == ["John"]
    assert saved.values["feedback"] == "yes"
    with pytest.raises(RuntimeError):
        restored.chat("Change AWS")
    restored.chat("/reset")
    assert not snapshot(restored).values
    assert "Start with" in restored.chat("compare top 3")
    assert snapshot(agent).values["approved"]


def test_cancel_and_change_requirements_during_approval():
    agent = MatchingAgent(demo())
    agent.chat("React 3 years")
    agent.chat("approve")
    assert "cancelled" in agent.chat("no")
    agent.chat("approve")
    assert "Jane" in agent.chat("compare top 3")
    agent.chat("approve")
    agent.chat("increase minimum to 5 years")
    assert snapshot(agent).next == ("human_feedback",)
    agent.chat("yes")
    assert not snapshot(agent).values["approved"]
    changes = agent.chat("show changes")
    assert "Minimum years: 3 → 5" in changes
    assert "experience " in changes
    assert "Jane" not in agent.chat("approve")
    assert "John" in agent.chat("yes")


def test_empty_or_unmatched_search_cannot_be_approved():
    agent = MatchingAgent({"A": "Python"})
    assert "No eligible" in agent.chat("approve")
    agent.chat("React")
    assert "No eligible" in agent.chat("approve")
    assert agent.chat("done") is None
    assert not snapshot(agent).values["approved"]


def test_edit_rechecks_threshold():
    analyzer = Mock(
        return_value=ResumeAnalysis.model_validate(
            {
                "references": [
                    {"skill": "react", "sentence": 1, "kind": "experience"},
                    {"skill": "react", "sentence": 2, "kind": "project"},
                ]
            }
        )
    )
    agent = MatchingAgent(
        {"A": "3 years of React. Built React apps."}, analyzer=analyzer
    )
    agent.chat("React and 3 years")
    assert agent.shortlist[0]["score"] == 100
    agent.chat("increase to 5 years")
    assert agent.shortlist[0]["contradicted"] == ["5+ years"]
    agent.chat("remove minimum experience")
    assert not agent.shortlist[0]["gaps"]
    agent.chat("Make AWS mandatory")
    assert agent.shortlist[0]["unverified"] == ["aws"]


def test_no_op_and_invalid_edits_keep_the_report():
    agent = MatchingAgent(demo())
    original = agent.chat("Find React developers")
    with patch.object(agent, "rag_search") as search:
        assert "unchanged" in agent.chat("require React")
        agent.chat("remove React")
        agent.chat("JD: ???")
        assert agent.chat("show report") == original
        assert snapshot(agent).values["jd"] == "Find React developers"
        search.assert_not_called()


def test_reset_while_approval_is_pending():
    agent = MatchingAgent(demo())
    agent.chat("React")
    agent.chat("approve")
    agent.chat("/reset")
    agent.chat("yes")
    assert not snapshot(agent).values["approved"]
    assert not agent.shortlist


def test_structured_approval_with_manual_criteria():
    from core.models import JobRequirements

    parser = Mock()
    parser.classify.side_effect = ["search", "approve"]
    parser.extract_requirements.return_value = JobRequirements(
        mandatory_skills=["react"],
        preferred_skills=[],
        minimum_experience_years=0,
        other_requirements=["portfolio"],
    )
    agent = MatchingAgent({"A": "Built React apps."}, parser=parser)
    agent.chat("Find React developers with a portfolio")
    prompt = agent.chat("Let's move forward with these candidates")
    assert "portfolio" in prompt
    assert snapshot(agent).values["pending_ids"] == ["A"]
    agent.chat("yes")
    assert snapshot(agent).values["approved_ids"] == ["A"]
    assert parser.classify.call_count == 2
