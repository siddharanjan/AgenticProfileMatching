"""Cohere settings and embeddings, checked without a network."""

from unittest.mock import Mock, patch

import pytest

from core.config import cohere_model
from rag.rag_pipeline import ResumeIndex, enable_cohere


def test_missing_key_is_reported(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "cohere")
    monkeypatch.setenv("COHERE_API_KEY", " ")
    with pytest.raises(ValueError, match="COHERE_API_KEY"):
        cohere_model()


def test_embeddings_mark_documents_and_queries(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_PROVIDER", "cohere")
    monkeypatch.setenv("COHERE_API_KEY", "test-only")
    monkeypatch.setenv("CHROMA_DIRECTORY", str(tmp_path))
    client = Mock()

    def embed(**request):
        response = Mock()
        response.embeddings.float_ = [[1.0, 0.0] for _ in request["texts"]]
        return response

    client.embed.side_effect = embed
    index = ResumeIndex({f"C{i:03}": "React" for i in range(100)})
    with patch("cohere.ClientV2", return_value=client):
        enable_cohere(index)
        index.search("React")
    calls = [call.kwargs for call in client.embed.call_args_list]
    assert [(c["input_type"], len(c["texts"])) for c in calls] == [
        ("search_document", 96),
        ("search_document", 4),
        ("search_query", 1),
    ]
    assert {c["model"] for c in calls} == {"embed-v4.0"}


@pytest.mark.parametrize(
    "label", ["react developer", "React experience", "knowledge of react"]
)
def test_wordy_model_labels_map_to_skills(label):
    from core.models import JobRequirements
    from matching_agent import MatchingAgent

    parser = Mock()
    parser.classify.return_value = "search"
    parser.extract_requirements.return_value = JobRequirements(
        mandatory_skills=[label],
        preferred_skills=[],
        minimum_experience_years=0,
        other_requirements=[],
    )
    agent = MatchingAgent({"A": "Built React apps."}, parser=parser)
    agent.chat("Find a React developer")
    state = agent.graph.get_state(agent.config).values
    assert state["requirements"]["must"] == ["react"]


def test_model_is_told_the_skill_names():
    from core.llm import RecruiterParser

    model = Mock()
    model.with_structured_output.return_value.invoke.return_value = {
        "mandatory_skills": [],
        "preferred_skills": [],
        "minimum_experience_years": 0,
        "other_requirements": [],
    }
    RecruiterParser(model).extract_requirements("React")
    prompt = str(model.with_structured_output.return_value.invoke.call_args)
    assert "spring_boot" in prompt
