"""Exercise the real graph and model adapter without an API key or network."""

import json

import cohere
import httpx

from core.llm import RecruiterParser, cohere_chat
from matching_agent import MatchingAgent, demo, load_resumes


def chat_model(client):
    """The real adapter, talking to a fake server."""
    model = cohere_chat(
        model="command-a-03-2025", cohere_api_key="test-only", temperature=0
    )
    model.client = cohere.Client(api_key="test-only", httpx_client=client)
    return model


def tool_response(name, data):
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(data)},
    }
    return httpx.Response(
        200,
        json={
            "id": "synthetic",
            "finish_reason": "TOOL_CALL",
            "message": {"role": "assistant", "tool_calls": [call]},
        },
    )


def test_langchain_structured_outputs_and_tool_binding():
    responses = [
        ("IntentResult", {"intent": "search"}),
        (
            "JobRequirements",
            {
                "mandatory_skills": ["react"],
                "preferred_skills": [],
                "minimum_experience_years": 3,
                "other_requirements": [],
            },
        ),
        (
            "ResumeAnalysis",
            {
                "references": [
                    {"skill": "react", "sentence": 1, "kind": "experience"},
                    {"skill": "react", "sentence": 2, "kind": "project"},
                ]
            },
        ),
        ("IntentResult", {"intent": "interview"}),
        ("generate_interview_questions", {"candidate_id": "#1"}),
    ]

    def reply(request):
        body = json.loads(request.content)
        name, data = responses.pop(0)
        assert body["tools"][0]["function"]["name"] == name
        if name != "ResumeAnalysis":
            assert "Built React portals" not in request.content.decode()
        assert body["tool_choice"] == "REQUIRED"
        if name == "ResumeAnalysis":
            assert "sentence" in json.dumps(body["tools"])
        return tool_response(name, data)

    with httpx.Client(transport=httpx.MockTransport(reply)) as client:
        parser = RecruiterParser(chat_model(client))
        agent = MatchingAgent(
            {"A": "3 years of React. Built React portals."},
            parser=parser,
            analyzer=parser.analyze_resume,
        )
        agent.chat("React and 3 years")
        assert agent.shortlist[0]["score"] == 100
        assert "trade-off" in agent.chat("Questions for the top candidate")
        assert not responses


def test_full_synthetic_file_pipeline(tmp_path):
    for cid, text in demo().items():
        (tmp_path / f"{cid}.txt").write_text(text, encoding="utf-8")
    sources = {}
    agent = MatchingAgent(
        load_resumes(tmp_path, sources), directory=tmp_path, sources=sources
    )
    agent.chat("Find React candidates with 3+ years experience, AWS preferred")
    snapshot = agent.graph.get_state(agent.config).values
    assert len(snapshot["retrieved"]) == 100
    assert len(set(snapshot["finalists"])) == 10
    assert snapshot["report_data"]["candidates"][0]["source"] == "Jane.txt"
    assert "John" in agent.chat("Compare the top 3 matches side by side")
    agent.chat("Make AWS mandatory")
    assert "Jane?" in agent.chat("Approve the final shortlist")
    agent.chat("yes")
    assert agent.graph.get_state(agent.config).values["approved_ids"] == ["Jane"]


def test_real_adapter_offers_every_tool_without_sending_resumes():
    calls = [
        ("IntentResult", {"intent": "tool"}),
        ("read_file", {"candidate_id": "A"}),
    ]

    def reply(request):
        body = json.loads(request.content)
        assert "Built React portals" not in request.content.decode()
        name, data = calls.pop(0)
        offered = {t["function"]["name"] for t in body["tools"]}
        if name == "read_file":
            assert body["tool_choice"] == "REQUIRED"
            assert offered >= {"list_files", "search_in_file", "delete_file"}
            assert "state" not in json.dumps(body["tools"])
        return tool_response(name, data)

    with httpx.Client(transport=httpx.MockTransport(reply)) as client:
        agent = MatchingAgent({"A": "Built React portals."}, parser=RecruiterParser(chat_model(client)))
        assert agent.chat("open A's resume") == "Built React portals."
        assert not calls
