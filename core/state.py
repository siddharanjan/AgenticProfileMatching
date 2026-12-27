"""State stored by LangGraph for one screening thread."""

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from core.screening import Requirements


class State(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    history: list[tuple[str, str]]  # Display transcript without internal tool calls
    query: str
    jd: str
    requirements: Requirements
    other_requirements: list[str]
    retrieved: list[str]
    chunk_ids: dict[str, list[str]]
    finalists: list[str]
    evaluations: list[dict]
    shortlist: list[dict]
    previous_rankings: list[dict]
    changes: list[str]
    answer: str
    report: str
    report_data: dict
    action: str
    intent: str
    feedback: str
    status: str
    previous_requirements: Requirements
    approved: bool
    approved_ids: list[str]
    approval_prompt: str
    pending_ids: list[str]
    pending_tool: dict | None
