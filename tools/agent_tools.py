"""LangChain tools and the boundary between model requests and local files."""

import json
import re
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from tools import fs_tools as fs
from core.screening import extract_requirements as parse_local

Snapshot = Annotated[dict, InjectedState]
FILE_COMMANDS = {
    "/files": "list_files",
    "/read": "read_file",
    "/find": "search_in_file",
    "/export": "write_file",
    "/delete": "delete_file",
}


def build_tools(agent, directory, sources):
    @tool
    def extract_requirements(jd: str) -> dict:
        """Extract mandatory and preferred skills and minimum experience from a JD."""
        if agent.parser:
            return agent.parser.extract_requirements(jd).model_dump()
        req = parse_local(jd)
        return {
            "mandatory_skills": req["must"],
            "preferred_skills": req["nice"],
            "minimum_experience_years": req["years"],
            "other_requirements": [],
        }

    @tool
    def rag_search(question: str) -> dict:
        """Retrieve resume chunk IDs grouped by candidate."""
        return agent.rag_search(question)

    @tool
    def compare_candidates(candidate_ids: list[str], state: Snapshot) -> str:
        """Compare two or more shortlisted candidate IDs in the requested order."""
        if len(set(candidate_ids)) < 2:
            raise ValueError("Specify two different shortlisted IDs.")
        return agent.compare_candidates(candidate_ids, shortlist=state["shortlist"])

    @tool
    def generate_interview_questions(candidate_id: str, state: Snapshot) -> str:
        """Generate screening questions for a single shortlisted candidate ID."""
        return agent.generate_interview_questions(
            candidate_id, shortlist=state["shortlist"]
        )

    root = Path(directory).resolve() if directory else None

    def source(candidate_id):
        if not root or candidate_id not in sources:
            raise ValueError("Specify a loaded resume ID.")
        path = root / sources[candidate_id]
        if path.is_symlink() or path.resolve().parent != root:
            raise ValueError("Invalid resume path.")
        return str(path)

    @tool
    def list_files() -> str:
        """List candidate IDs in the loaded inventory."""
        if root is None:
            return "\n".join(sorted(agent.docs))
        files = {item.get("name") for item in fs.list_files(str(root))}
        return (
            "\n".join(cid for cid, name in sources.items() if name in files)
            or "No files."
        )

    @tool
    def read_file(candidate_id: str) -> str:
        """Read a resume by inventory ID."""
        if root is None:
            return agent.docs.get(candidate_id, "Unknown candidate ID.")
        result = fs.read_file(source(candidate_id))
        return result.get("content") or "Unable to read resume."

    @tool
    def search_in_file(candidate_id: str, keyword: str) -> str:
        """Search a loaded resume for literal text."""
        if not keyword.strip():
            raise ValueError("Specify a keyword.")
        if root is None:
            matches = [
                line
                for line in agent.docs.get(candidate_id, "").splitlines()
                if keyword.lower() in line.lower()
            ]
        else:
            result = fs.search_in_file(source(candidate_id), keyword)
            matches = [hit["context"] for hit in result.get("matches", [])]
        return "\n".join(matches) or "No matches."

    @tool
    def write_file(filename: str, state: Snapshot) -> str:
        """Save the latest report after explicit confirmation."""
        path = report_path(filename)
        if not state.get("report") or path.exists():
            return "A report and a new filename are required."
        content = state["report"]
        if path.suffix == ".json":
            content = json.dumps(state["report_data"], ensure_ascii=False, indent=2)
        result = fs.write_file(str(path), content, overwrite=False)
        return "Report saved." if result["success"] else "Report could not be saved."

    @tool
    def delete_file(filename: str) -> str:
        """Remove a report from summaries after explicit confirmation."""
        result = fs.delete_file(str(report_path(filename)))
        return (
            "Report deleted." if result["success"] else "Report could not be deleted."
        )

    return {
        t.name: t
        for t in (
            extract_requirements,
            rag_search,
            compare_candidates,
            generate_interview_questions,
            list_files,
            read_file,
            search_in_file,
            write_file,
            delete_file,
        )
    }


def report_path(filename):
    root = Path("summaries")
    path = root / filename
    if (
        not re.fullmatch(r"[A-Za-z0-9_-]+\.(?:md|json)", filename)
        or root.is_symlink()
        or path.is_symlink()
    ):
        raise ValueError(
            "Use a simple filename such as shortlist.md or shortlist.json."
        )
    return path


def file_request(query):
    command, _, value = query.partition(" ")
    name = FILE_COMMANDS[command]
    value = value.strip()
    if command == "/files":
        return name, {}
    if command in ("/export", "/delete"):
        report_path(value)
        return name, {"filename": value}
    if command == "/find":
        cid, _, keyword = value.partition(" ")
        return name, {"candidate_id": cid, "keyword": keyword}
    return name, {"candidate_id": value}


def tool_message(name, args):
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": uuid4().hex}]
    )


MODEL_TOOLS = (
    "list_files",
    "read_file",
    "search_in_file",
    "compare_candidates",
    "generate_interview_questions",
    "write_file",
    "delete_file",
)


def choose_tool(model, tools, query, shortlist, resolve):
    """Let the model pick a tool. Only the request is sent, never resume text."""
    bound = model.bind_tools(
        [tools[name] for name in MODEL_TOOLS],
        tool_choice="required",
        parallel_tool_calls=False,
    )
    response = bound.invoke(
        [
            (
                "system",
                "Choose one tool for the recruiter's request. Use the candidate name "
                "as written, or #1, #2 for ranks. Do not guess missing values.",
            ),
            ("human", query),
        ]
    )
    calls = response.tool_calls
    if len(calls) != 1 or calls[0]["name"] not in MODEL_TOOLS:
        raise ValueError("Expected one tool call.")
    name, args = calls[0]["name"], calls[0]["args"]
    by_rank = {f"#{i}": row["id"] for i, row in enumerate(shortlist, 1)}

    def candidate(value):
        cid = by_rank.get(value) or resolve(str(value))
        if cid is None:
            raise ValueError("Specify a loaded resume ID.")
        return cid

    if name == "list_files":
        return name, {}
    if name in ("write_file", "delete_file"):
        filename = str(args.get("filename", ""))
        report_path(filename)
        return name, {"filename": filename}
    if name == "compare_candidates":
        ids = [candidate(value) for value in args.get("candidate_ids", [])]
        return name, {"candidate_ids": ids}
    clean = {"candidate_id": candidate(args.get("candidate_id"))}
    if name == "search_in_file":
        clean["keyword"] = str(args.get("keyword", ""))
    return name, clean


def model_arguments(model, selected_tool, query, shortlist):
    """Only send the request and shortlist size. Resolve rank aliases locally."""
    bound = model.bind_tools(
        [selected_tool], tool_choice=selected_tool.name, parallel_tool_calls=False
    )
    response = bound.invoke(
        [
            (
                "system",
                (
                    f"Select candidates from {len(shortlist)} ranked entries. Use #1, #2 etc. "
                    "for ranks or explicit IDs from the user. Do not guess missing IDs."
                ),
            ),
            ("human", query),
        ]
    )
    calls = response.tool_calls
    if len(calls) != 1 or calls[0]["name"] != selected_tool.name:
        raise ValueError("Expected one candidate tool call.")
    args = calls[0]["args"]
    by_rank = {f"#{i}": row["id"] for i, row in enumerate(shortlist, 1)}
    ids = set(by_rank.values())
    compare = selected_tool.name == "compare_candidates"
    raw = args.get("candidate_ids") if compare else [args.get("candidate_id")]
    if not isinstance(raw, list) or not all(isinstance(cid, str) for cid in raw):
        raise ValueError("Invalid candidate IDs.")
    names = [by_rank.get(cid, cid) for cid in raw]
    if (
        not set(names) <= ids
        or len(set(names)) != len(names)
        or len(names) < (2 if compare else 1)
    ):
        raise ValueError("Specify valid shortlisted IDs.")
    return {"candidate_ids": names} if compare else {"candidate_id": names[0]}
