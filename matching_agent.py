"""Resume screening with a resumable LangGraph session per recruiter."""

import re
from pathlib import Path
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage

from tools import fs_tools as fs
from core import reporting
from core.experience import assess
from core.llm import RecruiterParser
from core.models import JobRequirements, ScoreWeights
from core.requests import digits, file_intent, is_edit, is_question, is_search
from core.samples import demo
from rag.rag_pipeline import ResumeIndex
from core.screening import (
    SCREEN_SIZE,
    SHORTLIST_SIZE,
    SKILLS,
    YEARS,
    canonical,
    check_experience,
    extract_evidence,
    extract_requirements,
    initial_screen,
    join,
    mentions,
    normalize,
    priority,
    ranking_changes,
    recommend,
    score_candidate,
    skills_in,
    year_digits,
)
from core.state import State
from tools.agent_tools import (
    FILE_COMMANDS,
    build_tools,
    choose_tool,
    file_request,
    model_arguments,
    tool_message,
)

__all__ = ["MatchingAgent", "State", "demo", "extract_requirements", "load_resumes"]


def load_resumes(directory, sources=None):
    docs = {}
    for item in fs.list_files(str(directory)):
        if "error" in item:
            raise ValueError(item["error"])
        path = Path(item["path"])
        if not path.is_symlink() and path.suffix.lower() in fs.SUPPORTED_EXTENSIONS:
            result = fs.read_file(str(path))
            if not result["success"] or not result["content"].strip():
                raise ValueError(result.get("error", f"No readable text in {path}"))
            if path.stem in docs:
                raise ValueError(f"Duplicate candidate ID {path.stem}")
            docs[path.stem] = result["content"]
            if sources is not None:
                sources[path.stem] = path.name
    if not docs:
        raise ValueError("No resumes found")
    return docs


class MatchingAgent:
    def __init__(
        self,
        docs,
        *,
        sources=None,
        directory=None,
        thread_id="screening",
        checkpointer=None,
        parser: RecruiterParser | None = None,
        analyzer=None,
        weights: ScoreWeights | None = None,
        screen_size=SCREEN_SIZE,
        allow_file_changes=True,
    ):
        self.screen_size = max(screen_size, SHORTLIST_SIZE)
        self.allow_file_changes = allow_file_changes
        self.parser = parser
        self.analyzer = analyzer
        self.weights = weights or ScoreWeights()
        self.sources = sources or {}
        self.docs = docs
        self.index = ResumeIndex(docs, sources)
        self.tools = build_tools(self, directory, sources or {})
        self.checkpointer = checkpointer
        self.graph = None
        self.config = {"configurable": {"thread_id": thread_id}}

    def parse_jd(self, state):
        q = state["query"].strip()
        lower = q.lower()
        history = state.get("history", []) + [("user", q)]
        action = "search"
        if lower == "/candidate" or lower.startswith("/candidate "):
            rows = state.get("report_data", {}).get("candidates", [])
            try:
                row = self.resolve(q.partition(" ")[2].strip(), rows)
                answer = reporting.candidate_markdown(row)
            except ValueError:
                answer = "Specify one shortlisted ID, for example /candidate Jane."
            return {
                "action": "notice",
                "intent": "candidate",
                "history": history,
                "answer": answer,
            }
        if lower.startswith("/") and q.partition(" ")[0] not in FILE_COMMANDS:
            return {
                "action": "notice",
                "intent": "clarify",
                "history": history,
                "answer": "Unknown command. Enter /help for commands.",
            }
        if not lower:
            return {
                "history": history,
                "action": "notice",
                "intent": "clarify",
                "answer": "Enter a job description or follow-up.",
            }
        if lower in ("done", "quit", "exit"):
            action = "end"
        elif re.fullmatch(
            r"(?:please )?approve(?: (?:the )?(?:final )?shortlist)?[.!]?", lower
        ):
            action = "approve"
        elif lower in ("show changes", "what changed?", "what changed", "show report"):
            return {
                "history": history,
                "action": "notice",
                "intent": "review",
                "answer": (state.get("report") or "Start with a job description.")
                if lower == "show report"
                else "\n".join(state.get("changes", [])) or "No ranking changes yet.",
            }
        elif q.partition(" ")[0] in FILE_COMMANDS:
            action = "file"
        elif self.parser:
            try:
                intent = self.parser.classify(q, bool(state.get("requirements")))
            except ValueError:
                intent = "clarify"
            if intent == "edit" and is_question(q):
                intent = "candidate"
            if intent == "tool":
                action = "tool"
            else:
                keep = intent in ("search", "edit", "approve")
                action = intent if keep else "inspect"
            return {"history": history, "action": action, "intent": intent}
        elif file_intent(q):
            return {
                "history": history,
                "action": "file",
                "intent": "file",
                "pending_tool": self.plain_file_request(q),
            }
        elif is_search(q):
            action = "search"
        elif lower.startswith(
            ("compare", "why", "show", "interview", "generate", "questions")
        ):
            action = "inspect"
        elif state.get("requirements"):
            asked = is_question(q) or self.asks_about_candidate(
                lower, state.get("shortlist", [])
            )
            action = "inspect" if asked and not is_edit(q) else "edit"
        elif is_question(q) and not skills_in(lower) and not re.search(YEARS, lower):
            action = "inspect"
        intent = action
        if action == "inspect":
            if re.search("interview|should i ask|questions? for", lower):
                intent = "interview"
            elif lower.startswith("why"):
                intent = "explain"
            elif (
                not lower.startswith("compare")
                and len(self.selected_ids(lower, state.get("shortlist", []))) < 2
            ):
                intent = "candidate"
            else:
                intent = "compare"
        return {
            "intent": intent,
            "history": history,
            "action": action,
        }

    def asks_about_candidate(self, q, shortlist):
        """True for requests such as "is Jane any good" that name no criteria."""
        if not shortlist or is_edit(q):
            return False
        parsed = extract_requirements(q)
        if parsed["must"] or parsed["nice"] or re.search(YEARS, q):
            return False
        return bool(self.selected_ids(q, shortlist)) or any(
            mentions(q, cid) for cid in self.docs if len(cid) > 1
        )

    def plain_file_request(self, query):
        """Turn "show me John's resume" into a tool call on a loaded profile."""
        name, who, keyword = file_intent(query)
        if name == "list_files":
            return {"name": name, "args": {}}
        cid = self.loaded_id(who)
        if cid is None:
            return {"error": f"No loaded resume for {who}."}
        args = {"candidate_id": cid}
        if keyword:
            args["keyword"] = keyword
        return {"name": name, "args": args}

    def loaded_id(self, who):
        """Match a name to one loaded profile. Paths never match."""
        who = who.strip().lower()
        exact = [c for c in self.docs if c.lower() == who]
        matches = exact or [
            c for c in self.docs if who in re.split(r"[_ -]", c.lower())
        ]
        return matches[0] if len(matches) == 1 else None

    def skill_answer(self, skills, names, shortlist):
        """Answer "who knows AWS?" from the finalists' resumes."""
        lines = []
        rows = [r for r in shortlist if not names or r["id"] in names]
        for skill in sorted(skills):
            need = {"must": [skill], "nice": [], "years": 0}
            found = []
            for row in rows:
                evidence = extract_evidence(row["id"], self.docs[row["id"]], need)
                if skill in evidence["strengths"]:
                    found.append(f"- {row['id']}: {evidence['evidence'][skill]}")
            if found:
                lines += [f"{skill}: {len(found)} of {len(rows)}", *found]
            elif names:
                lines.append(f"{skill}: not shown for {join(names)}.")
            else:
                lines.append(f"{skill}: None of the top {len(rows)} shows it.")
        return "\n".join(lines)

    def candidate_answer(self, q, shortlist):
        names = self.selected_ids(q, shortlist)
        asked = skills_in(q)
        if asked and "hire" not in q:
            return self.skill_answer(asked, names, shortlist)
        minimum = re.search(YEARS, q)
        if minimum and not names:
            found = [r for r in shortlist if (r["years"] or 0) >= float(minimum[1])]
            listed = join([f"{r['id']} ({r['years']:g})" for r in found])
            return f"Finalists with {minimum[1]}+ relevant years: {listed}"
        if len(names) > 1:
            return self.compare_candidates(names, shortlist=shortlist)
        if names:
            return reporting.summary(self.resolve(names[0], shortlist))
        outside = [c for c in self.docs if len(c) > 1 and mentions(q, c)]
        if outside:
            return f"{outside[0]} is not in the top 10 for these requirements."
        if re.search(r"\b(best|strongest)\b", q):
            return reporting.summary(shortlist[0])
        if "hire" in q:
            return "\n".join(f"{r['id']}: {r['recommendation']}" for r in shortlist)
        return f"Name a shortlisted candidate, for example {shortlist[0]['id']}."

    def structured_requirements(self, state):
        query = state["query"]
        try:
            if state["action"] == "edit":
                old = state.get("requirements")
                if not old:
                    return {"action": "help"}
                current = JobRequirements(
                    mandatory_skills=old["must"],
                    preferred_skills=old["nice"],
                    minimum_experience_years=old["years"],
                    other_requirements=state.get("other_requirements", []),
                )
                result = self.parser.refine(query, current)
            else:
                result = JobRequirements.model_validate(
                    self.tools["extract_requirements"].invoke({"jd": query})
                )
        except ValueError:
            return {"action": "help"}

        # Keep the existing screening API while retaining criteria for human review.
        criteria = {
            "must": result.mandatory_skills,
            "nice": result.preferred_skills,
            "years": result.minimum_experience_years,
        }
        # A model-proposed label must be an approved job skill before it can affect ranking.
        for key in ("must", "nice"):
            skills = [canonical(term) for term in criteria[key]]
            if not set(skills).issubset(SKILLS):
                return {"action": "help"}
            criteria[key] = list(dict.fromkeys(skills))
        if not any(criteria.values()):
            return {"action": "help"}
        return {
            "requirements": criteria,
            "other_requirements": result.other_requirements,
        }

    def requirements(self, state):
        update = (
            self.structured_requirements(state)
            if self.parser
            else self.local_requirements(state)
        )
        if update.get("action") == "help":
            return update
        req = update["requirements"]
        old = state.get("requirements", {})
        editing = state["action"] == "edit"
        if not any(req.values()):
            return {
                "action": "notice",
                "answer": "Keep at least one criterion. The previous search is unchanged.",
            }
        other = update.get(
            "other_requirements", state.get("other_requirements", []) if editing else []
        )
        if (
            editing
            and old
            and other == state.get("other_requirements", [])
            and all(set(old[key]) == set(req[key]) for key in ("must", "nice"))
            and old["years"] == req["years"]
        ):
            return {
                "action": "notice",
                "answer": "Requirements unchanged. Kept the current rankings.",
            }
        return {
            "requirements": req,
            "other_requirements": other,
            "previous_requirements": old,
            "jd": state["jd"] if editing else state["query"].strip(),
        }

    def local_requirements(self, state):
        q = year_digits(state["query"].lower())
        parsed = self.tools["extract_requirements"].invoke({"jd": q})
        req = {
            "must": parsed["mandatory_skills"],
            "nice": parsed["preferred_skills"],
            "years": parsed["minimum_experience_years"],
        }
        old = state.get("requirements")
        clear_minimum = (
            old
            and state["action"] == "edit"
            and re.fullmatch(
                r"(?:drop|clear|remove|ignore) (?:the )?(?:minimum )?experience(?: requirement)?[.!]?",
                q.strip(),
            )
        )
        if (
            not any(req.values())
            and not (old and state["action"] == "edit" and skills_in(q))
            and not (old and re.search(YEARS, q))
            and not clear_minimum
        ):
            return {"action": "help"}
        if state["action"] == "edit":
            req.update(self.edit_skills(q, old))
            if not re.search(YEARS, q) and not clear_minimum:
                req["years"] = old["years"]
        return {"requirements": req}

    @staticmethod
    def edit_skills(q, old):
        """Apply "add", "drop", "make optional" and "replace X with Y" to the skills."""
        must, nice = set(old["must"]), set(old["nice"])
        q = normalize(q).replace("\u2019", "'")

        skills = skills_in
        swap = re.search(r"\b(?:replace|swap) (.+?) (?:with|for) (.+)", q)
        instead = re.search(r"(.+?)\binstead of\b(.+)", q)
        if swap or instead:
            removed = skills(swap[1] if swap else instead[2])
            added = skills(swap[2] if swap else instead[1])
            if removed & nice and not removed & must:
                nice = (nice - removed) | (added - must)
            else:
                must, nice = (must - removed) | added, nice - added
            return {"must": sorted(must), "nice": sorted(nice - removed)}

        clauses = re.split(
            r"[,;]|\.\s|\bbut\b|\band (?=we |i |also |add |make |require |remove |drop )", q
        )
        for clause in clauses:
            found = skills(clause)
            if re.search(
                r"^\s*no\b|\b(remove|drop|ignore|without|forget|no longer|no more|no need|"
                r"don't need|do not need|isn't (?:needed|required|necessary)|"
                r"not (?:needed|required|necessary|mandatory|essential))\b",
                clause,
            ):
                must, nice = must - found, nice - found
            elif re.search(
                r"optional|preferred|desirable|bonus|(?:nice|good)[- ]to[- ]have|"
                r"ideally|advantage|a (?:big |strong )?plus",
                clause,
            ):
                must, nice = must - found, nice | found
            else:
                must, nice = must | found, nice - found
        return {"must": sorted(must), "nice": sorted(nice)}

    def rag_search(self, question: str):
        return self.index.search(question)

    def search(self, state):
        r = state["requirements"]
        groups = self.tools["rag_search"].invoke(
            {"question": " ".join(r["must"] + r["nice"])}
        )
        return {"retrieved": list(groups), "chunk_ids": groups}

    def screen(self, state: State):
        return {
            "finalists": initial_screen(
                self.docs,
                state["chunk_ids"],
                state["requirements"],
                self.screen_size,
            )
        }

    def analyze(self, state: State):
        req = state["requirements"]
        rows = []
        for cid in state["finalists"]:
            evidence = extract_evidence(cid, self.docs[cid], req, self.analyzer)
            row = check_experience(evidence, req["years"])
            row["depth"] = assess(self.docs[cid], row["strengths"])
            rows.append(row)
        return {"evaluations": rows}

    def rank(self, state: State):
        scored = [
            score_candidate(row, state["requirements"], self.weights)
            for row in state["evaluations"]
        ]
        return {
            "shortlist": sorted(scored, key=priority),
            "previous_rankings": state.get("shortlist", []),
        }

    def recommendations(self, state: State):
        rows = [
            {**row, **recommend(row, state.get("other_requirements", []))}
            for row in state["shortlist"]
        ]
        changes = ranking_changes(state["previous_rankings"], rows)
        old = state["previous_requirements"]
        if old:
            summary = []
            for key, label in (("must", "Mandatory"), ("nice", "Preferred")):
                if set(old[key]) != set(state["requirements"][key]):
                    summary.append(
                        f"{label}: {join(old[key])} → {join(state['requirements'][key])}"
                    )
            if old["years"] != state["requirements"]["years"]:
                summary.append(
                    f"Minimum years: {old['years']:g} → {state['requirements']['years']:g}"
                )
            changes = summary + (changes or ["Rankings unchanged."])
        return {
            "shortlist": rows,
            "changes": changes,
        }

    @property
    def shortlist(self):
        """Use the latest session state for direct calls outside a graph node."""
        if self.graph is None:
            return []
        state = self.graph.get_state(self.config).values
        return state.get("shortlist", [])

    def resolve(self, name, shortlist=None):
        if shortlist is None:
            shortlist = self.shortlist
        exact = [r for r in shortlist if r["id"].lower() == name.lower()]
        matches = exact or [
            r for r in shortlist if name.lower() in re.split(r"[_ -]", r["id"].lower())
        ]
        if len(matches) != 1:
            raise ValueError(f"Use a unique shortlisted ID for {name}")
        return matches[0]

    def compare_candidates(self, candidate_ids: list[str], *, shortlist=None):
        rows = [self.resolve(cid, shortlist) for cid in candidate_ids]
        return reporting.comparison(rows)

    def generate_interview_questions(self, candidate_id: str, *, shortlist=None):
        row = self.resolve(candidate_id, shortlist)
        return "\n".join(reporting.questions(row))

    @staticmethod
    def selected_ids(q, shortlist):
        q = digits(q)
        ids = []
        for row in shortlist:
            cid = row["id"]
            match = mentions(q, cid) or mentions(q, re.split(r"[_ -]", cid)[0])
            if match:
                ids.append((match.start(), cid))
        names = [cid for _, cid in sorted(ids)]
        top = re.search(r"top\s*(\d+)", q)
        if top:
            names = [r["id"] for r in shortlist[: int(top[1])]]
        return names

    def inspect(self, q, shortlist, intent=None):
        if intent == "clarify":
            return "Please clarify the search, requirement change or candidate request."
        if not shortlist:
            return "Start with a job description."
        if intent == "candidate":
            return self.candidate_answer(q, shortlist)
        names = self.selected_ids(q, shortlist)
        if intent == "interview" or re.search("question|interview", q):
            return (
                self.generate_interview_questions(names[0], shortlist=shortlist)
                if len(names) == 1
                else "Specify one shortlisted ID."
            )
        if len(names) < 2:
            return "Specify two shortlisted IDs or compare the top 3."
        result = self.compare_candidates(names, shortlist=shortlist)
        if intent == "explain" or q.startswith("why"):
            a, b = [r for r in shortlist if r["id"] in names][:2]
            if a["ready_for_review"] != b["ready_for_review"]:
                reason = "unresolved checks for " + b["id"]
            elif a["score"] == b["score"] and a["years"] != b["years"]:
                reason = (
                    f"equal scores, then more relevant experience "
                    f"({reporting.years(a)} vs {reporting.years(b)} years)"
                )
            elif a["score"] == b["score"]:
                reason = "equal scores and experience, so the order is alphabetical"
            else:
                reason = (
                    "weighted points ("
                    + ", ".join(
                        f"{key} {points:g} vs {b['breakdown'][key]:g}"
                        for key, points in a["breakdown"].items()
                        if points != b["breakdown"][key]
                    )
                    + ")"
                )
            result += f"\n{a['id']} ranks above {b['id']} because of {reason}."
        return result

    def report(self, state: State):
        shortlist = state.get("shortlist", [])
        if state["action"] == "tool_result":
            answer = state["messages"][-1].content
        elif state["action"] == "notice":
            answer = state["answer"]
        elif state["action"] == "inspect":
            answer = self.inspect(
                state["query"].lower(), shortlist, state.get("intent")
            )
        elif state["action"] == "help":
            answer = "Specify a supported skill or years of experience. Try React and 3+ years."
        else:
            snapshot = reporting.build_report(state, self.sources, self.index.chunks)
            answer = reporting.markdown(snapshot)
        update = {
            "answer": answer,
            "history": state["history"] + [("assistant", answer)],
            "messages": [AIMessage(content=answer)],
            "status": "waiting",
        }
        if state["action"] in ("search", "edit"):
            update["report"] = answer
            update["report_data"] = snapshot
        return update

    def reset(self):
        """Switch to a fresh thread without erasing completed checkpoints."""
        self.config = {"configurable": {"thread_id": uuid4().hex}}

    def understand_intent(self, state: State):
        update = self.parse_jd(state)
        update.setdefault("pending_tool", None)
        if "approved" not in state:
            update.update(approved=False, approved_ids=[])
        update["messages"] = [HumanMessage(content=state["query"])]
        update["status"] = "ended" if update["action"] == "end" else "processing"
        return update

    def plan_tool(self, state: State):
        query = state["query"].strip()
        rows = state.get("shortlist", [])
        pending = state.get("pending_tool")
        try:
            if state["action"] == "tool":
                name, args = choose_tool(
                    self.parser.model, self.tools, query, rows, self.loaded_id
                )
            elif pending:
                if "error" in pending:
                    return {"action": "notice", "answer": pending["error"]}
                name, args = pending["name"], pending["args"]
            elif state["action"] == "file":
                name, args = file_request(query)
            elif not rows or state["intent"] not in ("compare", "interview"):
                return {"action": "inspect"}
            else:
                compare = state["intent"] == "compare"
                name = (
                    "compare_candidates" if compare else "generate_interview_questions"
                )
                if self.parser:
                    args = model_arguments(
                        self.parser.model, self.tools[name], query, rows
                    )
                else:
                    names = self.selected_ids(query.lower(), rows)
                    if (compare and len(names) < 2) or (
                        not compare and len(names) != 1
                    ):
                        return {"action": "inspect"}
                    args = (
                        {"candidate_ids": names}
                        if compare
                        else {"candidate_id": names[0]}
                    )
        except ValueError:
            return {
                "action": "notice",
                "answer": "Check the candidate IDs or file command and try again.",
            }
        if name in ("write_file", "delete_file"):
            if not self.allow_file_changes:
                return {
                    "action": "notice",
                    "answer": "Saving and deleting files is not available here.",
                }
            return {
                "action": "confirm",
                "status": "confirming_file",
                "pending_tool": {"name": name, "args": args},
            }
        return {"action": "tool_result", "messages": [tool_message(name, args)]}

    def prepare_approval(self, state):
        rows = state.get("shortlist", [])
        ids = [row["id"] for row in rows if row["ready_for_review"]]
        if not ids:
            return {
                "action": "notice",
                "answer": "No eligible shortlist to approve. Start or refine the search.",
            }
        omitted = len(rows) - len(ids)
        prompt = (
            f"Approve for further screening: {join(ids)}? "
            f"{omitted} with unresolved checks excluded. "
        )
        if state.get("other_requirements"):
            prompt += (
                "Confirm you reviewed these additional criteria: "
                + join(state["other_requirements"])
                + ". "
            )
        prompt += "Reply yes to approve, no to cancel, or enter a follow-up."
        return {
            "status": "confirming_approval",
            "approval_prompt": prompt,
            "pending_ids": ids,
            "messages": [AIMessage(content=prompt)],
            "history": state["history"] + [("assistant", prompt)],
        }

    def confirm_approval(self, state):
        from langgraph.types import interrupt

        reply = interrupt(state["approval_prompt"])
        choice = reply.strip().lower()
        if choice not in ("yes", "no", "cancel"):
            return {
                "action": "continue",
                "feedback": reply,
                "query": reply,
                "pending_ids": [],
                "approval_prompt": "",
            }
        user = HumanMessage(content=reply)
        history = state["history"] + [("user", reply)]
        if choice != "yes":
            return {
                "action": "notice",
                "answer": "Approval cancelled. The shortlist is unchanged.",
                "pending_ids": [],
                "approval_prompt": "",
                "history": history,
                "messages": [user],
                "feedback": reply,
            }
        ids = state["pending_ids"]
        answer = (
            f"Shortlist approved for further screening: {join(ids)}. Session complete."
        )
        return {
            "action": "approved",
            "status": "approved",
            "approved": True,
            "approved_ids": ids,
            "pending_ids": [],
            "approval_prompt": "",
            "feedback": reply,
            "answer": answer,
            "history": history + [("assistant", answer)],
            "messages": [user, AIMessage(content=answer)],
        }

    def build_graph(self):
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.graph import END, START, StateGraph
        from langgraph.prebuilt import ToolNode
        from langgraph.types import interrupt

        def feedback(state):
            reply = interrupt(state["answer"])
            return {"query": reply, "feedback": reply}

        def confirm_file(state):
            name, args = state["pending_tool"]["name"], state["pending_tool"]["args"]
            reply = interrupt(
                f"{name} summaries/{args['filename']}? Type yes to confirm."
            )
            if reply.strip().lower() != "yes":
                return {"action": "notice", "answer": "File operation cancelled."}
            return {"action": "tool_result", "messages": [tool_message(name, args)]}

        def route_intent(state):
            if state["action"] in ("end", "approve", "notice"):
                return state["action"]
            if state["action"] in ("search", "edit"):
                return "search_or_edit"
            return "follow_up_or_file"

        graph = StateGraph(State)
        graph.add_node("understand_intent", self.understand_intent)
        graph.add_node("prepare_approval", self.prepare_approval)
        graph.add_node("confirm_approval", self.confirm_approval)
        graph.add_node("extract_requirements", self.requirements)
        graph.add_node("search_resumes", self.search)
        graph.add_node("initial_screening", self.screen)
        graph.add_node("deep_analysis", self.analyze)
        graph.add_node("rank_candidates", self.rank)
        graph.add_node("generate_recommendation", self.recommendations)
        graph.add_node("plan_tool", self.plan_tool)
        graph.add_node("confirm_file", confirm_file)
        graph.add_node(
            "tools",
            ToolNode(
                [
                    t
                    for name, t in self.tools.items()
                    if name not in ("rag_search", "extract_requirements")
                ],
                handle_tool_errors="Could not run that tool. Check the ID or command.",
            ),
        )
        graph.add_node("generate_report", self.report)
        graph.add_node("human_feedback", feedback)
        graph.add_edge(START, "understand_intent")
        graph.add_conditional_edges(
            "understand_intent",
            route_intent,
            {
                "search_or_edit": "extract_requirements",
                "follow_up_or_file": "plan_tool",
                "approve": "prepare_approval",
                "notice": "generate_report",
                "end": END,
            },
        )
        graph.add_conditional_edges(
            "prepare_approval",
            lambda s: s["action"],
            {"approve": "confirm_approval", "notice": "generate_report"},
        )
        graph.add_conditional_edges(
            "confirm_approval",
            lambda s: s["action"],
            {
                "approved": END,
                "notice": "generate_report",
                "continue": "understand_intent",
            },
        )
        graph.add_conditional_edges(
            "extract_requirements",
            lambda s: "clarify" if s["action"] in ("help", "notice") else "ready",
            {"clarify": "generate_report", "ready": "search_resumes"},
        )
        graph.add_edge("search_resumes", "initial_screening")
        graph.add_edge("initial_screening", "deep_analysis")
        graph.add_edge("deep_analysis", "rank_candidates")
        graph.add_edge("rank_candidates", "generate_recommendation")
        graph.add_edge("generate_recommendation", "generate_report")
        graph.add_conditional_edges(
            "plan_tool",
            lambda s: "reply" if s["action"] in ("inspect", "notice") else s["action"],
            {
                "reply": "generate_report",
                "confirm": "confirm_file",
                "tool_result": "tools",
            },
        )
        graph.add_conditional_edges(
            "confirm_file",
            lambda s: s["action"],
            {"notice": "generate_report", "tool_result": "tools"},
        )
        graph.add_edge("tools", "generate_report")
        graph.add_edge("generate_report", "human_feedback")
        graph.add_edge("human_feedback", "understand_intent")
        if self.checkpointer is None:
            self.checkpointer = InMemorySaver()
        return graph.compile(checkpointer=self.checkpointer)

    def chat(self, query):
        from langgraph.types import Command

        if query.strip().lower() == "/reset":
            self.reset()
            return "New session. Enter a job description."
        if self.graph is None:
            self.graph = self.build_graph()

        # The checkpoint determines whether this is a new or interrupted session.
        snapshot = self.graph.get_state(self.config)
        if set(snapshot.next) & {"human_feedback", "confirm_file", "confirm_approval"}:
            payload = Command(resume=query)
        elif snapshot.values:
            raise RuntimeError(
                "This thread has ended. Start a new thread for a new session."
            )
        else:
            payload = {"query": query}

        result = self.graph.invoke(payload, self.config)
        pauses = result.get("__interrupt__", ())
        if pauses:
            return pauses[0].value
        return result["answer"] if result.get("approved") else None


if __name__ == "__main__":
    from cli import main

    main()
