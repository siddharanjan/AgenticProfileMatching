"""Interactive Rich terminal for the matching graph."""

import argparse
import re
from pathlib import Path

from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

from core.llm import RecruiterParser
from matching_agent import MatchingAgent, demo, load_resumes
from rag.rag_pipeline import enable_cohere
from core.reporting import depth_lines, years
from core.screening import join

HELP = """Search     Find React candidates with 3 years of experience
Refine     Make AWS mandatory  /  Replace React with Python  /  Increase minimum to 5 years
Ask        Tell me about John  /  Who should we hire?
Review     /rankings  /  /candidate Jane  /  show changes  /  show report
Compare    Compare top 3  /  Why did Jane rank higher than John?
Interview  Generate interview questions for Jane
Files      show me John's resume  /  search Jane's resume for React
           /files  /  /read Jane  /  /find Jane React
Export     /export shortlist.md  /  /export shortlist.json
Delete     /delete shortlist.md
Finish     Approve the final shortlist  /  done
Session    /reset  /  /help
Confirm changes with yes or cancel with no."""


def safe(value):
    """Display user and resume content literally, including Rich-like markup."""
    return Text(re.sub(r"[\x00-\x09\x0b-\x1f\x7f-\x9f]", "", str(value)))


def bar(score):
    units = round(score / 10)
    return Text("█" * units + "░" * (10 - units), style="cyan")


def rankings(console, report):
    rows = report["candidates"]
    req = report["requirements"]
    console.rule("Screening summary", style="cyan")
    console.print(
        safe(f"Screened {report['screened']} resumes. Deep review of {len(rows)}.")
    )
    console.print(
        safe(
            f"Required {join(req['must'])} | Minimum years {req['years']:g} | Preferred {join(req['nice'])}"
        )
    )
    if report["manual_checks"]:
        console.print(
            safe("Manual review: " + join(report["manual_checks"])), style="yellow"
        )
    if not any(row["ready_for_review"] for row in rows):
        console.print("No fully supported match among the finalists.", style="yellow")
    table = Table(box=box.SIMPLE_HEAD, header_style="bold cyan", expand=True)
    table.add_column("#", justify="right")
    table.add_column("Candidate")
    table.add_column("Score", justify="right")
    if console.width >= 80:
        table.add_column("Coverage")
    if console.width >= 60:
        table.add_column("Years", justify="right")
    table.add_column("Decision")
    for row in rows:
        cells = [str(row["rank"]), safe(row["id"]), f"{row['score']:g}"]
        if console.width >= 80:
            cells.append(bar(row["score"]))
        if console.width >= 60:
            cells.append(years(row))
        style = "green" if row["decision"] == "Hire" else "yellow"
        cells.append(Text(row["decision"], style=style))
        table.add_row(*cells)
    console.print(table)
    if report["changes"]:
        for change in report["changes"][:3]:
            console.print(safe(change))
        if len(report["changes"]) > 3:
            console.print("Use 'show changes' for all changes.", style="dim")
    console.print(
        "Use /candidate ID for evidence, points and interview questions.", style="dim"
    )


def detail(console, row):
    console.rule(safe(f"#{row['rank']}  {row['id']}  ·  {row['score']:g}/100"))
    console.print(safe(row["recommendation"]))
    for key, points in row["breakdown"].items():
        console.print(f"{key.title():12}", bar(points), f"{points:6.2f} points")
    for label, key in (
        ("Strengths", "strengths"),
        ("Unverified", "unverified"),
        ("Contradicted or below minimum", "contradicted"),
        ("Preferred gaps", "missing_bonus"),
    ):
        console.print(safe(f"{label}: {join(row[key])}"))
    console.print("Skill depth and recency", style="bold cyan")
    for line in depth_lines(row):
        console.print(safe(line))
    console.print("Resume evidence", style="bold cyan")
    for skill, excerpt in row["evidence"].items():
        console.print(
            safe(
                f"{skill} · {row['source']}, sentence {row['references'][skill]} — {excerpt}"
            )
        )
    if not row["evidence"]:
        console.print("No supporting excerpts found.")
    for title, key in (
        ("Follow-up", "suggestions"),
        ("Interview questions", "questions"),
    ):
        if row[key]:
            console.print(title, style="bold cyan")
            for item in row[key]:
                console.print(safe("• " + item))


def compare(console, answer):
    lines = answer.splitlines()
    grid = [line.split(" | ") for line in lines]
    count = len(grid[0])
    width = max(1, (console.width - 16) // 20)
    for start in range(1, count, width):
        table = Table(box=box.SIMPLE_HEAD, header_style="bold cyan", expand=True)
        table.add_column("Candidate", style="bold")
        for name in grid[0][start : start + width]:
            table.add_column(safe(name), ratio=1)
        for cells in grid[1:]:
            if len(cells) == count:
                table.add_row(
                    safe(cells[0]), *[safe(c) for c in cells[start : start + width]]
                )
        console.print(table)
    for cells in grid[1:]:
        if len(cells) != count:
            console.print(safe(" | ".join(cells)))


def run(agent, console):
    console.rule("Profile matching", style="cyan")
    console.print("Enter a job description, /help for commands, or done to exit.")
    while True:
        try:
            query = console.input("› ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if query.lower() == "/help":
            console.print(HELP)
            continue
        compact = query.lower() == "/rankings"
        if compact:
            query = "show report"
        answer = agent.chat(query)
        if answer is None:
            break
        state = agent.graph.get_state(agent.config).values if agent.graph else {}
        report = state.get("report_data")
        if (
            report
            and answer == state.get("report")
            and (compact or query.lower() != "show report")
        ):
            rankings(console, report)
        elif (
            report and state.get("intent") == "candidate" and answer.startswith("## #")
        ):
            detail(
                console,
                agent.resolve(query.partition(" ")[2].strip(), report["candidates"]),
            )
        elif answer.startswith("Candidate | ") and state.get("intent") in (
            "compare",
            "explain",
        ):
            compare(console, answer)
        else:
            console.print(safe(answer), soft_wrap=True)
        if state.get("approved"):
            break


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "directory",
        nargs="?",
        type=Path,
        help="Resume directory (default: synthetic demo)",
    )
    parser.add_argument(
        "--llm",
        action="store_true",
        help="Send recruiter requests to Cohere for structured parsing",
    )
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help="Send synthetic resume chunks and queries to Cohere for Chroma vector retrieval",
    )
    parser.add_argument(
        "--deep-llm",
        action="store_true",
        help="Send up to ten complete synthetic finalist resumes to Cohere per search",
    )
    args = parser.parse_args()
    if args.deep_llm and (args.directory):
        parser.error("--deep-llm is available only for the synthetic demo")
    if args.hybrid and (args.directory):
        parser.error(
            "--hybrid currently uses the synthetic inventory and requires network access"
        )
    sources = {}
    try:
        model = RecruiterParser.from_env() if args.llm or args.deep_llm else None
        agent = MatchingAgent(
            load_resumes(args.directory, sources) if args.directory else demo(),
            sources=sources,
            directory=args.directory,
            parser=model if args.llm else None,
            analyzer=model.analyze_resume if args.deep_llm else None,
        )
        if args.hybrid:
            import langgraph  # noqa: F401 - check before incurring embedding costs

            enable_cohere(agent.index)
    except ModuleNotFoundError:
        parser.error(
            "Install the model dependencies with python -m pip install -r requirements.txt"
        )
    except ValueError as error:
        parser.error(str(error))
    run(agent, Console())


if __name__ == "__main__":
    main()
