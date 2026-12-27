"""Build one screening snapshot for the graph, terminal and file exports."""

import re
from html import escape

from core.screening import join


def questions(row):
    prompts = []
    for gap in row["gaps"]:
        if gap.endswith("+ years"):
            prompts.append(
                f"Which roles and dates document {gap} of relevant work, excluding overlapping assignments?"
            )
        else:
            prompts.append(
                f"What hands-on experience, if any, can you demonstrate with {gap}?"
            )
    for skill in row["examples"]:
        prompts.append(
            f"On the project using {skill}, which technical trade-off did you make and how did you test it?"
        )
    for skill in row["strengths"]:
        if skill not in row["examples"]:
            prompts.append(
                f"Can you walk through a specific task you completed with {skill} and its outcome?"
            )
    if row["missing_bonus"]:
        prompts.append(
            f"Have you used {join(row['missing_bonus'])} or a related technology? Please give an example."
        )
    return [
        *prompts,
        "What was your individual contribution to your most recent project?",
    ]


def suggestions(row):
    tips = []
    for gap in row["gaps"]:
        if gap.endswith("+ years"):
            tips.append(
                "Provide dates and responsibilities for relevant roles to verify the experience minimum."
            )
        else:
            tips.append(f"Document a project or work sample that demonstrates {gap}.")
    if row["missing_bonus"]:
        tips.append(f"Add examples of {join(row['missing_bonus'])} if applicable.")
    if row["warnings"]:
        tips.append("Check the flagged claims against the original resume.")
    return tips


def build_report(state, sources, chunks):
    candidates = []
    for rank, row in enumerate(state["shortlist"], 1):
        cid = row["id"]
        retrieved = [
            {"chunk_id": key, "section": chunks[key]["section"]}
            for key in state["chunk_ids"][cid][:2]
        ]
        candidates.append(
            {
                **row,
                "rank": rank,
                "source": sources.get(cid, cid),
                "retrieved": retrieved,
                "questions": questions(row),
                "suggestions": suggestions(row),
            }
        )
    return {
        "screened": len(state["retrieved"]),
        "requirements": state["requirements"],
        "manual_checks": state.get("other_requirements", []),
        "changes": state["changes"],
        "candidates": candidates,
    }


def depth_lines(row):
    lines = []
    for skill, d in row.get("depth", {}).items():
        dated = f"{d['years']:g} dated years" if d["years"] is not None else "no dates"
        used = f"last used {d['last_used']}" if d["last_used"] else "recency unknown"
        lines.append(
            f"{skill}: {d['level']}, {d['projects']} project statements, {dated}, {used}"
        )
    return lines


def years(row):
    return "unverified" if row["years"] is None else f"{row['years']:g}"


def summary(row):
    """Short answer to a question about one candidate."""
    lines = [
        f"{row['id']}: {row['score']:g}/100",
        row["recommendation"],
        f"Relevant years: {years(row)}",
        f"Strengths: {join(row['strengths'])}",
        f"Gaps: {join(row['gaps'])}",
        f"Missing preferred skills: {join(row['missing_bonus'])}",
    ]
    lines += [f"Suggestion: {tip}" for tip in suggestions(row)]
    return "\n".join(lines)


def comparison(rows):
    """Keep a plain-text representation for API clients and tool messages."""

    def column(row):
        return [
            row["id"],
            f"{row['score']:g}/100",
            years(row),
            join(row["strengths"]),
            join(row["gaps"]),
            join(row["missing_bonus"]),
            join(row["examples"]),
            "; ".join(depth_lines(row)) or "none",
            ", ".join(f"{key} {value:g}" for key, value in row["breakdown"].items()),
            "; ".join(f"{key} (sentence {n})" for key, n in row["references"].items())
            or "none",
            row["recommendation"],
        ]

    labels = [
        "Candidate",
        "Score",
        "Relevant years",
        "Strengths",
        "Required gaps",
        "Preferred gaps",
        "Projects",
        "Depth",
        "Points",
        "Evidence",
        "Recommendation",
    ]
    columns = [labels, *[column(row) for row in rows]]
    return "\n".join(
        " | ".join(cell.replace("|", "¦") for cell in line) for line in zip(*columns)
    )


def md(value):
    """Escape untrusted inline text, including links and raw HTML."""
    text = escape(" ".join(str(value).split()), quote=False)
    return re.sub(r"([\\`*_{}\[\]|~])", r"\\\1", text)


def candidate_markdown(row):
    lines = [
        f"## #{row['rank']} {md(row['id'])} | {row['score']:g}/100 | Relevant years {years(row)}",
        "",
        md(row["recommendation"]),
        "",
        "- Points: "
        + ", ".join(f"{key} {value:g}" for key, value in row["breakdown"].items()),
        f"- Strengths: {md(join(row['strengths']))}",
        f"- Project evidence: {md(join(row['examples']))}",
        f"- Unverified: {md(join(row['unverified']))}",
        f"- Contradicted or below minimum: {md(join(row['contradicted']))}",
        f"- Preferred gaps: {md(join(row['missing_bonus']))}",
        "",
        "### Skill depth and recency",
        "",
        *[f"- {md(line)}" for line in depth_lines(row)],
        "",
        "### Resume evidence",
        "",
    ]
    source = md(row["source"])
    for skill, line in row["evidence"].items():
        lines.append(
            f"- {md(skill)} — {md(line)} ({source}, sentence {row['references'][skill]})"
        )
    if not row["evidence"]:
        lines.append("No supporting excerpts found.")
    for hit in row["retrieved"]:
        lines.append(
            f"- Retrieved: {source} / {md(hit['section'])} ({md(hit['chunk_id'])})"
        )
    if row["suggestions"]:
        title = "Borderline follow-up" if len(row["gaps"]) == 1 else "Follow-up"
        lines.extend(
            ["", f"### {title}", "", *[f"- {md(tip)}" for tip in row["suggestions"]]]
        )
    lines.extend(
        [
            "",
            "### Interview questions",
            "",
            *[f"{i}. {md(q)}" for i, q in enumerate(row["questions"], 1)],
        ]
    )
    return "\n".join(lines)


def markdown(report):
    r = report["requirements"]
    rows = report["candidates"]
    lines = [
        "# Screening report",
        "",
        f"Screened {report['screened']} resumes. Deep review of {len(rows)}.",
        "",
        f"Required {md(join(r['must']))} | Minimum years {r['years']:g} | Preferred {md(join(r['nice']))}",
        "",
        "Advisory screening only. Verify evidence before proceeding.",
    ]
    if report["manual_checks"]:
        lines.append(
            "Manual review only (unscored): " + md(join(report["manual_checks"]))
        )
    if not any(row["ready_for_review"] for row in rows):
        lines.extend(
            [
                "",
                "No fully supported match among the finalists. Review the evidence before proceeding.",
            ]
        )
    if report["changes"]:
        lines.extend(
            [
                "",
                "## Ranking changes",
                "",
                *[f"- {md(change)}" for change in report["changes"]],
            ]
        )
    lines.extend(
        [
            "",
            "## Rankings",
            "",
            "| Rank | Candidate | Score | Relevant years | Decision | Required gaps |",
            "| ---: | --- | ---: | --- | --- | --- |",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['rank']} | {md(row['id'])} | {row['score']:g} | {years(row)} | {row['decision']} | {md(join(row['gaps']))} |"
        )
    return (
        "\n".join(lines) + "\n\n" + "\n\n".join(candidate_markdown(row) for row in rows)
    )
