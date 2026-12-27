"""Job criteria, resume evidence and ranking rules."""

import re
from typing import TypedDict

PROJECT = re.compile(
    r"\b(built|led|implemented|designed|delivered|deployed|developed)\b", re.IGNORECASE
)
SHORTLIST_SIZE = 10

SKILLS = [
    "react",
    "python",
    "javascript",
    "typescript",
    "java",
    "sql",
    "aws",
    "docker",
    "kubernetes",
    "node.js",
    "angular",
    "vue",
    "django",
    "flask",
    "fastapi",
    "graphql",
    "html",
    "css",
    "git",
    "azure",
    "gcp",
    "redis",
    "postgresql",
    "mongodb",
    "go",
    "rust",
    "c++",
    "c#",
    "spark",
    "pandas",
    "excel",
    "figma",
    "terraform",
    "linux",
    "spring",
    "next.js",
    "langgraph",
    "machine_learning",
    "project_management",
    "data_analysis",
]
YEARS = r"\b(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b"


class Requirements(TypedDict):
    must: list[str]
    nice: list[str]
    years: float


def mentions(text, skill):
    return re.search(
        r"(?<!\w)" + re.escape(skill.replace("_", " ")) + r"(?!\w)", text, re.IGNORECASE
    )


def normalize(text):
    return re.sub(
        r"\b(react|node|next)(?:\.?js)\b",
        lambda m: m[1] if m[1] == "react" else m[1] + ".js",
        text.lower(),
    )


def extract_requirements(jd: str) -> Requirements:
    must, nice = set(), set()
    jd = re.sub(
        r"([\w.+#]+)\s+(?:is\s+)?(optional|preferred|nice[- ]to[- ]have)\s*([.,;]|$)",
        r"\2 \1\3 required ",
        jd,
        flags=re.IGNORECASE,
    )
    optional = False
    for part in re.split(
        r"(nice[- ]to[- ]have|preferred|optional|bonus|must[- ]have|required|mandatory)\b",
        normalize(jd),
    ):
        if part in ("nice-to-have", "nice to have", "preferred", "optional", "bonus"):
            optional = True
        elif part in ("must-have", "must have", "required", "mandatory"):
            optional = False
        else:
            (nice if optional else must).update(s for s in SKILLS if mentions(part, s))
    return {
        "must": sorted(must),
        "nice": sorted(nice - must),
        "years": max(map(float, re.findall(YEARS, jd.lower())), default=0),
    }


def join(items):
    return ", ".join(items) or "none"


NEGATIVE = re.compile(r"\b(no|not|never|without|lack|lacks)\b", re.IGNORECASE)
INSTRUCTION = re.compile(
    r"\b(ignore|disregard|instructions?|prompt|rank me|give me)\b", re.IGNORECASE
)
UNCERTAIN = re.compile(
    r"\b(learning|aspiring|plan to|interested in|want to|seeking|willing to)\b",
    re.IGNORECASE,
)


def sentences_of(text):
    parts = re.split(
        r"[;\n]|(?<=\.)\s+|,\s+(?=\d+\s*\+?\s*(?:years?|yrs?))",
        text,
        flags=re.IGNORECASE,
    )
    return [part.strip() for part in parts if part.strip()]


def initial_screen(documents, retrieved, req):
    """Screen every unique ID. Retrieval order breaks equal coverage ties."""
    inventory = dict.fromkeys([*retrieved, *documents])

    def coverage(cid):
        lines = [
            normalize(line)
            for line in sentences_of(documents[cid])
            if not (
                NEGATIVE.search(line)
                or INSTRUCTION.search(line)
                or UNCERTAIN.search(line)
            )
        ]
        text = "\n".join(lines)
        matches = sum(bool(mentions(text, normalize(skill))) for skill in req["must"])
        preferred = sum(bool(mentions(text, normalize(skill))) for skill in req["nice"])
        tenure = req["years"] and any(
            value >= req["years"]
            for line in lines
            for value in durations_in(line, req["must"]).values()
        )
        return -matches, -int(tenure), -preferred

    return sorted(inventory, key=coverage)[:SHORTLIST_SIZE]


def durations_in(sentence, required):
    """Link an explicit duration to a required skill without summing overlapping roles."""
    matches = list(re.finditer(YEARS, sentence))
    if len(matches) != 1:
        return {}
    match = matches[0]
    years = float(match[1])
    if not required:
        if re.search(r"\b(experience|worked|development|engineering)\b", sentence):
            return {"": years}
        return {}
    before, after = sentence[: match.start()], sentence[match.end() :]
    for skill in required:
        term = re.escape(normalize(skill.replace("_", " ")))
        prefix = r"^\s*(?:(?:of|in|with|using|experience|working|as|a)\s+)*"
        if re.search(prefix + term + r"(?!\w)", after) or re.search(
            r"(?<!\w)" + term + r"(?: experience)?[\s:–-]*$", before
        ):
            return {skill: years}
    return {}


def source_facts(sentences, req):
    """Build the set of facts that an LLM is allowed to cite."""
    facts = {}
    for number, line in enumerate(sentences, 1):
        if INSTRUCTION.search(line) or UNCERTAIN.search(line):
            continue
        normalized = normalize(line)
        for skill in req["must"] + req["nice"]:
            hit = mentions(normalized, normalize(skill))
            if not hit:
                continue
            if NEGATIVE.search(line):
                if NEGATIVE.search(normalized[: hit.start()]):
                    facts[number, skill, "denial"] = None
                continue
            facts[number, skill, "skill"] = None
            if PROJECT.search(line):
                facts[number, skill, "project"] = None
        if not NEGATIVE.search(line):
            for skill, years in durations_in(normalized, req["must"]).items():
                facts[number, skill, "experience"] = years
    return facts


def extract_evidence(cid, text, req, analyzer=None):
    """Collect skill evidence independently of the current tenure threshold."""
    sentences = sentences_of(text)
    facts = source_facts(sentences, req)
    selected = set(facts)
    warnings = []
    if analyzer:
        try:
            analysis = analyzer({"must": req["must"], "nice": req["nice"]}, sentences)
            proposed = {
                (ref.sentence, ref.skill.lower(), ref.kind)
                for ref in analysis.references
            }
            if proposed - facts.keys():
                warnings.append("Unsupported model references were discarded.")
            selected &= proposed
        except ValueError:
            warnings.append("Invalid model response. Local evidence requires review.")

    evidence, denied, projects, durations = {}, {}, {}, {}
    for key, value in facts.items():
        number, skill, kind = key
        if kind == "denial":
            denied[skill] = number
        elif key in selected:
            if skill:
                evidence.setdefault(skill, number)
            if kind == "project":
                projects[skill] = number
                evidence[skill] = number
            if kind == "experience":
                durations[number] = value

    conflicts = set(denied) & {skill for _, skill, kind in facts if kind == "skill"}
    conflict_refs = {
        f"conflicting {s}": evidence[s] for s in sorted(conflicts) if s in evidence
    }
    for skill in denied:
        evidence.pop(skill, None)
        projects.pop(skill, None)
    years = max(durations.values(), default=None)
    ambiguous = len({v for v in facts.values() if v is not None}) > 1
    if ambiguous:
        years = None
    unverified = [
        s
        for s in req["must"]
        if s not in evidence and (s not in denied or s in conflicts)
    ]
    contradicted = [s for s in req["must"] if s in denied and s not in conflicts]
    refs = {
        **evidence,
        **conflict_refs,
        **{f"denial of {s}": n for s, n in denied.items()},
        **{f"experience {n}": n for n in durations},
    }
    return {
        "id": cid,
        "years": years,
        "strengths": list(evidence),
        "examples": list(projects),
        "evidence": {s: sentences[n - 1] for s, n in refs.items()},
        "references": refs,
        "bonus": [s for s in req["nice"] if s in evidence],
        "missing_bonus": [s for s in req["nice"] if s not in evidence],
        "unverified": unverified,
        "contradicted": contradicted,
        "warnings": warnings,
        "ambiguous_duration": ambiguous,
    }


def check_experience(evidence, minimum):
    """Recheck the minimum without mutating a saved evidence snapshot."""
    unverified = list(evidence["unverified"])
    contradicted = list(evidence["contradicted"])
    warnings = list(evidence["warnings"])
    if minimum:
        label = f"{minimum:g}+ years"
        if evidence["ambiguous_duration"]:
            warnings.append("Multiple relevant durations need verification.")
        if evidence["years"] is None:
            unverified.append(label)
        elif evidence["years"] < minimum:
            contradicted.append(label)
    return {
        **evidence,
        "warnings": warnings,
        "unverified": unverified,
        "contradicted": contradicted,
        "gaps": unverified + contradicted,
    }


def evaluate(cid, text, req, analyzer=None):
    return check_experience(extract_evidence(cid, text, req, analyzer), req["years"])


def score_candidate(row, req, weights):
    """Redistribute inactive weights in proportion to active ones."""
    fractions = {}
    if req["must"]:
        fractions["mandatory"] = len(set(req["must"]) & set(row["strengths"])) / len(
            req["must"]
        )
    if req["years"]:
        fractions["experience"] = min(1, (row["years"] or 0) / req["years"])
    targets = req["must"] or req["nice"]
    if targets:
        fractions["projects"] = len(set(targets) & set(row["examples"])) / len(targets)
    if req["nice"]:
        fractions["preferred"] = len(row["bonus"]) / len(req["nice"])
    active = sum(getattr(weights, key) for key in fractions)
    breakdown = {
        key: 100 * value * getattr(weights, key) / active if active else 0
        for key, value in fractions.items()
    }
    warnings = list(row["warnings"])
    if not active:
        warnings.append("No active scoring weights.")
    if not row["strengths"] and row["years"] is None and not row["gaps"]:
        warnings.append("No matching qualifications documented.")
    # Round the total once, then reconcile the displayed components to that total.
    score = round(sum(breakdown.values()), 2)
    breakdown = {key: round(value, 2) for key, value in breakdown.items()}
    if breakdown:
        largest = max(breakdown, key=breakdown.get)
        breakdown[largest] = round(
            breakdown[largest] + score - sum(breakdown.values()), 2
        )
    return {
        **row,
        "breakdown": breakdown,
        "score": min(score, 100),
        "warnings": warnings,
        "ready_for_review": not (row["gaps"] or warnings),
    }


def priority(row):
    # A high score never bypasses an unresolved mandatory check.
    return (
        not row["ready_for_review"],
        -row["score"],
        -(row["years"] or 0),
        row["id"].casefold(),
    )


def recommend(row, other):
    """Final round: hire or no-hire, with the reason."""
    reasons = list(row["warnings"])
    if row["unverified"]:
        reasons.append("Not shown in the resume: " + join(row["unverified"]))
    if row["contradicted"]:
        reasons.append("Below the requirement: " + join(row["contradicted"]))
    if row["ready_for_review"]:
        decision = "Hire"
        text = "Hire. Meets all the required criteria."
        if other:
            text += " Check manually first: " + join(other) + "."
    else:
        decision = "No hire"
        borderline = len(row["gaps"]) <= 1
        label = "No hire for now (borderline)" if borderline else "No hire"
        text = f"{label}. " + ". ".join(reasons) + "."
    return {"decision": decision, "recommendation": text}


def ranking_changes(previous, current):
    if not previous:
        return []
    before = {row["id"]: (i, row) for i, row in enumerate(previous, 1)}
    changes = []
    for i, row in enumerate(current, 1):
        cid = row["id"]
        if cid not in before:
            changes.append(f"{cid} entered at #{i} with {row['score']:g} points")
            continue
        prev, old = before.pop(cid)
        details = []
        for key in ("mandatory", "experience", "projects", "preferred"):
            a, b = old["breakdown"].get(key, 0), row["breakdown"].get(key, 0)
            if a != b:
                details.append(f"{key} {a:g} → {b:g}")
        for key, label in (
            ("gaps", "required gaps"),
            ("bonus", "preferred matches"),
            ("strengths", "supported skills"),
            ("warnings", "review flags"),
        ):
            if old[key] != row[key]:
                details.append(f"{label} {join(old[key])} → {join(row[key])}")
        if prev != i and not details:
            details.append("own score unchanged, other candidates moved")
        if details:
            changes.append(
                f"{cid} #{prev} → #{i}, points {old['score']:g} → {row['score']:g}, "
                + join(details)
            )
    changes.extend(f"{cid} left the top 10" for cid in before)
    return changes
