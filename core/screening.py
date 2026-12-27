"""Job criteria, resume evidence and ranking rules."""

import re
from typing import TypedDict

PROJECT = re.compile(
    r"\b(built|led|implemented|designed|delivered|deployed|developed)\b", re.IGNORECASE
)
SHORTLIST_SIZE = 10
SCREEN_SIZE = 30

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
    "kafka",
    "microservices",
    "spring_boot",
]
YEARS = r"\b(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b"


class Requirements(TypedDict):
    must: list[str]
    nice: list[str]
    years: float


GO_BEFORE = [
    r"skills?:\s*",
    r"[,/:(]\s*",
    r"^\W*",
    r"\b(?:with|in|of|using|requires?|required|add|need|want|know|knows|and|or|have|"
    r"preferred|mandatory|drop|remove|replace|swap|for|built|wrote) ",
]
PATTERNS = {
    "kafka": r"(?:apache )?kafka",
    "microservices": r"micro[- ]?services?",
    "spring": r"spring(?:[- ]?boot)?",
    "spring_boot": r"spring[- ]?boot",
}


def go_match(text):
    """Golang, or "go" used as a name rather than a verb."""
    for match in re.finditer(r"(?<![\w-])go(?:lang)?(?![\w-])", text, re.IGNORECASE):
        if match[0].lower() == "golang":
            return match
        before, after = text[: match.start()], text[match.end() :]
        if re.match(r"\s+(?:build|ahead|live|beyond|through|to[- ]market)\b", after, re.I):
            continue
        if any(re.search(p + r"$", before, re.I) for p in GO_BEFORE) or re.match(
            r"\s*(?:[,/]|developer|engineer|experience|programming|services?\b)",
            after,
            re.I,
        ):
            return match
    return None


def term_pattern(skill):
    return PATTERNS.get(skill, re.escape(skill.replace("_", " ")))


def mentions(text, skill):
    if skill == "go":
        return go_match(text)
    return re.search(
        r"(?<!\w)(?:" + term_pattern(skill) + r")(?!\w)", text, re.IGNORECASE
    )


def canonical(term):
    """Map a model's label such as "Apache Kafka" to a supported skill name."""
    # A model may answer "react developer" or "knowledge of react".
    term = re.sub(
        r"^(?:knowledge of|experience (?:with|in|of))\s+|"
        r"\s+(?:developer|engineer|experience|development|programming|skills?)$",
        "",
        term.strip(),
        flags=re.IGNORECASE,
    )
    name = normalize(term).strip().replace(" ", "_")
    if name in SKILLS:
        return name
    if name == "golang":
        return "go"
    for skill, pattern in PATTERNS.items():
        if re.fullmatch(pattern, term.strip(), re.IGNORECASE):
            return skill
    return name


def skills_in(text):
    """Skills named in a request or job description."""
    found = {skill for skill in SKILLS if mentions(text, skill)}
    # "Spring Boot" asks for spring_boot, not for both.
    if "spring_boot" in found and not mentions(
        re.sub(PATTERNS["spring_boot"], "", text, flags=re.I), "spring"
    ):
        found.discard("spring")
    return found


WORDS = (
    "one two three four five six seven eight nine ten "
    "eleven twelve thirteen fourteen fifteen"
).split()
WORD = "|".join(WORDS)


def year_digits(text):
    """Read "three years" and "three to five years" as figures."""
    return re.sub(
        rf"\b({WORD})\b(?=(?:\s*(?:-|to)\s*(?:{WORD}|\d+))?\s*\+?\s*(?:years?|yrs?)\b)",
        lambda m: str(WORDS.index(m[1].lower()) + 1),
        text,
        flags=re.IGNORECASE,
    )


def lower_bound(text):
    """Read "3-5 years" and "3 to 5 years" as 3 years."""
    text = year_digits(text)
    return re.sub(
        r"(?<![\d.])(?<!from )(\d+(?:\.\d+)?)\s*(?:-|–|—|\bto\b)\s*\d+(?:\.\d+)?"
        r"(\s*\+?\s*(?:years?|yrs?)\b)",
        r"\1\2",
        text,
        flags=re.IGNORECASE,
    )


def normalize(text):
    return re.sub(
        r"\b(react|node|next)(?:\.?js)\b",
        lambda m: m[1] if m[1] == "react" else m[1] + ".js",
        text.lower(),
    )


PREFERRED = (
    r"nice[- ]to[- ]have|good[- ]to[- ]have|preferred|optional|desirable|bonus|ideally"
)
REQUIRED = r"must[- ]have|required|mandatory"
TERMS = "|".join(
    [r"golang", r"spring[- ]?boot"]
    + [term_pattern(s) for s in sorted(SKILLS, key=len, reverse=True)]
)
# "helps", "would be great"
SOFT = (
    r"helps|would help|(?:(?:is|are|would be|will be)\s+)?"
    r"(?:great|useful|helpful|beneficial|welcome)"
)
# "AWS would be a plus", "Docker and Kafka preferred"
TRAILING = re.compile(
    rf"(?<![\w.])((?:{TERMS})(?:\s*(?:and|or|&|/)\s*(?:{TERMS}))*)(?:\s+experience)?"
    rf"\s+(?:(?:is|are|would be|will be)\s+)?(?:(?:a|an)\s+(?:\w+\s+)?(?:plus|bonus|advantage)|"
    rf"advantageous|{PREFERRED}|{SOFT})(?=\s*(?:[.,;!?)]|$|but\b|although\b|though\b))",
    re.IGNORECASE | re.MULTILINE,
)


SKILL_LIST = (
    rf"(?:{TERMS})(?:\s*(?:,|and|or|&|/)\s*(?:{TERMS}))*"
)
NOT_NEEDED = r"(?:required|needed|necessary|mandatory|essential)"
# "AWS is not required", "No AWS required", "Not required: AWS"
NEGATED = re.compile(
    rf"(?<![\w.])(?:"
    rf"(?P<before>(?:{TERMS})(?:\s*(?:and|or|&|/)\s*(?:{TERMS}))*)(?:\s+experience)?"
    rf"\s+(?:(?:is|are)\s+not|isn't|aren't|not)\s+(?:strictly\s+)?{NOT_NEEDED}"
    rf"|not\s+{NOT_NEEDED}\s*:\s*{SKILL_LIST}"
    rf"|(?:no|don't need|do not need|no need for)\s+{SKILL_LIST}"
    rf"(?:\s+experience)?(?:\s+(?:is\s+)?{NOT_NEEDED})?"
    # "We don't require AWS"
    rf"|(?:don't|do not|doesn't|does not)\s+(?:strictly\s+)?(?:require|expect|mandate)\s+"
    rf"{SKILL_LIST}(?:\s+experience)?"
    rf")(?![\w])"
    # "... but is a plus" keeps the skill as preferred
    rf"(?P<plus>,?\s*but\s+(?:(?:is|it is|it would be|would be|it)\s+)?"
    rf"(?:a\s+plus|an\s+advantage|{PREFERRED}|{SOFT}))?",
    re.IGNORECASE,
)


def extract_requirements(jd: str) -> Requirements:
    jd = lower_bound(normalize(jd).replace("\u2019", "'"))
    nice = set()
    for match in NEGATED.finditer(jd):
        if match["plus"]:
            negated = match[0][: -len(match["plus"])]
            nice |= skills_in(negated) | skills_in("skills: " + (match["before"] or ""))
    jd = NEGATED.sub(" ", jd)
    for match in TRAILING.finditer(jd):
        nice |= skills_in("skills: " + match[1])
    rest = TRAILING.sub(" ", jd)
    must, optional = set(), False
    for part in re.split(rf"({PREFERRED}|{REQUIRED}|(?<=[.!?])\s)", rest):
        if re.fullmatch(PREFERRED, part):
            optional = True
        elif re.fullmatch(REQUIRED + r"|\s", part):
            optional = False
        else:
            (nice if optional else must).update(skills_in(part))
    return {
        "must": sorted(must),
        "nice": sorted(nice - must),
        "years": max(map(float, re.findall(YEARS, jd)), default=0),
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


def coverage(text, req):
    """Return (mandatory matches, meets the years, preferred matches)."""
    from core.experience import affirmed, dated_experience

    lines = [normalize(line) for line in affirmed(text)]
    joined = "\n".join(lines)
    matches = sum(bool(mentions(joined, skill)) for skill in req["must"])
    preferred = sum(bool(mentions(joined, skill)) for skill in req["nice"])
    stated = [
        value for line in lines for value in durations_in(line, req["must"]).values()
    ]
    years = max(stated) if stated else dated_experience(text, req["must"])[0]
    tenure = bool(req["years"]) and (years or 0) >= req["years"]
    return matches, tenure, preferred


def initial_screen(documents, retrieved, req, size=SCREEN_SIZE):
    """Round one: keyword coverage over the best retrieved resumes.

    retrieved maps candidate IDs, best first, to their matching chunks.
    """
    ranked = [cid for cid, hits in retrieved.items() if hits]
    pool = ranked[:size]
    if len(pool) < SHORTLIST_SIZE:
        pool += [c for c in dict.fromkeys([*retrieved, *documents]) if c not in pool]
    scores = {cid: coverage(text, req) for cid, text in documents.items()}
    # Keyword retrieval must not drop someone who meets every requirement.
    if req["must"] or req["years"]:
        pool += [
            cid
            for cid in dict.fromkeys([*retrieved, *documents])
            if cid not in pool
            and scores[cid][0] == len(req["must"])
            and (not req["years"] or scores[cid][1])
        ]
    return sorted(pool, key=lambda cid: tuple(-int(x) for x in scores[cid]))[
        :SHORTLIST_SIZE
    ]


def durations_in(sentence, required):
    """Link an explicit duration to a required skill without summing overlapping roles."""
    sentence = lower_bound(sentence)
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
        term = "(?:" + term_pattern(skill) + ")"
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
            hit = mentions(normalized, skill)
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


def general_experience(text, sentences, required):
    """Years of work that the resume does not tie to any required skill."""
    from core.experience import dated_experience

    if not required:
        return None
    stated = [
        value
        for line in sentences
        if not (NEGATIVE.search(line) or INSTRUCTION.search(line))
        and not any(mentions(normalize(line), skill) for skill in required)
        for value in durations_in(normalize(line), []).values()
    ]
    return max([*stated, dated_experience(text, [])[0] or 0]) or None


def extract_evidence(cid, text, req, analyzer=None):
    """Collect skill evidence independently of the current tenure threshold."""
    from core.experience import dated_experience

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
    refs_dated = {}
    if not any(value is not None for value in facts.values()):
        years, line = dated_experience(text, req["must"])
        if line:
            number = next((n for n, s in enumerate(sentences, 1) if s in line), 1)
            refs_dated = {f"experience {number}": number}
    general = general_experience(text, sentences, req["must"])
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
        **refs_dated,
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
        "general_years": general,
        "skills_required": req["must"],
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
            general = evidence.get("general_years")
            if general and general >= minimum:
                warnings.append(
                    f"Manual review: {general:g} years of general experience, "
                    f"none tied to {join(evidence['skills_required'])}."
                )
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
        if any(w.startswith("Manual review") for w in row["warnings"]):
            label = "No hire for now (manual review needed)"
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
