"""Work out what a chat message is asking for, without a model."""

import re

POLITE = re.compile(
    r"^(?:(?:please|now|also|and|then|okay|ok)[, ]+)*"
    r"(?:(?:can|could|would|will) you (?:please )?(?:also )?)?"
)
SEARCH = re.compile(r"^(?:find|search(?: for)?|look for|new|jd:|get me)\b")
EDIT = re.compile(
    r"^(?:make|require|add|drop|remove|replace|swap|use|increase|raise|lower|reduce|"
    r"set|change|ignore|include|exclude|forget|clear|keep|"
    r"(?:i|we)(?: also)? (?:want|need|require|don't need|do not need|no longer need))\b"
)
QUESTION = re.compile(
    r"^(?:which|who|whom|whose|does|do|did|is|are|was|has|have|can|could|would|will|"
    r"should|what|how|why|any(?:one|body)?|tell|where|when)\b"
)
# "I wonder if Jane has Docker", "find out whether anyone knows AWS"
INDIRECT = re.compile(
    r"\b(?:wonder(?:ing)?|curious|(?:not |un)sure|find out|(?:need|want|like) to know|"
    r"(?:tell me|let me know|do you know|check|see) (?:if|whether|who|which))\b"
)
NUMBERS = "one two three four five six seven eight nine ten".split()

# Only reading, searching and listing can be asked for in plain words.
LIST = re.compile(r"(?:list|show)(?: me)?(?: all)?(?: the| loaded)? (?:resumes|cvs|files)")
READ = [
    re.compile(
        r"(?:show|open|read|display|view)(?: me)? (?P<name>.+?)(?:'s)? (?:resume|cv)"
    ),
    re.compile(
        r"(?:show|open|read|display|view)(?: me)? (?:the )?(?:resume|cv) (?:of|for) (?P<name>.+)"
    ),
]
FIND = [
    re.compile(
        r"(?:search|check|look (?:in|through)) (?P<name>.+?)(?:'s)? (?:resume|cv) for (?P<word>.+)"
    ),
    re.compile(r"search for (?P<word>.+?) in (?P<name>.+?)(?:'s)? (?:resume|cv)"),
]


def command_text(q):
    """Lower case without "please" or "can you"."""
    return POLITE.sub("", q.lower().replace("\u2019", "'").strip())


def is_search(q):
    text = command_text(q)
    return bool(SEARCH.match(text)) and not INDIRECT.search(text)


def is_edit(q):
    text = command_text(q)
    return bool(EDIT.match(text)) and not INDIRECT.search(text)


def is_question(q):
    """A question is answered and never changes the requirements."""
    q = q.lower().strip()
    if is_edit(q) or is_search(q):
        return False
    return q.endswith("?") or bool(QUESTION.match(q) or INDIRECT.search(q))


def file_intent(q):
    """Return (tool name, candidate name, keyword) for a plain file request."""
    original = q.replace("\u2019", "'").strip().rstrip("?.! ")
    text = command_text(original)
    keep = original[len(original) - len(text) :]
    if LIST.fullmatch(text):
        return "list_files", None, None
    for pattern in FIND:
        match = pattern.fullmatch(keep.lower())
        if match:
            start, end = match.span("word")
            return "search_in_file", match["name"], keep[start:end]
    for pattern in READ:
        match = pattern.fullmatch(text)
        if match:
            return "read_file", match["name"], None
    return None


def digits(q):
    """Turn "top three" into "top 3"."""
    return re.sub(
        r"\b(top|first) (%s)\b" % "|".join(NUMBERS),
        lambda m: f"{m[1]} {NUMBERS.index(m[2]) + 1}",
        q,
    )
