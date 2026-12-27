"""Split parsed resume text at headings, then bound long sections."""

import re

HEADING = re.compile(
    r"^(skills|technical skills|projects|education|certifications|summary|"
    r"(?:professional |work |relevant )?experience)(?:\s*:\s*(.*))?$",
    re.IGNORECASE,
)


def structure_chunks(candidate_id, text, source_file, size=1200):
    if size < 1:
        raise ValueError("Chunk size must be positive")
    sections = []
    section = "Profile"
    lines = []
    for line in text.splitlines():
        match = HEADING.fullmatch(line.strip())
        if match:
            sections.append((section, lines))
            section = match[1]
            lines = [match[2]] if match[2] else []
        elif line.strip():
            lines.append(line.strip())
    sections.append((section, lines))

    chunks = []
    for heading, lines in sections:
        body = "\n".join(lines)
        while body:
            end = len(body)
            if end > size:
                end = max(
                    body.rfind(" ", size // 2, size), body.rfind("\n", size // 2, size)
                )
                if end < 0:
                    end = size
            chunks.append(
                {
                    "candidate_id": candidate_id,
                    "chunk_id": f"{candidate_id}#{len(chunks):04}",
                    "source_file": source_file,
                    "section": heading,
                    "text": body[:end],
                }
            )
            body = body[end:].lstrip()
    return chunks
