"""Fictional resumes for the demo. The fixed seed gives the same set every run."""

import random

SEED = 7

# The three candidates used in the README scenarios.
NAMED = {
    "John": "5 years of React experience. Built React dashboards with TypeScript.",
    "Jane": "3 years of React experience. Delivered React apps on AWS.",
    "Sam": "2 years of React experience. Built React sites with Docker.",
}

TRACKS = {
    "Backend developer": ["Python", "SQL", "Django", "PostgreSQL", "Redis", "FastAPI"],
    "Platform engineer": ["Docker", "Kubernetes", "Terraform", "Linux", "AWS", "Kafka"],
    "Java developer": ["Java", "Spring Boot", "Kafka", "microservices", "SQL", "AWS"],
    "Data analyst": ["SQL", "Python", "Pandas", "Spark", "data analysis"],
    "Web developer": ["JavaScript", "HTML", "CSS", "Vue", "Node.js", "GraphQL"],
    "Cloud engineer": ["Azure", "GCP", "Terraform", "Docker", "Linux"],
    "Systems developer": ["Golang", "Rust", "C++", "Linux", "PostgreSQL"],
}
# Kept to short careers so John and Jane stay the strongest React profiles.
REACT = ["React", "JavaScript", "CSS", "HTML"]
COMPANIES = ["Northwind", "Bluefern", "Kestrel Labs", "Harbor Data", "Oakline", "Quillon"]
DOMAINS = ["billing", "booking", "inventory", "reporting", "payroll", "delivery"]
ACTIONS = ["Built", "Led", "Designed", "Delivered", "Developed", "Implemented"]
DUTIES = [
    "Reviewed pull requests and mentored new joiners.",
    "Joined the on-call rota and wrote runbooks.",
    "Worked with product owners on planning.",
    "Improved test coverage for older modules.",
]


def resume(rng, title, stack, years):
    skills = rng.sample(stack, k=min(len(stack), rng.randint(3, 4)))
    end = rng.randint(2021, 2025)
    lines = [f"{title} at {rng.choice(COMPANIES)} and similar teams."]
    # A mix of resumes: some state years, others only give dates.
    stated = rng.random() < 0.5
    if stated:
        lines.append(f"{years} years of {skills[0]} experience.")
    lines.append("Toolbox: " + ", ".join(skills) + ".")
    lines.append("")
    lines.append(
        f"{title}, {rng.choice(COMPANIES)} (Jan {end - years + 1} - Dec {end})"
    )
    for skill in skills[: rng.randint(1, 3)]:
        lines.append(
            f"{rng.choice(ACTIONS)} a {rng.choice(DOMAINS)} service using {skill}."
        )
    lines.append(rng.choice(DUTIES))
    lines.append("")
    lines.append(f"BSc Computer Science, Riverside University, {end - years - 1}.")
    return "\n".join(lines)


def demo():
    rng = random.Random(SEED)
    docs = dict(NAMED)
    for i in range(97):
        if i % 15 == 0:
            text = resume(rng, "Frontend engineer", REACT[:1], rng.randint(1, 2))
        else:
            title = rng.choice(list(TRACKS))
            text = resume(rng, title, TRACKS[title], rng.randint(1, 8))
        docs[f"Profile{i:02}"] = text
    return docs
