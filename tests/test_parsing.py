"""Reading job descriptions and resumes."""

import pytest

from core.screening import evaluate, extract_requirements

REACT3 = {"must": ["react"], "nice": [], "years": 3}


@pytest.mark.parametrize(
    "jd",
    [
        "React required. AWS would be a plus.",
        "We need React, good to have AWS",
        "Good to have AWS. Must have React.",
        "React developer. Experience with AWS is a plus",
    ],
)
def test_preferred_wording(jd):
    req = extract_requirements(jd)
    assert req["must"] == ["react"]
    assert req["nice"] == ["aws"]


@pytest.mark.parametrize("jd", ["3 to 5 years of React", "React, 3-5 years", "3 – 5 yrs React"])
def test_year_ranges_use_the_lower_bound(jd):
    assert extract_requirements(jd)["years"] == 3


def test_from_to_is_not_a_range():
    assert extract_requirements("raise React from 3 to 5 years")["years"] == 5


def test_go_the_verb_is_not_a_skill():
    req = extract_requirements("We want someone to go build our React app")
    assert req["must"] == ["react"]


@pytest.mark.parametrize(
    "jd", ["Golang developer", "Skills: Go", "3 years of Go", "Python, Go and SQL"]
)
def test_go_the_language(jd):
    assert "go" in extract_requirements(jd)["must"]


@pytest.mark.parametrize(
    "jd, skill",
    [
        ("Apache Kafka", "kafka"),
        ("Kafka pipelines", "kafka"),
        ("micro-services", "microservices"),
        ("microservice architecture", "microservices"),
        ("Spring Boot", "spring_boot"),
        ("SpringBoot", "spring_boot"),
    ],
)
def test_new_skills(jd, skill):
    assert extract_requirements(jd)["must"] == [skill]


ROLES = """Developer, Acme (Jan 2018 - Dec 2021)
Built React portals.

Senior developer, Globex (Jan 2020 - Dec 2024)
Led React migration.

Analyst, Initech (Jan 2010 - Dec 2015)
Wrote SQL reports.

Skills: React, SQL
"""


def test_dates_are_counted_without_overlap_and_only_for_the_tied_skill():
    assert evaluate("A", ROLES, REACT3)["years"] == 7
    assert evaluate("A", ROLES, {"must": ["sql"], "nice": [], "years": 3})["years"] == 6


def test_date_only_line_and_numeric_months():
    text = "React developer\n03/2019 - 02/2022\nDelivered apps."
    assert evaluate("A", text, REACT3)["years"] == 3


def test_skill_list_does_not_borrow_dates_or_education():
    text = (
        "Accountant, Acme (2015 - 2024)\nClosed the books.\n\n"
        "Education\nBSc, React University (2011 - 2015)\n\nSkills: React"
    )
    row = evaluate("A", text, REACT3)
    assert row["years"] is None
    assert "3+ years" in row["gaps"]


def test_general_experience_is_flagged_not_verified():
    text = "5 years of experience as a software engineer.\nSkills: React"
    row = evaluate("A", text, REACT3)
    assert row["years"] is None
    assert "3+ years" in row["unverified"]
    assert any("manual" in warning.lower() for warning in row["warnings"])
