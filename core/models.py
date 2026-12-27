"""Validated results for recruiter requests and resume evidence."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class IntentResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    intent: Literal[
        "search", "edit", "compare", "explain", "interview", "candidate", "tool", "approve", "clarify"
    ]


class JobRequirements(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    mandatory_skills: list[str]
    preferred_skills: list[str]
    minimum_experience_years: float = Field(ge=0)
    other_requirements: list[str]

    @field_validator("mandatory_skills", "preferred_skills", "other_requirements")
    @classmethod
    def clean_terms(cls, terms):
        cleaned = [term.strip().lower() for term in terms]
        if "" in cleaned:
            raise ValueError("Empty requirements are invalid.")
        return list(dict.fromkeys(cleaned))

    @model_validator(mode="after")
    def check_priority(self):
        if set(self.mandatory_skills) & set(self.preferred_skills):
            raise ValueError("A skill cannot have two priorities.")
        return self


class RequirementUpdate(JobRequirements):
    # In an edit, empty lists mean no changes and null means preserve tenure.
    minimum_experience_years: float | None = Field(ge=0)
    remove_skills: list[str]
    remove_other: list[str]

    def apply_to(self, current: JobRequirements) -> JobRequirements:
        removed = {s.strip().lower() for s in self.remove_skills}
        additions = set(self.mandatory_skills + self.preferred_skills)
        if removed & additions:
            raise ValueError("Conflicting skill changes.")
        touched = removed | additions
        years = self.minimum_experience_years
        excluded = {s.strip().lower() for s in self.remove_other}
        return JobRequirements(
            mandatory_skills=[s for s in current.mandatory_skills if s not in touched]
            + self.mandatory_skills,
            preferred_skills=[s for s in current.preferred_skills if s not in touched]
            + self.preferred_skills,
            minimum_experience_years=current.minimum_experience_years
            if years is None
            else years,
            other_requirements=[
                s for s in current.other_requirements if s not in excluded
            ]
            + self.other_requirements,
        )


class EvidenceReference(BaseModel):
    """Reference a whole source sentence so the model cannot rewrite a quote."""

    model_config = ConfigDict(extra="forbid", strict=True)
    skill: str
    sentence: int = Field(ge=1)
    kind: Literal["skill", "project", "experience", "denial"]


class ResumeAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    references: list[EvidenceReference]


class ScoreWeights(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    mandatory: float = Field(default=40, ge=0)
    experience: float = Field(default=30, ge=0)
    projects: float = Field(default=20, ge=0)
    preferred: float = Field(default=10, ge=0)

    @model_validator(mode="after")
    def check_total(self):
        if abs(sum(self.model_dump().values()) - 100) > 1e-6:
            raise ValueError("Scoring weights must sum to 100")
        return self
