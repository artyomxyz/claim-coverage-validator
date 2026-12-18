from enum import Enum
from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints

NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class PolicyIn(BaseModel):
    content: NonEmptyText


class PolicyOut(BaseModel):
    policy_id: str


class ClaimIn(BaseModel):
    content: NonEmptyText


class ClaimOut(BaseModel):
    claim_id: str


class ValidateCoverageIn(BaseModel):
    policy_id: str
    claim_id: str


class CoverageDecision(str, Enum):
    COVERED = "COVERED"
    NOT_COVERED = "NOT_COVERED"
    PARTIAL = "PARTIAL"
    UNCERTAIN = "UNCERTAIN"


class Citation(BaseModel):
    quote: str
    start: int = Field(..., ge=0)
    end: int = Field(..., ge=0)


class ValidateCoverageOut(BaseModel):
    decision: CoverageDecision
    applicable_coverage: list[Citation]
    applicable_exclusions: list[Citation]
    deductible: list[Citation]
    evidence: list[Citation]
    confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: dict[CoverageDecision, float]
    notes: list[str]
