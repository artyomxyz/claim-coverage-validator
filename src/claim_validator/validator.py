import math
import tomllib
from pathlib import Path
from string import Template

from pydantic import BaseModel

from claim_validator.citations import ground_quotes
from claim_validator.llm import ChoiceOption, DecisionClient, LLMClient, LLMError
from claim_validator.schemas import Citation, CoverageDecision, ValidateCoverageOut

_PROMPT_FILE = Path(__file__).parent / "prompts" / "coverage_validation.toml"
_PROMPTS = tomllib.loads(_PROMPT_FILE.read_text(encoding="utf-8"))
EXTRACT_SYSTEM_PROMPT = _PROMPTS["extract_system"].strip()
EXTRACT_USER_TEMPLATE = Template(_PROMPTS["extract_user"].strip())
DECISION_INSTRUCTIONS = _PROMPTS["decision_instructions"].strip()
DECISION_PROMPT_TEMPLATE = Template(_PROMPTS["decision_prompt"].strip())
DECISION_CHOICES = [
    ChoiceOption(decision.value, _PROMPTS["choices"][decision.value].strip())
    for decision in CoverageDecision
]
CONFIDENCE_THRESHOLD = 0.75


class ExtractedEvidence(BaseModel):
    applicable_coverage: list[str]
    applicable_exclusions: list[str]
    deductible: list[str]
    evidence: list[str]
    notes: list[str]


class ClaimValidator:
    def __init__(
        self,
        llm: LLMClient,
        decider: DecisionClient,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
    ) -> None:
        self._llm = llm
        self._decider = decider
        self._confidence_threshold = confidence_threshold

    def validate(self, policy_text: str, claim_text: str) -> ValidateCoverageOut:
        user_prompt = EXTRACT_USER_TEMPLATE.safe_substitute(
            policy=policy_text.strip(),
            claim=claim_text.strip(),
        )

        # Extract verbatim policy quotes & notes, then ground to exact character spans.
        extracted = self._llm.generate_structured(
            system_prompt=EXTRACT_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=ExtractedEvidence,
        )
        evidence, dropped_ev = ground_quotes(extracted.evidence, policy_text)
        applicable_coverage, dropped_cov = ground_quotes(
            extracted.applicable_coverage, policy_text
        )
        applicable_exclusions, dropped_exc = ground_quotes(
            extracted.applicable_exclusions, policy_text
        )
        deductible, dropped_ded = ground_quotes(extracted.deductible, policy_text)

        notes = list(extracted.notes)
        total_dropped = dropped_ev + dropped_cov + dropped_exc + dropped_ded
        if total_dropped > 0:
            notes.append(
                f"Dropped {total_dropped} unverified quote(s) not found verbatim in the policy."
            )

        # Classify coverage decision & calibrated probabilities via Decision API.
        decision_prompt = DECISION_PROMPT_TEMPLATE.safe_substitute(
            policy=policy_text.strip(),
            claim=claim_text.strip(),
            applicable_coverage=_format_citations(applicable_coverage),
            applicable_exclusions=_format_citations(applicable_exclusions),
            deductible=_format_citations(deductible),
            evidence=_format_citations(evidence),
        )
        choice_ans = self._decider.choose(
            input_text=decision_prompt,
            instructions=DECISION_INSTRUCTIONS,
            choices=DECISION_CHOICES,
        )
        decision = _parse_decision(choice_ans.choice)
        confidence = _validate_score(choice_ans.confidence, "confidence")
        probabilities = {
            _parse_decision(label): _validate_score(prob, label)
            for label, prob in choice_ans.probabilities.items()
        }

        if not evidence and decision != CoverageDecision.UNCERTAIN:
            decision = CoverageDecision.UNCERTAIN
            confidence = 0.0
            notes.append(
                "No verbatim policy evidence verified; escalated to UNCERTAIN."
            )
        elif (
            decision != CoverageDecision.UNCERTAIN
            and confidence < self._confidence_threshold
        ):
            decision = CoverageDecision.UNCERTAIN
            notes.append(
                f"Confidence ({confidence:.2f}) below threshold ({self._confidence_threshold:.2f}); "
                "escalated to UNCERTAIN."
            )

        if decision in (CoverageDecision.NOT_COVERED, CoverageDecision.UNCERTAIN):
            deductible = []

        return ValidateCoverageOut(
            decision=decision,
            applicable_coverage=applicable_coverage,
            applicable_exclusions=applicable_exclusions,
            deductible=deductible,
            evidence=evidence,
            confidence=confidence,
            probabilities=probabilities,
            notes=notes,
        )


def _format_citations(citations: list[Citation]) -> str:
    return "\n".join(f"- {c.quote}" for c in citations) if citations else "- None"


def _parse_decision(label: str) -> CoverageDecision:
    try:
        return CoverageDecision(label)
    except ValueError as exc:
        raise LLMError(f"Unexpected decision label from model: '{label}'.") from exc


def _validate_score(value: float, field: str) -> float:
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise LLMError(f"Invalid probability score for '{field}': {value}.")
    return value
