import pytest

from claim_validator.llm import ChoiceAnswer, ChoiceOption, LLMError
from claim_validator.schemas import CoverageDecision
from claim_validator.validator import ClaimValidator, ExtractedEvidence

POLICY = (
    "Article 3.2 - Damage to own vehicle.\n"
    "Article 5.3 - Driving under the influence.\n"
    "Deductible: EUR 250.00"
)


class StubLLM:
    def __init__(self, extracted: ExtractedEvidence) -> None:
        self._extracted = extracted

    def generate_structured(self, **_kw) -> ExtractedEvidence:
        return self._extracted


class StubDecider:
    def __init__(
        self,
        choice: str,
        confidence: float,
        probabilities: dict[str, float] | None = None,
    ) -> None:
        self._choice = choice
        self._confidence = confidence
        self._probabilities = probabilities or {choice: confidence}
        self.last_input: str | None = None

    def choose(
        self, *, input_text: str, instructions: str, choices: list[ChoiceOption]
    ) -> ChoiceAnswer:
        self.last_input = input_text
        return ChoiceAnswer(self._choice, self._confidence, self._probabilities)


def _extracted(**overrides) -> ExtractedEvidence:
    base = {
        "applicable_coverage": ["Article 3.2 - Damage to own vehicle"],
        "applicable_exclusions": [],
        "deductible": ["Deductible: EUR 250.00"],
        "evidence": ["Article 3.2 - Damage to own vehicle"],
        "notes": ["Eligibility checked."],
    }
    base.update(overrides)
    return ExtractedEvidence(**base)


@pytest.mark.parametrize(
    ("choice", "expected_decision", "keep_deductible"),
    [
        ("COVERED", CoverageDecision.COVERED, True),
        ("PARTIAL", CoverageDecision.PARTIAL, True),
        ("NOT_COVERED", CoverageDecision.NOT_COVERED, False),
        ("UNCERTAIN", CoverageDecision.UNCERTAIN, False),
    ],
)
def test_decisions_probabilities_and_deductible_rules(
    choice: str, expected_decision: CoverageDecision, keep_deductible: bool
) -> None:
    decider = StubDecider(choice, 0.90)
    res = ClaimValidator(
        StubLLM(_extracted()), decider, confidence_threshold=0.75
    ).validate(POLICY, "claim")
    assert res.decision == expected_decision
    assert res.probabilities == {expected_decision: 0.90}
    assert bool(res.deductible) is keep_deductible
    assert decider.last_input is not None
    assert "Article 3.2 - Damage to own vehicle" in decider.last_input


def test_ungrounded_evidence_zeros_confidence_and_escalates() -> None:
    res = ClaimValidator(
        StubLLM(_extracted(evidence=["Fabricated quote"])),
        StubDecider("COVERED", 0.95),
        0.75,
    ).validate(POLICY, "claim")
    assert res.decision == CoverageDecision.UNCERTAIN
    assert res.confidence == 0.0
    assert res.evidence == []
    assert any("Dropped" in note for note in res.notes)


def test_low_confidence_escalates_decisive_outcomes_only() -> None:
    escalated = ClaimValidator(
        StubLLM(_extracted()), StubDecider("COVERED", 0.60), 0.75
    ).validate(POLICY, "claim")
    assert escalated.decision == CoverageDecision.UNCERTAIN
    assert escalated.confidence == 0.60
    assert any("below threshold" in note for note in escalated.notes)

    native = ClaimValidator(
        StubLLM(_extracted()), StubDecider("UNCERTAIN", 0.60), 0.75
    ).validate(POLICY, "claim")
    assert native.decision == CoverageDecision.UNCERTAIN
    assert not any("below threshold" in note for note in native.notes)


@pytest.mark.parametrize(
    ("choice", "confidence"),
    [("UNKNOWN_LABEL", 0.90), ("COVERED", float("nan")), ("COVERED", 1.5)],
)
def test_invalid_decision_output_raises_llm_error(
    choice: str, confidence: float
) -> None:
    validator = ClaimValidator(
        StubLLM(_extracted()), StubDecider(choice, confidence), 0.75
    )
    with pytest.raises(LLMError):
        validator.validate(POLICY, "claim")
