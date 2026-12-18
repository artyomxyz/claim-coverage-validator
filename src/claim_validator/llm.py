import math
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

import httpx
from openai import OpenAI, OpenAIError
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """Raised when an upstream LLM or Decision API call fails or refuses."""


@dataclass(frozen=True)
class ChoiceOption:
    value: str
    description: str


@dataclass(frozen=True)
class ChoiceAnswer:
    choice: str
    confidence: float
    probabilities: dict[str, float]


class LLMClient(Protocol):
    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T: ...


class DecisionClient(Protocol):
    def choose(
        self,
        *,
        input_text: str,
        instructions: str,
        choices: list[ChoiceOption],
    ) -> ChoiceAnswer: ...


class OpenAILLMClient:
    """OpenAI-compatible structured-output client."""

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str | None = None,
        timeout: float = 30.0,
        **request_kwargs: Any,
    ) -> None:
        self._model = model
        self._request_kwargs = request_kwargs
        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T:
        try:
            completion = self._client.chat.completions.parse(
                model=self._model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format=response_model,
                **self._request_kwargs,
            )
        except (OpenAIError, ValidationError, ValueError) as exc:
            raise LLMError(f"LLM request failed: {exc}") from exc

        if not completion.choices:
            raise LLMError("LLM returned no completion choices.")

        message = completion.choices[0].message
        if message.refusal or message.parsed is None:
            raise LLMError(message.refusal or "LLM returned no structured output.")
        return message.parsed


class OpenAIDecisionClient:
    """OpenAI Decisions API client returning calibrated choice, confidence, and probabilities."""

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self._model = model
        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

    def choose(
        self,
        *,
        input_text: str,
        instructions: str,
        choices: list[ChoiceOption],
    ) -> ChoiceAnswer:
        try:
            response = self._client.decisions.create(
                model=self._model,
                input=input_text,
                questions=[
                    {
                        "type": "choice",
                        "name": "coverage_decision",
                        "instructions": instructions,
                        "choices": [
                            {"value": opt.value, "description": opt.description}
                            for opt in choices
                        ],
                    }
                ],
            )
        except (OpenAIError, ValueError) as exc:
            raise LLMError(f"Decision API request failed: {exc}") from exc

        if not response.answers:
            raise LLMError("Decision API returned no answers.")

        answer = response.answers[0]
        if answer.type == "refusal":
            raise LLMError("Decision API refused to classify the input.")
        if answer.type != "choice":
            raise LLMError(f"Unexpected Decision API answer type: {answer.type}")

        confidence = _validate_probability(float(answer.confidence), "confidence")
        probabilities = {
            str(p.value): _validate_probability(float(p.probability), str(p.value))
            for p in answer.probabilities
        }
        return ChoiceAnswer(
            choice=str(answer.choice),
            confidence=confidence,
            probabilities=probabilities,
        )


class SystemOneDecisionClient:
    """llama.app /v1/systemone decision-model client (e.g. local Clef-Flash / d1-Omni)."""

    def __init__(self, base_url: str, model: str, timeout: float = 30.0) -> None:
        self._url = f"{base_url.rstrip('/')}/systemone"
        self._model = model
        self._timeout = timeout

    def choose(
        self,
        *,
        input_text: str,
        instructions: str,
        choices: list[ChoiceOption],
    ) -> ChoiceAnswer:
        payload = {
            "model": self._model,
            "state": input_text,
            "questions": {
                "coverage_decision": {
                    "type": "choice",
                    "instructions": instructions,
                    "criteria": {opt.value: opt.description for opt in choices},
                }
            },
        }
        try:
            resp = httpx.post(self._url, json=payload, timeout=self._timeout)
            resp.raise_for_status()
            answer = resp.json()["answers"]["coverage_decision"]
            if answer.get("type") == "refusal" or answer.get("choice") is None:
                raise LLMError("Decision API refused to classify the input.")
            confidence = _validate_probability(
                float(answer["confidence"]), "confidence"
            )
            raw_probs = answer.get("probabilities") or {}
            probabilities = {
                str(k): _validate_probability(float(v), str(k))
                for k, v in raw_probs.items()
            }
            return ChoiceAnswer(
                choice=str(answer["choice"]),
                confidence=confidence,
                probabilities=probabilities,
            )
        except LLMError:
            raise
        except (
            httpx.HTTPError,
            KeyError,
            TypeError,
            ValueError,
            AttributeError,
        ) as exc:
            raise LLMError(f"SystemOne Decision API request failed: {exc}") from exc


def _validate_probability(value: float, field: str) -> float:
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise LLMError(f"Invalid probability for '{field}': {value}")
    return value
