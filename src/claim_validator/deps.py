import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, HTTPException, status

from claim_validator.llm import (
    DecisionClient,
    LLMClient,
    OpenAIDecisionClient,
    OpenAILLMClient,
    SystemOneDecisionClient,
)
from claim_validator.storage import DocumentStore, SQLiteDocumentStore
from claim_validator.validator import ClaimValidator


@lru_cache
def get_document_store() -> DocumentStore:
    db_path = Path(os.getenv("DB_PATH", "").strip() or "data/validator.db")
    return SQLiteDocumentStore(db_path)


@lru_cache
def get_llm_client() -> LLMClient:
    model = os.getenv("LLM_MODEL", "").strip() or "gpt-6-luna"
    base_url = os.getenv("LLM_BASE_URL", "").strip() or None
    return OpenAILLMClient(
        api_key=_require_api_key(),
        model=model,
        base_url=base_url,
        timeout=_parse_timeout(),
    )


@lru_cache
def get_decision_client() -> DecisionClient:
    provider = os.getenv("DECISION_PROVIDER", "").strip().lower() or "openai"
    model = os.getenv("DECISION_MODEL", "").strip() or "gpt-6-luna"
    base_url = os.getenv("LLM_BASE_URL", "").strip() or None
    timeout = _parse_timeout()
    if provider == "systemone":
        if not base_url:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="LLM_BASE_URL is required when DECISION_PROVIDER=systemone.",
            )
        return SystemOneDecisionClient(base_url=base_url, model=model, timeout=timeout)
    if provider != "openai":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Unsupported DECISION_PROVIDER '{provider}'.",
        )
    return OpenAIDecisionClient(
        api_key=_require_api_key(),
        model=model,
        base_url=base_url,
        timeout=timeout,
    )


def get_validator(
    llm: Annotated[LLMClient, Depends(get_llm_client)],
    decider: Annotated[DecisionClient, Depends(get_decision_client)],
) -> ClaimValidator:
    return ClaimValidator(llm=llm, decider=decider)


DocumentStoreDep = Annotated[DocumentStore, Depends(get_document_store)]
ValidatorDep = Annotated[ClaimValidator, Depends(get_validator)]


def _require_api_key() -> str:
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="OPENAI_API_KEY is not configured.",
        )
    return api_key


def _parse_timeout() -> float:
    raw = os.getenv("LLM_TIMEOUT", "").strip() or "30.0"
    try:
        value = float(raw)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Invalid LLM_TIMEOUT value: '{raw}'.",
        ) from exc
    if value <= 0:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LLM_TIMEOUT must be greater than 0.",
        )
    return value
