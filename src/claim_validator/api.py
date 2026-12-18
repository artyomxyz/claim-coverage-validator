from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, status

from claim_validator.deps import DocumentStoreDep, ValidatorDep
from claim_validator.llm import LLMError
from claim_validator.schemas import (
    ClaimIn,
    ClaimOut,
    PolicyIn,
    PolicyOut,
    ValidateCoverageIn,
    ValidateCoverageOut,
)

load_dotenv()

app = FastAPI(title="Claim Coverage Validator")


@app.post("/policies", response_model=PolicyOut, status_code=status.HTTP_201_CREATED)
def ingest_policy(payload: PolicyIn, store: DocumentStoreDep) -> PolicyOut:
    return PolicyOut(policy_id=store.save_policy(payload.content))


@app.post("/claims", response_model=ClaimOut, status_code=status.HTTP_201_CREATED)
def ingest_claim(payload: ClaimIn, store: DocumentStoreDep) -> ClaimOut:
    return ClaimOut(claim_id=store.save_claim(payload.content))


@app.post("/validate", response_model=ValidateCoverageOut)
def validate_coverage(
    payload: ValidateCoverageIn,
    store: DocumentStoreDep,
    validator: ValidatorDep,
) -> ValidateCoverageOut:
    policy_text = store.get_policy(payload.policy_id)
    if policy_text is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Policy '{payload.policy_id}' not found.",
        )

    claim_text = store.get_claim(payload.claim_id)
    if claim_text is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Claim '{payload.claim_id}' not found.",
        )

    try:
        return validator.validate(policy_text=policy_text, claim_text=claim_text)
    except LLMError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)
        ) from exc
