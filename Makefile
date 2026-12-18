dev:
	uv run uvicorn claim_validator.api:app --reload

dev\:openai:
	uv run --env-file .env uvicorn claim_validator.api:app --reload

dev\:local:
	uv run --env-file .env.local uvicorn claim_validator.api:app --reload

test:
	uv run pytest -v

demo:
	uv run --extra demo streamlit run demo.py --browser.gatherUsageStats false

ruff:
	uv run ruff check --fix .
	uv run ruff format .
