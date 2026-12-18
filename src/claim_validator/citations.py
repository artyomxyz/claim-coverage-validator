import re

from claim_validator.schemas import Citation


def ground_quotes(quotes: list[str], document: str) -> tuple[list[Citation], int]:
    """Return verified citations found in document alongside the count of dropped quotes."""
    grounded: list[Citation] = []
    dropped = 0
    for quote in quotes:
        citation = _find_citation(quote, document)
        if citation is not None:
            grounded.append(citation)
        else:
            dropped += 1
    return grounded, dropped


def _find_citation(quote: str, document: str) -> Citation | None:
    """Locate quote in document (ignoring whitespace/line-wrap differences) and return its exact span."""
    # Strip outer quotes and trailing punctuation LLMs often append to clause quotes.
    cleaned = quote.strip().strip("\"'.,;:")
    if not cleaned:
        return None
    pattern = r"\s+".join(re.escape(word) for word in cleaned.split())
    match = re.search(pattern, document, flags=re.IGNORECASE)
    if match is None:
        return None
    start, end = match.span()
    return Citation(quote=document[start:end], start=start, end=end)
