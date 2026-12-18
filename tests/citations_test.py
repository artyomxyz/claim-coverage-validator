from claim_validator.citations import ground_quotes

POLICY = (
    "Article 5.2 - Damage occurring during racing, time trials, or\n"
    "              competitive driving events on closed circuits"
)


def test_ground_quotes_handles_multiline_wraps_punctuation_and_misses() -> None:
    grounded, dropped = ground_quotes(
        [
            (
                "Article 5.2 - Damage occurring during racing, time trials, or "
                "competitive driving events on closed circuits."
            ),
            "Fabricated clause not in policy",
            "   ",
        ],
        POLICY,
    )
    assert len(grounded) == 1
    assert dropped == 2
    assert POLICY[grounded[0].start : grounded[0].end] == grounded[0].quote
