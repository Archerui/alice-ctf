from alice_ctf.validation import parse_candidate_validation


def test_parse_candidate_validation_accepts_fenced_json() -> None:
    result = parse_candidate_validation(
        '```json\n{"verdict":"trusted","confidence":91,"rationale":"可信","risk":""}\n```'
    )

    assert result.verdict == "trusted"
    assert result.confidence == 91
