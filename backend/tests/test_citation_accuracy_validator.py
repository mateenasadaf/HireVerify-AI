
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from backend.app.rag.citation_accuracy_validator import (
    CitationAccuracyValidator,
)


@pytest.fixture
def context():
    return (
        "[S1]\n"
        "Source: Document ID: POLICY-001 | Page: 2\n"
        "Content:\n"
        "The minimum CGPA requirement is 7.0.\n\n"
        "[S2]\n"
        "Source: Document ID: POLICY-002 | Page: 4\n"
        "Content:\n"
        "Applicants must submit their transcripts."
    )


@pytest.fixture
def sources():
    return [
        {"citation_id": "S1", "chunk_id": "chunk-001"},
        {"citation_id": "S2", "chunk_id": "chunk-002"},
    ]


@pytest.fixture
def mock_llm():
    llm = Mock()
    llm.invoke.return_value = SimpleNamespace(
        content=(
            '{"results": ['
            '{"claim_id": 0, "verdict": "supported", '
            '"reason": "The source explicitly states 7.0."}'
            ']}'
        )
    )
    return llm


@pytest.fixture
def validator(mock_llm):
    return CitationAccuracyValidator(llm=mock_llm)


def test_extracts_source_sections(validator, context):
    sections = validator.extract_source_sections(context)

    assert "S1" in sections
    assert "S2" in sections
    assert "7.0" in sections["S1"]


def test_extracts_claims_and_citations(validator):
    claims = validator.extract_claims(
        "The minimum CGPA is 7.0. [S1]"
    )

    assert len(claims) == 1
    assert claims[0]["citations"] == ["S1"]


def test_detects_uncited_claim(validator):
    claims = validator.extract_claims(
        "The minimum CGPA is 7.0."
    )

    assert claims[0]["has_citation"] is False


def test_returns_supported_claim(
    validator,
    context,
    sources,
):
    result = validator.validate(
        answer="The minimum CGPA is 7.0. [S1]",
        context=context,
        sources=sources,
    )

    assert result["status"] == "completed"
    assert result["is_accurate"] is True
    assert result["supported_claims"] == 1


def test_detects_missing_citation(
    validator,
    context,
    sources,
):
    result = validator.validate(
        answer="The minimum CGPA is 7.0.",
        context=context,
        sources=sources,
    )

    assert result["is_accurate"] is False
    assert result["verdict_counts"]["missing_citation"] == 1
    validator.llm.invoke.assert_not_called()


def test_detects_invalid_citation(
    validator,
    context,
    sources,
):
    result = validator.validate(
        answer="The minimum CGPA is 7.0. [S9]",
        context=context,
        sources=sources,
    )

    assert result["is_accurate"] is False
    assert result["invalid_citations"] == ["S9"]


def test_detects_unsupported_claim(
    validator,
    context,
    sources,
):
    validator.llm.invoke.return_value = SimpleNamespace(
        content=(
            '{"results": ['
            '{"claim_id": 0, "verdict": "unsupported", '
            '"reason": "The source does not state this value."}'
            ']}'
        )
    )

    result = validator.validate(
        answer="The minimum CGPA is 9.5. [S1]",
        context=context,
        sources=sources,
    )

    assert result["is_accurate"] is False
    assert result["verdict_counts"]["unsupported"] == 1


def test_detects_contradicted_claim(
    validator,
    context,
    sources,
):
    validator.llm.invoke.return_value = SimpleNamespace(
        content=(
            '{"results": ['
            '{"claim_id": 0, "verdict": "contradicted", '
            '"reason": "The source states 7.0, not 9.0."}'
            ']}'
        )
    )

    result = validator.validate(
        answer="The minimum CGPA is 9.0. [S1]",
        context=context,
        sources=sources,
    )

    assert result["verdict_counts"]["contradicted"] == 1
    assert result["is_accurate"] is False


def test_handles_uncertain_verdict(
    validator,
    context,
    sources,
):
    validator.llm.invoke.return_value = SimpleNamespace(
        content=(
            '{"results": ['
            '{"claim_id": 0, "verdict": "uncertain", '
            '"reason": "The evidence is ambiguous."}'
            ']}'
        )
    )

    result = validator.validate(
        answer="The policy applies to all applicants. [S1]",
        context=context,
        sources=sources,
    )

    assert result["verdict_counts"]["uncertain"] == 1


def test_rejects_invalid_json_response(
    validator,
    context,
    sources,
):
    validator.llm.invoke.return_value = SimpleNamespace(
        content="not valid json"
    )

    with pytest.raises(ValueError, match="invalid JSON"):
        validator.validate(
            answer="The minimum CGPA is 7.0. [S1]",
            context=context,
            sources=sources,
        )


def test_rejects_missing_claim_result(
    validator,
    context,
    sources,
):
    validator.llm.invoke.return_value = SimpleNamespace(
        content='{"results": []}'
    )

    with pytest.raises(ValueError, match="every claim"):
        validator.validate(
            answer="The minimum CGPA is 7.0. [S1]",
            context=context,
            sources=sources,
        )


def test_rejects_invalid_verdict(
    validator,
    context,
    sources,
):
    validator.llm.invoke.return_value = SimpleNamespace(
        content=(
            '{"results": ['
            '{"claim_id": 0, "verdict": "maybe", '
            '"reason": "Unknown."}'
            ']}'
        )
    )

    with pytest.raises(ValueError, match="verdict"):
        validator.validate(
            answer="The minimum CGPA is 7.0. [S1]",
            context=context,
            sources=sources,
        )


def test_rejects_duplicate_claim_ids(
    validator,
    context,
    sources,
):
    validator.llm.invoke.return_value = SimpleNamespace(
        content=(
            '{"results": ['
            '{"claim_id": 0, "verdict": "supported", "reason": "A"},'
            '{"claim_id": 0, "verdict": "supported", "reason": "B"}'
            ']}'
        )
    )

    with pytest.raises(ValueError, match="Duplicate"):
        validator.validate(
            answer="The minimum CGPA is 7.0. [S1]",
            context=context,
            sources=sources,
        )


def test_rejects_invalid_llm():
    with pytest.raises(TypeError):
        CitationAccuracyValidator(llm=None)


def test_rejects_empty_answer(validator, context, sources):
    with pytest.raises(ValueError):
        validator.validate("", context, sources)


def test_rejects_invalid_context(validator, sources):
    with pytest.raises(TypeError):
        validator.validate(
            answer="A claim. [S1]",
            context=None,
            sources=sources,
        )


def test_rejects_invalid_sources(validator, context):
    with pytest.raises(TypeError):
        validator.validate(
            answer="A claim. [S1]",
            context=context,
            sources={},
        )


def test_handles_multiple_claims(
    validator,
    context,
    sources,
):
    validator.llm.invoke.return_value = SimpleNamespace(
        content=(
            '{"results": ['
            '{"claim_id": 0, "verdict": "supported", '
            '"reason": "CGPA is stated."},'
            '{"claim_id": 1, "verdict": "supported", '
            '"reason": "Transcript submission is stated."}'
            ']}'
        )
    )

    result = validator.validate(
        answer=(
            "The minimum CGPA is 7.0. [S1] "
            "Applicants must submit transcripts. [S2]"
        ),
        context=context,
        sources=sources,
    )

    assert result["total_claims"] == 2
    assert result["supported_claims"] == 2


def test_rejects_missing_source_evidence(
    validator,
    sources,
):
    result = validator.validate(
        answer="The minimum CGPA is 7.0. [S1]",
        context="",
        sources=sources,
    )

    assert result["is_accurate"] is False
    assert result["invalid_citations"] == ["S1"]
    validator.llm.invoke.assert_not_called()
