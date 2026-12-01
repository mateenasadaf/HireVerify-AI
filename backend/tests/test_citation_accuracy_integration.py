
from unittest.mock import Mock

from backend.app.rag.grounded_response_generator import (
    GroundedResponseGenerator,
)


def test_generator_uses_separate_citation_validator():
    response_llm = Mock()
    validator_llm = Mock()

    response_llm.invoke.return_value = Mock(
        content="The minimum CGPA requirement is 7.0. [S1]",
        usage_metadata={
            "input_tokens": 20,
            "output_tokens": 10,
        },
    )

    generator = GroundedResponseGenerator(
        llm=response_llm,
        citation_validator_llm=validator_llm,
    )

    assert generator.llm is response_llm

    assert (
        generator.citation_accuracy_validator.llm
        is validator_llm
    )

    assert generator.llm is not (
        generator.citation_accuracy_validator.llm
    )


def test_generator_skips_validation_without_validator():
    response_llm = Mock()

    response_llm.invoke.return_value = Mock(
        content="The minimum CGPA requirement is 7.0. [S1]"
    )

    generator = GroundedResponseGenerator(
        llm=response_llm
    )

    assert generator.citation_accuracy_validator is None

    validation = generator.validate_citation_accuracy(
        answer="The minimum CGPA requirement is 7.0. [S1]",
        context="[S1]\nMinimum CGPA: 7.0",
        sources=[],
    )

    assert validation["status"] == "skipped"
