
import pytest

from backend.app.qualification.matching.semantic_skill_matcher import (
    classify_skill_similarity,
    calculate_skill_similarity,
    find_semantic_skill_match,
    HIGH_SIMILARITY_THRESHOLD,
    LOW_SIMILARITY_THRESHOLD,
)


def test_high_similarity_classification():
    assert classify_skill_similarity(0.80) == "high"


def test_moderate_similarity_classification():
    assert classify_skill_similarity(0.65) == "moderate"


def test_low_similarity_classification():
    assert classify_skill_similarity(0.40) == "low"


def test_high_threshold_boundary():
    assert (
        classify_skill_similarity(HIGH_SIMILARITY_THRESHOLD)
        == "high"
    )


def test_low_threshold_boundary():
    assert (
        classify_skill_similarity(LOW_SIMILARITY_THRESHOLD)
        == "moderate"
    )


@pytest.mark.parametrize(
    "value",
    [-0.1, 1.1],
)
def test_similarity_out_of_range_raises_error(value):
    with pytest.raises(ValueError):
        classify_skill_similarity(value)


def test_non_numeric_similarity_raises_error():
    with pytest.raises(TypeError):
        classify_skill_similarity("high")


@pytest.mark.parametrize(
    "job_skill,candidate_skill",
    [
        ("", "Machine Learning"),
        ("Python", ""),
        ("   ", "Python"),
        ("Python", None),
    ],
)
def test_invalid_skill_text_raises_error(
    job_skill,
    candidate_skill,
):
    with pytest.raises(ValueError):
        calculate_skill_similarity(
            job_skill,
            candidate_skill,
        )


def test_semantic_similarity_returns_valid_score():
    score = calculate_skill_similarity(
        "Deep Learning",
        "Neural Networks",
    )

    assert 0.0 <= score <= 1.0


def test_semantic_match_returns_expected_structure():
    result = find_semantic_skill_match(
        "Deep Learning",
        "Neural Networks",
    )

    assert result["job_skill"] == "Deep Learning"
    assert result["candidate_skill"] == "Neural Networks"

    assert 0.0 <= result["similarity"] <= 1.0

    assert result["classification"] in {
        "high",
        "moderate",
        "low",
    }

    assert result["requires_review"] == (
        result["classification"] in {"high", "moderate"}
    )


def test_semantic_similarity_is_cached():
    from backend.app.qualification.matching.semantic_skill_matcher import (
        _load_embedding_model,
    )

    _load_embedding_model.cache_clear()

    first = _load_embedding_model()
    second = _load_embedding_model()

    assert first is second
    assert _load_embedding_model.cache_info().hits >= 1
