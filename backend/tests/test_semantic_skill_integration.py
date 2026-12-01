
import pytest

from backend.app.qualification.qualification_schemas import (
    CandidateQualificationProfile,
    NormalizedSkill,
    NormalizationStatus,
    SourceOrigin,
)

from backend.app.qualification.matching import technical_skill_matcher

from backend.app.qualification.matching.technical_skill_matcher import (
    match_mandatory_skills,
    match_preferred_skills,
)

from backend.app.qualification.matching.matching_schemas import (
    MatchStatus,
)


def make_skill(name, field_path="data.skills[0]"):
    return NormalizedSkill(
        original_name=name,
        normalized_name=name,
        status=NormalizationStatus.NORMALIZED,
        source=SourceOrigin(
            document_type="resume",
            field_path=field_path,
            source_file="CAND0001_resume.json",
        ),
    )


@pytest.fixture
def candidate_profile():
    return CandidateQualificationProfile(
        candidate_id="CAND0001",
        candidate_name="Rohan Sharma",
        skills=[
            make_skill("Neural Networks"),
            make_skill("Python", "data.skills[1]"),
            make_skill("TensorFlow", "data.skills[2]"),
        ],
        source_document_types=["resume"],
    )


def make_extraction(skill, skill_type="mandatory"):
    key = (
        "mandatory_skills"
        if skill_type == "mandatory"
        else "preferred_skills"
    )

    return {
        "job_id": "JOB001",
        "status": "extracted",
        "mandatory_skills": (
            [{"skill_name": skill, "priority": "mandatory"}]
            if key == "mandatory_skills"
            else []
        ),
        "preferred_skills": (
            [{"skill_name": skill, "priority": "preferred"}]
            if key == "preferred_skills"
            else []
        ),
    }


def fake_semantic_result(
    job_skill,
    candidate_skill,
    similarity,
    classification,
):
    return {
        "job_skill": job_skill,
        "candidate_skill": candidate_skill,
        "similarity": similarity,
        "classification": classification,
        "requires_review": classification in {"high", "moderate"},
    }


def test_high_semantic_similarity_requires_review(
    candidate_profile,
    monkeypatch,
):
    def fake_match(**kwargs):
        return fake_semantic_result(
            kwargs["job_skill"],
            kwargs["candidate_skill"],
            0.82,
            "high",
        )

    monkeypatch.setattr(
        technical_skill_matcher,
        "find_semantic_skill_match",
        fake_match,
    )

    results = match_mandatory_skills(
        candidate_profile,
        make_extraction("Deep Learning"),
    )

    assert len(results) == 1

    result = results[0]

    assert result.status == MatchStatus.NEEDS_REVIEW
    assert result.matching_method == "semantic"
    assert result.semantic_similarity == 0.82

    assert result.matched_candidate_values == ["Neural Networks"]
    assert len(result.candidate_sources) == 1


def test_moderate_semantic_similarity_requires_review(
    candidate_profile,
    monkeypatch,
):
    def fake_match(**kwargs):
        return fake_semantic_result(
            kwargs["job_skill"],
            kwargs["candidate_skill"],
            0.65,
            "moderate",
        )

    monkeypatch.setattr(
        technical_skill_matcher,
        "find_semantic_skill_match",
        fake_match,
    )

    results = match_mandatory_skills(
        candidate_profile,
        make_extraction("Deep Learning"),
    )

    assert results[0].status == MatchStatus.NEEDS_REVIEW
    assert results[0].matching_method == "semantic"
    assert results[0].semantic_similarity == 0.65


def test_low_semantic_similarity_is_not_evidenced(
    candidate_profile,
    monkeypatch,
):
    def fake_match(**kwargs):
        return fake_semantic_result(
            kwargs["job_skill"],
            kwargs["candidate_skill"],
            0.30,
            "low",
        )

    monkeypatch.setattr(
        technical_skill_matcher,
        "find_semantic_skill_match",
        fake_match,
    )

    results = match_mandatory_skills(
        candidate_profile,
        make_extraction("Cloud Computing"),
    )

    assert results[0].status == MatchStatus.NOT_EVIDENCED
    assert results[0].matching_method == "semantic"
    assert results[0].semantic_similarity == 0.30
    assert results[0].candidate_sources == []


def test_semantic_model_failure_requires_review(
    candidate_profile,
    monkeypatch,
):
    def failed_match(**kwargs):
        raise RuntimeError("Model unavailable")

    monkeypatch.setattr(
        technical_skill_matcher,
        "find_semantic_skill_match",
        failed_match,
    )

    results = match_mandatory_skills(
        candidate_profile,
        make_extraction("Deep Learning"),
    )

    assert results[0].status == MatchStatus.NEEDS_REVIEW
    assert results[0].matching_method == "uncertain"
    assert results[0].semantic_similarity is None
    assert any(
        "RuntimeError" in warning
        for warning in results[0].warnings
    )


def test_exact_match_does_not_call_semantic_model(
    candidate_profile,
    monkeypatch,
):
    def unexpected_call(**kwargs):
        raise AssertionError(
            "Semantic model should not run for exact matches."
        )

    monkeypatch.setattr(
        technical_skill_matcher,
        "find_semantic_skill_match",
        unexpected_call,
    )

    results = match_mandatory_skills(
        candidate_profile,
        make_extraction("Python"),
    )

    assert results[0].status == MatchStatus.MATCHED
    assert results[0].matching_method == "exact"
    assert results[0].semantic_similarity is None


def test_alias_match_does_not_call_semantic_model(
    monkeypatch,
):
    profile = CandidateQualificationProfile(
        candidate_id="CAND0001",
        skills=[make_skill("Machine Learning")],
    )

    def unexpected_call(**kwargs):
        raise AssertionError(
            "Semantic model should not run for alias matches."
        )

    monkeypatch.setattr(
        technical_skill_matcher,
        "find_semantic_skill_match",
        unexpected_call,
    )

    results = match_mandatory_skills(
        profile,
        make_extraction("ML"),
    )

    assert results[0].status == MatchStatus.MATCHED
    assert results[0].matching_method == "alias"

def test_preferred_semantic_skill_stays_preferred(
    candidate_profile,
    monkeypatch,
):
    def fake_match(**kwargs):
        return fake_semantic_result(
            kwargs["job_skill"],
            kwargs["candidate_skill"],
            0.80,
            "high",
        )

    monkeypatch.setattr(
        technical_skill_matcher,
        "find_semantic_skill_match",
        fake_match,
    )

    results = match_preferred_skills(
        candidate_profile,
        make_extraction(
            "Deep Learning",
            skill_type="preferred",
        ),
    )

    assert results[0].status == MatchStatus.NEEDS_REVIEW
    assert results[0].priority == "preferred"
    assert results[0].matching_method == "semantic"


def test_best_semantic_candidate_is_selected(
    candidate_profile,
    monkeypatch,
):
    scores = {
        "Neural Networks": (0.72, "moderate"),
        "Python": (0.20, "low"),
        "TensorFlow": (0.84, "high"),
    }

    def fake_match(**kwargs):
        similarity, classification = scores[
            kwargs["candidate_skill"]
        ]

        return fake_semantic_result(
            kwargs["job_skill"],
            kwargs["candidate_skill"],
            similarity,
            classification,
        )

    monkeypatch.setattr(
        technical_skill_matcher,
        "find_semantic_skill_match",
        fake_match,
    )

    results = match_mandatory_skills(
        candidate_profile,
        make_extraction("Deep Learning"),
    )

    assert results[0].semantic_similarity == 0.84
    assert results[0].matched_candidate_values == ["TensorFlow"]
    assert results[0].status == MatchStatus.NEEDS_REVIEW
