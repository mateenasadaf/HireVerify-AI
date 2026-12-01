
import pytest

from backend.app.qualification.qualification_schemas import (
    CandidateQualificationProfile,
    NormalizedEducation,
    NormalizedAcademicScore,
    NormalizedSkill,
    NormalizedCertification,
    NormalizedExperience,
    NormalizationStatus,
    SourceOrigin,
)

from backend.app.qualification.matching.matching_schemas import (
    MatchStatus,
)

from backend.app.qualification.matching.education_matcher import (
    match_education_requirements,
)

from backend.app.qualification.matching.degree_matcher import (
    match_degree_requirements,
)

from backend.app.qualification.matching.academic_matcher import (
    match_academic_requirements,
)

from backend.app.qualification.matching.technical_skill_matcher import (
    match_mandatory_skills,
    match_preferred_skills,
)

from backend.app.qualification.matching.certification_matcher import (
    match_certification_requirements,
)

from backend.app.qualification.matching.experience_matcher import (
    match_experience_requirements,
)


def make_job_evidence(text, page=1):
    return {
        "page_number": page,
        "source_text": text,
        "source_type": "job_description_pdf",
    }


def assert_job_evidence(result, expected_text, expected_path):
    assert len(result.requirement_sources) == 1

    source = result.requirement_sources[0]

    assert source.document_type == "job_description_pdf"
    assert source.field_path == expected_path
    assert source.page_number == 1
    assert source.source_text == expected_text
    assert source.source_file is None

    assert result.evidence_warnings == []


def make_education_profile():
    return CandidateQualificationProfile(
        candidate_id="CAND0001",
        candidate_name="Rohan Sharma",
        education=[
            NormalizedEducation(
                original_degree=(
                    "B.E. Artificial Intelligence and Machine Learning"
                ),
                normalized_degree="Bachelor of Engineering",
                degree_level="bachelor",
                degree_status=NormalizationStatus.NORMALIZED,
                original_specialization=(
                    "Artificial Intelligence and Machine Learning"
                ),
                normalized_specialization=(
                    "Artificial Intelligence and Machine Learning"
                ),
                specialization_status=NormalizationStatus.NORMALIZED,
                institution="Westlake University",
                graduation_year=2023,
                sources=[
                    SourceOrigin(
                        document_type="resume",
                        field_path="data.education[0].degree",
                        source_file="CAND0001_resume.json",
                    )
                ],
            )
        ],
    )


def test_education_match_preserves_both_sides_of_evidence():
    profile = make_education_profile()

    text = "Bachelor's degree required."

    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "requirements": [
            {
                "education_level": "bachelor",
                "original_text": text,
                "priority": "mandatory",
                "evidence": make_job_evidence(text),
            }
        ],
    }

    results = match_education_requirements(profile, extraction)

    assert results[0].status == MatchStatus.MATCHED

    assert_job_evidence(
        results[0],
        text,
        "requirements[0].evidence",
    )

    assert len(results[0].candidate_sources) == 1
    assert (
        results[0].candidate_sources[0].source_file
        == "CAND0001_resume.json"
    )


def test_degree_match_preserves_evidence_from_all_eligible_alternatives():
    profile = make_education_profile()

    first_text = "B.E. Computer Science"
    second_text = (
        "B.E. Artificial Intelligence and Machine Learning"
    )

    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "requirements": [
            {
                "degree_type": "B.E.",
                "degree_level": "bachelor",
                "specialization": "Computer Science",
                "original_text": first_text,
                "priority": "unspecified",
                "evidence": make_job_evidence(first_text, page=1),
            },
            {
                "degree_type": "B.E.",
                "degree_level": "bachelor",
                "specialization": (
                    "Artificial Intelligence and Machine Learning"
                ),
                "original_text": second_text,
                "priority": "unspecified",
                "evidence": make_job_evidence(second_text, page=2),
            },
        ],
    }

    results = match_degree_requirements(profile, extraction)

    assert results[0].status == MatchStatus.MATCHED
    assert len(results[0].requirement_sources) == 2

    assert results[0].requirement_sources[0].source_text == first_text
    assert results[0].requirement_sources[1].source_text == second_text

    assert results[0].requirement_sources[0].page_number == 1
    assert results[0].requirement_sources[1].page_number == 2

    assert len(results[0].candidate_sources) == 1


def test_academic_match_preserves_requirement_and_candidate_evidence():
    candidate_source = SourceOrigin(
        document_type="transcript",
        field_path="data.academic_scores",
        source_file="CAND0001_transcript.json",
    )

    score = NormalizedAcademicScore(
        original_value="8.2",
        metric="CGPA",
        value=8.2,
        scale_maximum=10.0,
        normalized_ratio=0.82,
        semester=None,
        status=NormalizationStatus.NORMALIZED,
        source=candidate_source,
    )

    profile = CandidateQualificationProfile(
        candidate_id="CAND0001",
        academic_scores=[score],
    )

    text = "Minimum CGPA of 7.0/10."

    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "requirements": [
            {
                "metric": "CGPA",
                "minimum_value": 7.0,
                "scale_maximum": 10.0,
                "priority": "mandatory",
                "original_text": text,
                "evidence": make_job_evidence(text),
            }
        ],
    }

    results = match_academic_requirements(profile, extraction)

    assert results[0].status == MatchStatus.MATCHED

    assert_job_evidence(
        results[0],
        text,
        "requirements[0].evidence",
    )

    assert len(results[0].candidate_sources) == 1
    assert (
        results[0].candidate_sources[0].source_file
        == "CAND0001_transcript.json"
    )


def make_skill_profile():
    return CandidateQualificationProfile(
        candidate_id="CAND0001",
        skills=[
            NormalizedSkill(
                original_name="Python",
                normalized_name="Python",
                status=NormalizationStatus.NORMALIZED,
                source=SourceOrigin(
                    document_type="resume",
                    field_path="data.skills[0]",
                    source_file="CAND0001_resume.json",
                ),
            ),
            NormalizedSkill(
                original_name="Data Analysis",
                normalized_name="Data Analysis",
                status=NormalizationStatus.NORMALIZED,
                source=SourceOrigin(
                    document_type="resume",
                    field_path="data.skills[1]",
                    source_file="CAND0001_resume.json",
                ),
            ),
        ],
    )


def test_mandatory_skill_match_preserves_job_and_candidate_evidence():
    profile = make_skill_profile()

    text = "Python"

    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "mandatory_skills": [
            {
                "skill_name": "Python",
                "original_text": text,
                "priority": "mandatory",
                "evidence": make_job_evidence(text),
            }
        ],
        "preferred_skills": [],
    }

    results = match_mandatory_skills(profile, extraction)

    assert results[0].status == MatchStatus.MATCHED

    assert_job_evidence(
        results[0],
        text,
        "mandatory_skills[0].evidence",
    )

    assert len(results[0].candidate_sources) == 1
    assert (
        results[0].candidate_sources[0].source_file
        == "CAND0001_resume.json"
    )


def test_preferred_skill_match_preserves_job_evidence():
    profile = make_skill_profile()

    text = "Python"

    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "mandatory_skills": [],
        "preferred_skills": [
            {
                "skill_name": "Python",
                "original_text": text,
                "priority": "preferred",
                "evidence": make_job_evidence(text),
            }
        ],
    }

    results = match_preferred_skills(profile, extraction)

    assert results[0].status == MatchStatus.MATCHED

    assert_job_evidence(
        results[0],
        text,
        "preferred_skills[0].evidence",
    )


def test_semantic_skill_fallback_preserves_job_evidence(monkeypatch):
    import backend.app.qualification.matching.technical_skill_matcher as matcher

    profile = make_skill_profile()

    def fake_semantic_match(job_skill, candidate_skill):
        return {
            "similarity": 0.82,
            "classification": "high",
        }

    monkeypatch.setattr(
        matcher,
        "find_semantic_skill_match",
        fake_semantic_match,
    )

    text = "Data Engineering"

    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "mandatory_skills": [
            {
                "skill_name": "Data Engineering",
                "original_text": text,
                "priority": "mandatory",
                "evidence": make_job_evidence(text),
            }
        ],
        "preferred_skills": [],
    }

    results = match_mandatory_skills(profile, extraction)

    assert results[0].status == MatchStatus.NEEDS_REVIEW
    assert results[0].matching_method == "semantic"

    assert_job_evidence(
        results[0],
        text,
        "mandatory_skills[0].evidence",
    )

    assert results[0].semantic_similarity == 0.82
    assert len(results[0].candidate_sources) == 1


def test_certification_match_preserves_both_sides_of_evidence():
    candidate = CandidateQualificationProfile(
        candidate_id="CAND0001",
        certifications=[
            NormalizedCertification(
                original_name=(
                    "Microsoft Certified: Azure Fundamentals"
                ),
                normalized_name=(
                    "Microsoft Certified: Azure Fundamentals"
                ),
                status=NormalizationStatus.NORMALIZED,
                source=SourceOrigin(
                    document_type="resume",
                    field_path="data.certifications[0]",
                    source_file="CAND0001_resume.pdf",
                    page_number=2,
                    source_text=(
                        "Microsoft Certified: Azure Fundamentals"
                    ),
                ),
            )
        ],
    )

    text = "az-900"

    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "requirements": [
            {
                "category": "certification",
                "certification_name": text,
                "original_text": text,
                "priority": "mandatory",
                "evidence": make_job_evidence(text),
            }
        ],
    }

    results = match_certification_requirements(candidate, extraction)

    assert results[0].status == MatchStatus.MATCHED

    assert_job_evidence(
        results[0],
        text,
        "requirements[0].evidence",
    )

    assert len(results[0].candidate_sources) == 1
    assert (
        results[0].candidate_sources[0].source_file
        == "CAND0001_resume.pdf"
    )


def test_experience_match_preserves_both_sides_of_evidence():
    candidate = CandidateQualificationProfile(
        candidate_id="CAND0001",
        experience=[
            NormalizedExperience(
                role="Software Engineer",
                company="Example Company",
                original_duration="4 years",
                minimum_years=4.0,
                maximum_years=4.0,
                is_at_least=False,
                status=NormalizationStatus.NORMALIZED,
                source=SourceOrigin(
                    document_type="resume",
                    field_path="data.experience[0].duration",
                    source_file="CAND0001_resume.pdf",
                    page_number=2,
                    source_text="4 years",
                ),
            )
        ],
    )

    text = "Minimum 3 years of experience."

    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "requirements": [
            {
                "category": "experience",
                "minimum_value": 3.0,
                "maximum_value": None,
                "minimum_years": 3.0,
                "maximum_years": None,
                "experience_type": "general",
                "threshold_type": "minimum",
                "priority": "mandatory",
                "original_text": text,
                "evidence": make_job_evidence(text),
            }
        ],
    }

    results = match_experience_requirements(candidate, extraction)

    assert results[0].status == MatchStatus.MATCHED

    assert_job_evidence(
        results[0],
        text,
        "requirements[0].evidence",
    )

    assert len(results[0].candidate_sources) == 1
    assert (
        results[0].candidate_sources[0].source_file
        == "CAND0001_resume.pdf"
    )


def test_missing_job_evidence_is_reported_in_match_result():
    profile = make_education_profile()

    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "requirements": [
            {
                "education_level": "bachelor",
                "original_text": "Bachelor's degree required.",
                "priority": "mandatory",
            }
        ],
    }

    results = match_education_requirements(profile, extraction)

    assert results[0].status == MatchStatus.MATCHED
    assert results[0].requirement_sources == []
    assert results[0].evidence_warnings
    assert any(
        "missing" in warning.lower()
        for warning in results[0].evidence_warnings
    )

    # Candidate-side evidence must remain available.
    assert len(results[0].candidate_sources) == 1
