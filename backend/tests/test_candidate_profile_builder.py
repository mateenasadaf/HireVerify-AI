
from backend.app.qualification.candidate_profile_builder import (
    build_candidate_profile,
    validate_candidate_profile,
)


def make_resume(candidate_id="CAND0001"):
    return {
        "metadata": {
            "candidate_id": candidate_id,
            "source_file": "CAND0001_resume.pdf",
        },
        "data": {
            "candidate_name": "Rohan Sharma",
            "education": [
                {
                    "degree": "B.E. Computer Science",
                    "institution": "Example University",
                    "graduation_year": 2025,
                    "cgpa": 8.5,
                }
            ],
            "skills": ["Python", "SQL"],
            "projects": [
                {
                    "name": "Test Project",
                    "technologies": ["Python", "Machine Learning"],
                }
            ],
            "experience": [
                {
                    "role": "Intern",
                    "company": "Example Company",
                    "duration": "6 months",
                }
            ],
            "certifications": ["AWS Certified Cloud Practitioner"],
        },
    }


def test_build_profile_consolidates_resume_records():
    profile = build_candidate_profile(
        resume_document=make_resume(),
        expected_candidate_id="CAND0001",
    )

    assert profile.candidate_id == "CAND0001"
    assert profile.candidate_name == "Rohan Sharma"
    assert len(profile.education) == 1
    assert len(profile.skills) == 4

    # Python appears in both the skills list and project technologies.
    python_skills = [
        skill for skill in profile.skills
        if skill.normalized_name == "Python"
    ]

    assert len(python_skills) == 2

    # Both occurrences must retain their source references.
    assert python_skills[0].source.field_path != python_skills[1].source.field_path
    assert len(profile.academic_scores) == 1
    assert len(profile.experience) == 1
    assert len(profile.certifications) == 1


def test_missing_documents_are_reported_as_warnings():
    profile = build_candidate_profile(
        resume_document=make_resume(),
        expected_candidate_id="CAND0001",
    )

    assert any("Missing source document: transcript" in warning
               for warning in profile.warnings)
    assert any("Missing source document: certificate" in warning
               for warning in profile.warnings)


def test_candidate_id_mismatch_is_reported():
    profile = build_candidate_profile(
        resume_document=make_resume("CAND0002"),
        expected_candidate_id="CAND0001",
    )

    assert any("Candidate ID mismatch" in warning
               for warning in profile.warnings)


def test_profile_validation_detects_candidate_id_mismatch():
    profile = build_candidate_profile(
        resume_document=make_resume(),
        expected_candidate_id="CAND0001",
    )

    errors = validate_candidate_profile(
        profile,
        expected_candidate_id="CAND0002",
    )

    assert any("candidate_id mismatch" in error for error in errors)


def test_valid_profile_passes_structural_validation():
    profile = build_candidate_profile(
        resume_document=make_resume(),
        expected_candidate_id="CAND0001",
    )

    errors = validate_candidate_profile(
        profile,
        expected_candidate_id="CAND0001",
    )

    assert errors == []
