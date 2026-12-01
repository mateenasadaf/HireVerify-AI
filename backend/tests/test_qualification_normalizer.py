
from backend.app.qualification.qualification_normalizer import (
    normalize_academic_score,
    normalize_certification_name,
    normalize_degree,
    normalize_experience_duration,
    normalize_skill,
    normalize_specialization,
    normalize_candidate_qualifications,
)

from backend.app.qualification.qualification_schemas import (
    NormalizationStatus,
    SourceOrigin,
)


def source():

    return SourceOrigin(
        document_type="resume",
        field_path="data.skills[0]",
    )


# =========================================================
# DEGREE NORMALIZATION
# =========================================================

def test_normalize_be_degree_and_aiml_specialization():

    result = normalize_degree(
        "B.E. Artificial Intelligence and Machine Learning"
    )

    assert result["normalized_degree"] == "Bachelor of Engineering"

    assert result["degree_level"] == "bachelor"

    assert result["normalized_specialization"] == (
        "Artificial Intelligence and Machine Learning"
    )


def test_normalize_btech():

    result = normalize_degree(
        "B.Tech in Computer Science"
    )

    assert result["normalized_degree"] == "Bachelor of Technology"

    assert result["normalized_specialization"] == "Computer Science"


def test_unknown_degree_is_preserved():

    result = normalize_degree(
        "Diploma in Robotics"
    )

    assert result["degree_status"] == NormalizationStatus.UNRECOGNIZED

    assert result["original_degree"] == "Diploma in Robotics"


def test_missing_degree():

    result = normalize_degree(None)

    assert result["degree_status"] == NormalizationStatus.MISSING


# =========================================================
# SPECIALIZATION NORMALIZATION
# =========================================================

def test_normalize_specialization_alias():

    value, status = normalize_specialization("AIML")

    assert value == "Artificial Intelligence and Machine Learning"

    assert status == NormalizationStatus.NORMALIZED


def test_unknown_specialization_is_preserved():

    value, status = normalize_specialization(
        "Computational Linguistics"
    )

    assert value == "Computational Linguistics"

    assert status == NormalizationStatus.UNRECOGNIZED


# =========================================================
# TECHNICAL SKILL NORMALIZATION
# =========================================================

def test_normalize_skill_aliases():

    assert normalize_skill(
        "ML", source()
    ).normalized_name == "Machine Learning"

    assert normalize_skill(
        "NLP", source()
    ).normalized_name == "Natural Language Processing"

    assert normalize_skill(
        "sklearn", source()
    ).normalized_name == "scikit-learn"

    assert normalize_skill(
        "PowerBI", source()
    ).normalized_name == "Power BI"


def test_unknown_skill_is_preserved():

    result = normalize_skill(
        "Specialized Tool X",
        source(),
    )

    assert result.normalized_name == "Specialized Tool X"

    assert result.status == NormalizationStatus.UNRECOGNIZED


# =========================================================
# ACADEMIC SCORE NORMALIZATION
# =========================================================

def test_normalize_numeric_cgpa_on_ten_scale():

    result = normalize_academic_score(
        6.96,
        "cgpa",
        10.0,
        source(),
    )

    assert result.value == 6.96

    assert result.scale_maximum == 10.0

    assert result.normalized_ratio == 0.696

    assert result.status == NormalizationStatus.NORMALIZED


def test_normalize_percentage_string():

    result = normalize_academic_score(
        "85.5%",
        "percentage",
        None,
        source(),
    )

    assert result.value == 85.5

    assert result.scale_maximum == 100.0

    assert result.normalized_ratio == 0.855


def test_normalize_fraction_string():

    result = normalize_academic_score(
        "3.8/4.0",
        "gpa",
        None,
        source(),
    )

    assert result.value == 3.8

    assert result.scale_maximum == 4.0

    assert result.normalized_ratio == 0.95


def test_cgpa_default_scale_is_transparent():

    result = normalize_academic_score(
        8.2,
        "cgpa",
        None,
        source(),
    )

    assert result.scale_maximum == 10.0

    assert any(
        "inferred" in warning
        for warning in result.warnings
    )


def test_gpa_without_scale_is_partial():

    result = normalize_academic_score(
        3.4,
        "gpa",
        None,
        source(),
    )

    assert result.status == NormalizationStatus.PARTIALLY_NORMALIZED

    assert result.normalized_ratio is None


# =========================================================
# EXPERIENCE NORMALIZATION
# =========================================================

def test_normalize_months_to_years():

    result = normalize_experience_duration(
        "18 months",
        source(),
    )

    assert result.minimum_years == 1.5

    assert result.maximum_years == 1.5


def test_normalize_combined_years_and_months():

    result = normalize_experience_duration(
        "1 year 6 months",
        source(),
    )

    assert result.minimum_years == 1.5


def test_normalize_experience_range():

    result = normalize_experience_duration(
        "2-3 years",
        source(),
    )

    assert result.minimum_years == 2

    assert result.maximum_years == 3


def test_normalize_at_least_experience():

    result = normalize_experience_duration(
        "2+ years",
        source(),
    )

    assert result.minimum_years == 2

    assert result.maximum_years is None

    assert result.is_at_least is True


def test_unrecognized_experience_is_preserved():

    result = normalize_experience_duration(
        "several years",
        source(),
    )

    assert result.status == NormalizationStatus.UNRECOGNIZED

    assert result.original_duration == "several years"


# =========================================================
# PROFESSIONAL CERTIFICATION NORMALIZATION
# =========================================================

def test_normalize_certification_alias():

    result = normalize_certification_name(
        "AZ-900",
        source(),
    )

    assert result.normalized_name == (
        "Microsoft Certified: Azure Fundamentals"
    )


def test_unknown_certification_is_preserved():

    result = normalize_certification_name(
        "Industry Credential ABC",
        source(),
    )

    assert result.normalized_name == "Industry Credential ABC"

    assert result.status == NormalizationStatus.UNRECOGNIZED


# =========================================================
# COMPLETE CANDIDATE PROFILE INTEGRATION
# =========================================================

def test_integrate_three_structured_documents_without_losing_sources():

    resume = {
        "metadata": {
            "candidate_id": "CAND0001",
            "document_type": "resume",
            "source_file": "resume.json",
        },
        "data": {
            "candidate_name": "Rohan Sharma",
            "skills": [
                "Machine Learning",
                "NLP",
                "SQL",
            ],
            "education": [
                {
                    "degree": "B.E. Artificial Intelligence and Machine Learning",
                    "institution": "Westlake University",
                    "graduation_year": 2023,
                    "cgpa": 6.96,
                }
            ],
            "projects": [],
            "experience": [],
            "certifications": [],
        },
    }

    transcript = {
        "metadata": {
            "candidate_id": "CAND0001",
            "document_type": "transcript",
            "source_file": "transcript.json",
        },
        "data": {
            "candidate_name": "Rohan Sharma",
            "institution": "Westlake University",
            "degree": "B.E. Artificial Intelligence and Machine Learning",
            "graduation_year": 2023,
            "cgpa": 6.96,
            "cgpa_scale": 10.0,
            "semester_results": [
                {
                    "semester": 1,
                    "sgpa": 9.01,
                }
            ],
        },
    }

    certificate = {
        "metadata": {
            "candidate_id": "CAND0001",
            "document_type": "certificate",
            "source_file": "certificate.json",
        },
        "data": {
            "candidate_name": "Rohan Sharma",
            "institution": "Westlake University",
            "degree": "B.E. Artificial Intelligence and Machine Learning",
            "graduation_year": 2023,
            "certificate_id": "CERT0001",
        },
    }

    profile = normalize_candidate_qualifications(
        resume,
        transcript,
        certificate,
    )

    assert profile.candidate_id == "CAND0001"

    assert profile.candidate_name == "Rohan Sharma"

    assert len(profile.education) == 1

    assert len(profile.education[0].sources) == 3

    assert len(profile.academic_scores) == 3

    assert len(profile.skills) == 3

    assert profile.certifications == []

    assert any(
        "academic degree certificate" in warning
        for warning in profile.warnings
    )


def test_documents_with_mismatched_candidate_ids_warn():

    resume = {
        "metadata": {
            "candidate_id": "CAND0001",
        },
        "data": {},
    }

    transcript = {
        "metadata": {
            "candidate_id": "CAND0002",
        },
        "data": {},
    }

    profile = normalize_candidate_qualifications(
        resume,
        transcript,
    )

    assert any(
        "different candidate_id" in warning
        for warning in profile.warnings
    )


def test_profile_keeps_unknown_skill_and_degree():

    resume = {
        "metadata": {
            "candidate_id": "CAND0009",
            "document_type": "resume",
        },
        "data": {
            "skills": [
                "Quantum Framework Q",
            ],
            "education": [
                {
                    "degree": "Diploma in Robotics",
                    "institution": "Example Institute",
                    "graduation_year": 2022,
                }
            ],
            "experience": [],
            "projects": [],
        },
    }

    profile = normalize_candidate_qualifications(
        resume_document=resume
    )

    assert (
        profile.skills[0].status
        == NormalizationStatus.UNRECOGNIZED
    )

    assert (
        profile.education[0].degree_status
        == NormalizationStatus.UNRECOGNIZED
    )
