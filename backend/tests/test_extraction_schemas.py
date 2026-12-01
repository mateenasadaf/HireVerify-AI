
import pytest
from pydantic import ValidationError

from backend.app.extraction.schemas import (
    ResumeExtraction,
    TranscriptExtraction,
    CertificateExtraction,
)


def test_valid_resume_extraction():
    resume = ResumeExtraction(
        candidate_name="Rohan Sharma",
        email="candidate@example.com",
        skills=["Python", "SQL"],
        education=[
            {
                "degree": "B.E. AIML",
                "institution": "Westlake University",
                "graduation_year": 2023,
                "cgpa": 6.96,
            }
        ],
    )

    assert resume.candidate_name == "Rohan Sharma"
    assert resume.education[0].cgpa == 6.96
    assert "Python" in resume.skills


def test_missing_resume_fields_are_allowed():
    resume = ResumeExtraction()

    assert resume.candidate_name is None
    assert resume.email is None
    assert resume.skills == []
    assert resume.education == []


def test_invalid_email_is_rejected():
    with pytest.raises(ValidationError):
        ResumeExtraction(email="not-an-email")


def test_invalid_transcript_cgpa_is_rejected():
    with pytest.raises(ValidationError):
        TranscriptExtraction(
            candidate_name="Rohan Sharma",
            cgpa=11.5,
        )


def test_valid_transcript_extraction():
    transcript = TranscriptExtraction(
        candidate_name="Rohan Sharma",
        institution="Westlake University",
        degree="B.E. AIML",
        graduation_year=2023,
        cgpa=6.96,
        semester_results=[
            {"semester": 1, "sgpa": 9.01},
            {"semester": 2, "sgpa": 8.95},
        ],
    )

    assert transcript.cgpa == 6.96
    assert len(transcript.semester_results) == 2


def test_valid_certificate_extraction():
    certificate = CertificateExtraction(
        candidate_name="Rohan Sharma",
        institution="Westlake University",
        degree="B.E. AIML",
        graduation_year=2023,
        certificate_id="CERT-1001",
    )

    assert certificate.certificate_id == "CERT-1001"
    assert certificate.graduation_year == 2023


def test_unexpected_fields_are_rejected():
    with pytest.raises(ValidationError):
        CertificateExtraction(
            candidate_name="Rohan Sharma",
            unknown_field="unexpected",
        )
