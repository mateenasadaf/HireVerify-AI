
import pytest

from backend.app.qualification.matching.certification_matcher import (
    normalize_certification_name,
    match_certification_requirements,
    match_mandatory_certifications,
    match_preferred_certifications,
)
from backend.app.qualification.matching.matching_schemas import (
    MatchStatus,
    RequirementPriority,
)
from backend.app.qualification.qualification_schemas import (
    CandidateQualificationProfile,
    NormalizedCertification,
    NormalizationStatus,
    SourceOrigin,
)


def make_source():
    return SourceOrigin(
        document_type="resume",
        field_path="data.certifications[0]",
        source_file="CAND0001_resume.pdf",
        page_number=2,
        source_text="Microsoft Certified: Azure Fundamentals",
    )


def make_candidate(
    name="Microsoft Certified: Azure Fundamentals",
    status=NormalizationStatus.NORMALIZED,
):
    certification = NormalizedCertification(
        original_name=name,
        normalized_name=name,
        status=status,
        source=make_source(),
    )

    return CandidateQualificationProfile(
        candidate_id="CAND0001",
        certifications=[certification],
    )


def make_extraction(
    name="az-900",
    priority="mandatory",
):
    return {
        "job_id": "JOB001",
        "status": "extracted",
        "requirements": [
            {
                "category": "certification",
                "certification_name": name,
                "original_text": name,
                "priority": priority,
                "evidence": {
                    "page_number": 1,
                    "source_text": name,
                    "source_type": "job_description_pdf",
                },
            }
        ],
    }


def test_certification_alias_normalization():
    assert (
        normalize_certification_name("az-900")
        == "Microsoft Certified: Azure Fundamentals"
    )

    assert (
        normalize_certification_name(
            "Microsoft Certified: Azure Fundamentals"
        )
        == "Microsoft Certified: Azure Fundamentals"
    )

    assert (
        normalize_certification_name("PMP")
        == "Project Management Professional (PMP)"
    )


def test_recognized_certification_matches():
    candidate = make_candidate()

    results = match_certification_requirements(
        candidate,
        make_extraction(),
    )

    assert len(results) == 1
    assert results[0].status == MatchStatus.MATCHED
    assert results[0].normalized_requirement == (
        "Microsoft Certified: Azure Fundamentals"
    )


def test_candidate_alias_matches_canonical_requirement():
    candidate = make_candidate(
        name="Microsoft Certified: Azure Fundamentals"
    )

    extraction = make_extraction(
        name="Microsoft Certified: Azure Fundamentals"
    )

    results = match_certification_requirements(
        candidate,
        extraction,
    )

    assert results[0].status == MatchStatus.MATCHED


def test_candidate_source_is_preserved():
    candidate = make_candidate()

    results = match_certification_requirements(
        candidate,
        make_extraction(),
    )

    assert len(results[0].candidate_sources) == 1

    source = results[0].candidate_sources[0]

    assert source.document_type == "resume"
    assert source.page_number == 2
    assert source.source_file == "CAND0001_resume.pdf"


def test_mandatory_and_preferred_certifications_remain_separate():
    candidate = make_candidate()

    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "requirements": [
            {
                "certification_name": "az-900",
                "original_text": "az-900",
                "priority": "mandatory",
            },
            {
                "certification_name": "pmp",
                "original_text": "pmp",
                "priority": "preferred",
            },
        ],
    }

    mandatory = match_mandatory_certifications(
        candidate,
        extraction,
    )

    preferred = match_preferred_certifications(
        candidate,
        extraction,
    )

    assert len(mandatory) == 1
    assert mandatory[0].priority == RequirementPriority.MANDATORY
    assert mandatory[0].status == MatchStatus.MATCHED

    assert len(preferred) == 1
    assert preferred[0].priority == RequirementPriority.PREFERRED
    assert preferred[0].status == MatchStatus.NOT_EVIDENCED


def test_unrecognized_candidate_certification_needs_review():
    candidate = make_candidate(
        name="Custom Cloud Security Certificate",
        status=NormalizationStatus.UNRECOGNIZED,
    )

    results = match_certification_requirements(
        candidate,
        make_extraction(
            name="Custom Cloud Security Certificate"
        ),
    )

    assert results[0].status == MatchStatus.NEEDS_REVIEW
    assert results[0].warnings


def test_missing_certification_is_not_evidenced():
    candidate = CandidateQualificationProfile(
        candidate_id="CAND0001"
    )

    results = match_certification_requirements(
        candidate,
        make_extraction(),
    )

    assert len(results) == 1
    assert results[0].status == MatchStatus.NOT_EVIDENCED


def test_not_specified_certifications_return_empty():
    candidate = make_candidate()

    extraction = {
        "job_id": "JOB001",
        "status": "not_specified",
        "requirements": [],
    }

    assert match_certification_requirements(
        candidate,
        extraction,
    ) == []

    assert match_mandatory_certifications(
        candidate,
        extraction,
    ) == []

    assert match_preferred_certifications(
        candidate,
        extraction,
    ) == []


def test_invalid_requirement_container_raises_error():
    candidate = make_candidate()

    with pytest.raises(ValueError):
        match_certification_requirements(
            candidate,
            {
                "job_id": "JOB001",
                "status": "extracted",
                "requirements": "az-900",
            },
        )


def test_missing_certification_name_raises_error():
    candidate = make_candidate()

    with pytest.raises(ValueError):
        match_certification_requirements(
            candidate,
            {
                "job_id": "JOB001",
                "status": "extracted",
                "requirements": [
                    {
                        "priority": "mandatory",
                    }
                ],
            },
        )
